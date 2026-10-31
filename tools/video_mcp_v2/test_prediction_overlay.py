"""Prediction overlays: adapter-supplied items are drawn as given, older outputs from common fields."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from prediction_overlay import derive_overlay, overlay_for, render_predictions
from video import VideoInspector


def kinds(items):
    return sorted(i['kind'] for i in items)


class DeriveTests(unittest.TestCase):
    def test_pose_boxes_and_keypoints_without_relative_offsets(self):
        keypoints = [[100+i, 50+2*i] for i in range(17)]
        data = {'persons': [{'track_id': 4, 'bbox_xyxy': [90, 40, 160, 120], 'bbox_score': 0.7,
                             'keypoints': keypoints, 'keypoints_valid': [True]*16 + [False],
                             'left_wrist_offset_px': [-20, 30], 'shoulder_width_px': 40.0}]}
        items, fields = derive_overlay(data, 320, 240)
        self.assertEqual(kinds(items), ['box', 'keypoints'])
        skeleton = next(i for i in items if i['kind'] == 'keypoints')
        self.assertIsNone(skeleton['points'][16])
        self.assertEqual(len(skeleton['edges']), 16)
        self.assertEqual({i['track'] for i in items}, {4})
        self.assertEqual(set(fields), {'persons[].bbox_xyxy', 'persons[].keypoints'})

    def test_ball_points_candidates_and_model_space_fields(self):
        data = {'ball': {'x': 50.0, 'y': 60.0, 'score': 0.8}, 'ball_x_model_px': 10.0, 'ball_y_model_px': 12.0,
                'candidates': [[70, 80, 0.2], [400, 80, 0.1]], 'heatmap_shape': [72, 128],
                'ball_xy_px': [51, 61], 'window_frames': [1, 2, 3]}
        items, fields = derive_overlay(data, 320, 240)
        roles = sorted((i['kind'], i['role']) for i in items)
        # The candidate at x=400 lies outside the 320-pixel frame and is not drawn.
        self.assertEqual(roles, [('point', 'candidate'), ('point', 'primary'), ('point', 'primary')])
        self.assertNotIn('ball_x_model_px', ' '.join(fields))

    def test_tracker_boxes_and_corner_fields(self):
        data = {'tracks': [{'track_id': 2, 'box_xyxy': [1, 2, 30, 40], 'box_tlwh': [1, 2, 29, 38]}],
                'detections': [{'x1_px': 5, 'y1_px': 6, 'x2_px': 50, 'y2_px': 60, 'confidence': 0.4,
                                'class_name': 'person'}],
                'court_polygon_px': [[0, 0], [100, 0], [100, 100]]}
        items, _ = derive_overlay(data, 320, 240)
        self.assertEqual(kinds(items), ['box', 'box', 'line'])
        self.assertTrue(next(i for i in items if i['kind'] == 'line')['closed'])

    def test_adapter_overlay_takes_precedence(self):
        record = {'frame_index': 0, 'status': 'ok', 'data': {'ball': {'x': 5, 'y': 5}},
                  'overlay': [{'kind': 'box', 'xyxy': [0, 0, 10, 10]}]}
        items, source, _ = overlay_for(record, 64, 48)
        self.assertEqual((kinds(items), source), (['box'], 'adapter'))


class RenderTests(unittest.TestCase):
    def test_clean_and_overlay_panels_per_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
                            'testsrc=size=160x120:rate=10:duration=1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            str(root/'clip.mp4')], check=True, capture_output=True)
            records = {0: {'frame_index': 0, 'status': 'ok', 'data': {},
                           'overlay': [{'kind': 'point', 'xy': [80, 60], 'track': 7, 'score': 0.5}]},
                       3: {'frame_index': 3, 'status': 'ok', 'data': {'ball': {'x': 20, 'y': 30}}},
                       5: {'frame_index': 5, 'status': 'unavailable', 'reason': 'occluded', 'data': {}}}
            metadata, jpeg = render_predictions(VideoInspector(root), 'clip.mp4', records, [5, 0, 3], zoom=2)
            self.assertTrue(jpeg.startswith(b'\xff\xd8'))
            self.assertEqual([f['frame_index'] for f in metadata['frames']], [0, 3, 5])
            self.assertEqual([f['items_drawn'] for f in metadata['frames']], [1, 1, 0])
            self.assertEqual(metadata['overlay_source'], ['adapter', 'derived', 'none'])
            self.assertEqual(metadata['colours']['track 7'], 'lime')
            self.assertEqual(metadata['frames'][0]['overlay_sheet_box'][0], 320)
            with self.assertRaisesRegex(ValueError, 'roi'):
                render_predictions(VideoInspector(root), 'clip.mp4', records, [0], roi=[0, 0, 500, 10])

    def test_compact_predictions_bounds_large_records_but_keeps_small_ones(self):
        from prediction_overlay import compact_predictions
        small = [dict(frame_index=0, status='ok', data={'n': 1}, overlay=[])]
        self.assertEqual(compact_predictions(small), small)
        big = [dict(frame_index=i, status='ok', data={'points': [[j, j] for j in range(3000)]},
                    overlay=[dict(kind='point', xy=[1, 1])] * 5 + [dict(kind='box', xyxy=[0, 0, 1, 1])])
               for i in range(4)]
        rows = compact_predictions(big)
        self.assertEqual([r['frame_index'] for r in rows], [0, 1, 2, 3])
        self.assertTrue(all(r['truncated'] and r['overlay_items'] == {'point': 5, 'box': 1} for r in rows))
        import json
        self.assertLess(len(json.dumps(rows)), 24000)


if __name__ == '__main__':
    unittest.main()
