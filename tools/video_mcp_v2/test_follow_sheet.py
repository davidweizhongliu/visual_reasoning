"""Follow sheets: the crop moves with the subject; lost or cut tiles are flagged, not invented."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from follow_sheet import inspect_follow_sheet
from test_change_events import write_video
from video import VideoInspector

FRAMES, CUT = 60, 45  # a small textured patch crosses the frame; frame 45 cuts to a different scene


def moving_patch(rng):
    patch = rng.integers(0, 255, (16, 16, 3))
    background = rng.integers(200, 230, (180, 240, 3))
    frames, boxes = [], []
    for i in range(FRAMES):
        if i >= CUT:
            frames.append(np.full((180, 240, 3), (40, 120, 40)))
            boxes.append(None)
            continue
        x, y = 20 + 4 * i, 60 + (i % 5)
        frame = background.copy()
        frame[y:y + 16, x:x + 16] = patch
        frames.append(frame)
        boxes.append((x, y, x + 16, y + 16))
    return frames, boxes


class FollowSheetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.frames, self.boxes = moving_patch(np.random.default_rng(1))
        write_video(self.root / 'clip.mp4', self.frames)
        self.inspector = VideoInspector(self.root, timeout=60)
        self.fps = 30  # write_video encodes at test_change_events.FPS

    def tearDown(self):
        self.tmp.cleanup()

    def centre_error(self, frame):
        x0, y0, x1, y1 = frame['roi']
        bx0, by0, bx1, by1 = self.boxes[frame['frame_index']]
        return abs((x0 + x1) / 2 - (bx0 + bx1) / 2), abs((y0 + y1) / 2 - (by0 + by1) / 2)

    def test_point_follow_stays_on_subject_and_flags_the_cut(self):
        summary, metadata, jpeg = inspect_follow_sheet(self.inspector, 'clip.mp4', 0, (FRAMES - 1) / self.fps, fps=10,
                                                       point_xy=[68, 68], point_seconds=10 / self.fps, box=24)
        self.assertTrue(jpeg.startswith(b'\xff\xd8'))
        followed = [f for f in metadata['frames'] if f['frame_index'] < CUT]
        self.assertEqual(len(followed), 15)  # 1.5 s before the cut, sampled at 10 fps
        for frame in followed:
            dx, dy = self.centre_error(frame)
            self.assertLessEqual(max(dx, dy), 6, frame)
            self.assertGreater(frame['magnification'], 2)
        after_cut = [t['tile'] for t in metadata['frames'] if t['frame_index'] >= CUT and t['match'] >= 0.5]
        self.assertEqual(after_cut, [])
        self.assertTrue(summary['flagged_tiles'])  # the post-cut tiles are reported, not hidden

    def test_point_seeded_outside_the_shown_window(self):
        _, metadata, _ = inspect_follow_sheet(self.inspector, 'clip.mp4', 30 / self.fps, 40 / self.fps, fps=10,
                                              point_xy=[68, 68], point_seconds=10 / self.fps, box=24)
        self.assertTrue(all(f['frame_index'] >= 30 for f in metadata['frames']))
        for frame in metadata['frames']:
            self.assertLessEqual(max(self.centre_error(frame)), 6, frame)

    def test_sam3_track_mode_centres_each_tile(self):
        root = self.root / 'sam3'
        (root / 'frames').mkdir(parents=True)
        for i, box in enumerate(self.boxes):
            objects = [] if box is None else [dict(object_id=0, track_id='patch:0', box_xywh_normalized=[
                box[0] / 240, box[1] / 180, 16 / 240, 16 / 180])]
            (root / 'frames' / f'{i:06d}.json').write_text(json.dumps(dict(frame_index=i, objects=objects)))
        summary, metadata, _ = inspect_follow_sheet(self.inspector, 'clip.mp4', 0, (CUT - 1) / self.fps, fps=10,
                                                    results_path='sam3', track_ids=['patch:0'])
        self.assertEqual(summary['mode'], 'sam3_track')
        for frame in metadata['frames']:
            self.assertLessEqual(max(self.centre_error(frame)), 1.5)
        self.assertEqual(metadata['results_path'], 'sam3')

    def test_crossing_look_alikes_fork_into_two_lanes(self):
        rng = np.random.default_rng(3)
        patch = rng.integers(0, 255, (16, 16, 3)); background = rng.integers(200, 230, (180, 240, 3))
        frames = []
        for i in range(60):  # identical patches: one moves right, one moves left; they cross at frame 30
            frame = background.copy()
            xa, xb = 20 + 3 * i, 200 - 3 * i
            frame[60:76, xb:xb + 16] = patch
            frame[60:76, xa:xa + 16] = patch
            frames.append(frame)
        write_video(self.root / 'cross.mp4', frames)
        summary, metadata, _ = inspect_follow_sheet(self.inspector, 'cross.mp4', 0, 59 / self.fps, fps=10,
                                                    point_xy=[28, 68], point_seconds=0, box=20)
        self.assertTrue(summary['forks'], 'crossing identical patches must fork the track')
        self.assertGreaterEqual(len(summary['tracks']), 2)
        lanes = {f['track'] for f in metadata['frames']}
        self.assertGreaterEqual(len(lanes), 2)
        ends = {}
        for f in metadata['frames']:
            if f['frame_index'] >= 55:
                ends[f['track']] = (f['roi'][0] + f['roi'][2]) / 2
        self.assertEqual(len(ends), 2)
        self.assertGreater(abs(ends['A'] - ends['B']), 60)  # the two continuations end on different patches
        self.assertIn('look-alike', summary['note'])

    def test_sam3_crossings_are_flagged(self):
        root = self.root / 'sam3x'
        (root / 'frames').mkdir(parents=True)
        for i, box in enumerate(self.boxes):
            objects = [] if box is None else [dict(object_id=0, track_id='patch:0', box_xywh_normalized=[
                box[0] / 240, box[1] / 180, 16 / 240, 16 / 180])]
            if box is not None and 20 <= i < 24:  # another object sits on top of the subject for four frames
                objects.append(dict(object_id=1, track_id='other:1', box_xywh_normalized=[
                    box[0] / 240, box[1] / 180, 16 / 240, 16 / 180]))
            (root / 'frames' / f'{i:06d}.json').write_text(json.dumps(dict(frame_index=i, objects=objects)))
        summary, metadata, _ = inspect_follow_sheet(self.inspector, 'clip.mp4', 0, (CUT - 1) / self.fps, fps=10,
                                                    results_path='sam3x', track_ids=['patch:0'])
        self.assertEqual(len(summary['crossings']), 1)
        self.assertIn('overlaps other:1', summary['crossings'][0]['reason'])
        self.assertEqual(summary['crossings'][0]['frame'], 21)  # first sampled frame inside the overlap
        later = [t for t in summary['flagged_tiles']]
        self.assertTrue(later and all(int(t.lstrip('#')) >= 8 for t in later))  # tiles from the crossing on
        self.assertIn('crossings', summary['note'])

    def test_merging_with_a_different_subject_flags_a_crossing(self):
        rng = np.random.default_rng(5)
        a = np.full((16, 16, 3), (30, 60, 200)) + rng.integers(0, 30, (16, 16, 3))   # blue subject
        b = np.full((16, 16, 3), (200, 40, 40)) + rng.integers(0, 30, (16, 16, 3))   # red other
        background = rng.integers(200, 230, (180, 240, 3))
        frames = []
        for i in range(90):  # the blue subject slides under the red one from frame 40 and stays covered
            frame = background.copy()
            xa = 20 + 2 * i
            frame[60:76, xa:xa + 16] = a
            if i >= 40:
                frame[56:72, xa - 2:xa + 14] = b
            frames.append(frame)
        write_video(self.root / 'merge.mp4', frames)
        summary, metadata, _ = inspect_follow_sheet(self.inspector, 'merge.mp4', 0, 89 / self.fps, fps=10,
                                                    point_xy=[28, 68], point_seconds=0, box=24)
        self.assertTrue(summary['crossings'], 'a sustained appearance change must be reported as a crossing')
        self.assertGreaterEqual(summary['crossings'][0]['frame'], 40)
        self.assertIn('merged', summary['crossings'][0]['reason'])
        flagged_after = [t for t in summary['flagged_tiles'] if int(t.lstrip('#')) > 14]
        self.assertTrue(flagged_after)
        self.assertIn('crossings', summary['note'])

    def test_inputs_are_validated(self):
        for bad in (dict(), dict(point_xy=[60, 68], results_path='sam3'), dict(point_xy=[999, 5]),
                    dict(point_xy=[60, 68], box=4), dict(point_xy=[60, 68], fps=40)):
            with self.assertRaises(ValueError):
                inspect_follow_sheet(self.inspector, 'clip.mp4', 0, 2, **bad)


if __name__ == '__main__':
    unittest.main()
