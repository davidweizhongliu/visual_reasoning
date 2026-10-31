"""Change-event proposals on a synthetic object whose middle strip slides at known times."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from change_events import inspect_change_events
from video import VideoInspector
from video_evidence import EvidenceLedger

FPS, FRAMES, SIZE = 30, 150, 96
TURNS = (30, 75, 120)        # frames where the middle strip starts sliding
SHIFT_FRAMES = 4


def object_frames(rng):
    texture = rng.integers(40, 255, (SIZE, SIZE * 3, 3))
    offset, frames, boxes = 0, [], []
    for i in range(FRAMES):
        if any(t <= i < t + SHIFT_FRAMES for t in TURNS):
            offset += 8
        x = 40 + (10 if i >= 100 else 0)  # the whole object moves once, at frame 100
        obj = texture[:, :SIZE].copy()
        obj[32:64] = np.roll(texture[32:64], -offset, axis=1)[:, :SIZE]
        frame = np.full((180, 240, 3), 230)
        frame[40:40 + SIZE, x:x + SIZE] = obj
        frames.append(frame)
        boxes.append((x, 40, x + SIZE, 40 + SIZE))
    return frames, boxes


def write_video(path, frames):
    height, width = frames[0].shape[:2]
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
                    '-r', str(FPS), '-i', '-', '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-crf', '12', str(path)],
                   input=np.stack(frames).astype(np.uint8).tobytes(), check=True)


def write_sam3(root, boxes, height=180, width=240):
    (root / 'masks').mkdir(parents=True)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        mask = np.zeros((1, height, width), bool)
        mask[0, y0:y1, x0:x1] = True
        np.savez_compressed(root / 'masks' / f'{i:06d}.npz', object_ids=np.array([0]), masks=mask,
                            track_ids=np.array(['object:0']), prompt_indices=np.array([0]),
                            boxes_xywh_normalized=np.zeros((1, 4), np.float32), scores=np.ones(1, np.float32))
    (root / 'manifest.json').write_text(json.dumps(dict(status='complete', frame_count=len(boxes), schema_version=2)))


class ChangeEventTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        frames, boxes = object_frames(np.random.default_rng(0))
        write_video(self.root / 'object.mp4', frames)
        write_sam3(self.root / 'sam3_object', boxes)
        self.inspector = VideoInspector(self.root, timeout=60)

    def tearDown(self):
        self.tmp.cleanup()

    def test_part_motion_is_proposed_and_whole_object_motion_is_flagged(self):
        summary, plot, metadata, jpeg = inspect_change_events(self.inspector, 'object.mp4',
            results_path='sam3_object', sensitivity='low')
        peaks = [e['peak_frame'] for e in summary['events']]
        for turn in TURNS:
            self.assertTrue(any(turn - 2 <= p <= turn + SHIFT_FRAMES + 2 for p in peaks), (turn, peaks))
        # Before/after views bracket each slide and lie in calm frames.
        for turn in TURNS:
            event = next(e for e in summary['events'] if turn - 2 <= e['peak_frame'] <= turn + SHIFT_FRAMES + 2)
            self.assertLess(event['before_frame'], turn)
            self.assertGreaterEqual(event['after_frame'], turn + SHIFT_FRAMES)
            self.assertLess(event['overall_motion_ratio'], 1)
        moved = [e for e in summary['events'] if 98 <= e['peak_frame'] <= 102]
        self.assertTrue(all(e['overall_motion_ratio'] >= 1 for e in moved), moved)
        self.assertIsNotNone(plot)
        self.assertEqual(metadata['candidate_ids'], [e['event_id'] for e in summary['events']])
        registered = EvidenceLedger(self.inspector).register('object.mp4', 'video_change_events', metadata, jpeg)
        self.assertTrue(registered['inspection_id'].startswith('I'))

    def test_roi_region_cache_and_paging(self):
        summary, plot, metadata, _ = inspect_change_events(self.inspector, 'object.mp4', roi=[30, 30, 160, 150])
        self.assertEqual(summary['region'], 'roi')
        self.assertEqual(len([p for p in (self.root / 'change_event_reports').glob('*.json') if '.' not in p.stem]), 1)
        again, _, _, _ = inspect_change_events(self.inspector, 'object.mp4', roi=[30, 30, 160, 150])
        self.assertEqual(again['events'], summary['events'])
        self.assertEqual(len([p for p in (self.root / 'change_event_reports').glob('*.json') if '.' not in p.stem]), 1)
        with self.assertRaises(ValueError):
            inspect_change_events(self.inspector, 'object.mp4', roi=[30, 30, 160, 150], page=summary['pages'])

    def test_parameter_bounds(self):
        for kwargs in (dict(sensitivity='extreme'), dict(roi=[0, 0, 999, 10]), dict(min_gap_seconds=5),
                       dict(results_path='sam3_object', roi=[0, 0, 10, 10]), dict(start_seconds=9)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                inspect_change_events(self.inspector, 'object.mp4', **kwargs)
        with self.assertRaisesRegex(ValueError, 'track_ids'):
            inspect_change_events(self.inspector, 'object.mp4', results_path='sam3_object', track_ids=['other:1'])

    def test_roi_warns_when_sam3_masks_exist(self):
        roi_summary, _, _, _ = inspect_change_events(self.inspector, 'object.mp4', roi=[30, 30, 160, 150])
        self.assertNotIn('region_warning', roi_summary)
        import hashlib
        manifest = self.root / 'sam3_results' / 'r1' / 'manifest.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(dict(status='complete', source_sha256=hashlib.sha256(
            (self.root / 'object.mp4').read_bytes()).hexdigest())))
        roi_summary, _, _, _ = inspect_change_events(self.inspector, 'object.mp4', roi=[30, 30, 160, 150])
        self.assertIn('SAM3', roi_summary['region_warning'])


if __name__ == '__main__':
    unittest.main()
