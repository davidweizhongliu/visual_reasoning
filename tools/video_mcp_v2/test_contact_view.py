"""Contact view: the velocity change locates the contact and the touching body is nearest."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from contact_view import inspect_contact_view
from test_change_events import write_video
from video import VideoInspector
from video_evidence import EvidenceLedger

FRAMES, CONTACT = 40, 20


def ball(i):
    """Moves right at 4 px/frame, bounces off body A at frame 20 and goes up-left."""
    return (40 + 4 * i, 90) if i <= CONTACT else (120 - 3 * (i - CONTACT), 90 - 3 * (i - CONTACT))


class ContactViewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        frames, masks = [], self.root / 'sam3' / 'masks'
        masks.mkdir(parents=True)
        for i in range(FRAMES):
            frame = np.full((180, 240, 3), 200, np.uint8)
            a = np.zeros((180, 240), bool); a[70:120, 124:140] = True   # body A, where the ball turns
            b = np.zeros((180, 240), bool); b[60:120, 60:76] = True     # body B, passed early, never touched
            frame[a] = (200, 40, 40); frame[b] = (40, 40, 200)
            x, y = ball(i)
            frame[y - 3:y + 3, x - 3:x + 3] = (255, 255, 0)
            frames.append(frame)
            np.savez_compressed(masks / f'{i:06d}.npz', masks=np.stack([a, b]),
                                track_ids=np.array(['body:0', 'body:1']), object_ids=np.array([0, 1]))
        write_video(self.root / 'clip.mp4', frames)
        self.inspector = VideoInspector(self.root, timeout=60)
        self.points = [[i, *ball(i)] for i in range(0, FRAMES, 2)]

    def tearDown(self):
        self.tmp.cleanup()

    def test_contact_frame_and_nearest_body(self):
        summary, metadata, jpeg = inspect_contact_view(self.inspector, 'clip.mp4', self.points, results_path='sam3')
        self.assertEqual(summary['contact_frame'], CONTACT)
        self.assertEqual(summary['bodies_near_object'][0]['track_id'], 'body:0')
        self.assertLess(summary['bodies_near_object'][0]['min_distance_px'], 10)
        self.assertGreater(summary['bodies_near_object'][1]['min_distance_px'], 30)
        self.assertEqual([f['frame_index'] for f in metadata['frames']], list(range(CONTACT - 5, CONTACT + 6)))
        registered = EvidenceLedger(self.inspector).register('clip.mp4', 'video_contact_view', metadata, jpeg)
        self.assertTrue(registered['inspection_id'].startswith('I'))

    def test_explicit_frame_and_validation(self):
        summary, _, _ = inspect_contact_view(self.inspector, 'clip.mp4', self.points, frame=10, span=3)
        self.assertEqual(summary['contact_frame'], 10)
        for bad in ([[0, 1, 1], [2, 2, 2]], [[0, 1], [2, 2, 2], [4, 3, 3]], [[999, 1, 1], [2, 2, 2], [4, 3, 3]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                inspect_contact_view(self.inspector, 'clip.mp4', bad)


if __name__ == '__main__':
    unittest.main()
