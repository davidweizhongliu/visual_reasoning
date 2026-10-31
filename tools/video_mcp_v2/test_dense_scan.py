"""Dense scan: numbered 24-tile pages covering the whole interval at the chosen rate."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from dense_scan import dense_scan
from test_change_events import write_video
from video import VideoInspector


class DenseScanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_video(self.root / 'clip.mp4', [np.full((120, 160, 3), i % 255, np.uint8) for i in range(90)])  # 3 s
        self.inspector = VideoInspector(self.root, timeout=60)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pages_cover_the_interval_in_order(self):
        first, metadata, jpeg = dense_scan(self.inspector, 'clip.mp4', fps=12)
        self.assertTrue(jpeg.startswith(b'\xff\xd8'))
        self.assertEqual((first['pages'], first['tiles']), (2, 24))
        frames = [f['frame_index'] for f in metadata['frames']]
        self.assertEqual(frames, sorted(frames))
        second, metadata2, _ = dense_scan(self.inspector, 'clip.mp4', fps=12, page=1)
        self.assertGreater(metadata2['frames'][0]['frame_index'], frames[-1])
        self.assertGreaterEqual(second['covers_seconds'][1], 2.9)

    def test_roi_and_limits(self):
        summary, _, _ = dense_scan(self.inspector, 'clip.mp4', 0, 1, fps=10, roi=[20, 10, 100, 90])
        self.assertEqual(summary['roi'], [20, 10, 100, 90])
        for kwargs in (dict(fps=2), dict(roi=[0, 0, 500, 10]), dict(page=5)):
            with self.assertRaises(ValueError):
                dense_scan(self.inspector, 'clip.mp4', **kwargs)


if __name__ == '__main__':
    unittest.main()
