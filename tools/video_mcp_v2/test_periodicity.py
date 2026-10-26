"""Periodicity detection on synthetic looping and non-looping clips."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from periodicity import inspect_periodicity
from video import VideoInspector
from video_evidence import EvidenceLedger


def write_video(path, frames, fps=10):
    height, width = frames[0].shape[:2]
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
                    '-r', str(fps), '-i', '-', '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-crf', '18', str(path)],
                   input=np.stack(frames).astype(np.uint8).tobytes(), check=True)


class PeriodicityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        # A panorama panned past a fixed foreground, one full turn every 2 s at 10 fps.
        panorama = rng.integers(0, 255, (90, 640, 3)).repeat(4, axis=1)[:, :640]
        foreground = np.full((30, 160, 3), 200)
        loop = []
        for i in range(100):
            frame = np.roll(panorama, -i * 32, axis=1)[:, :160].copy()
            frame[:30] = foreground
            loop.append(frame)
        write_video(self.root / 'loop.mp4', loop)
        write_video(self.root / 'noise.mp4', [rng.integers(0, 255, (90, 160, 3)) for _ in range(100)])
        self.inspector = VideoInspector(self.root, timeout=60)

    def tearDown(self):
        self.tmp.cleanup()

    def test_loop_period_and_aligned_cycles(self):
        metadata, jpeg = inspect_periodicity(self.inspector, 'loop.mp4', sample_fps=10, phases=4)
        self.assertEqual(metadata['verdict'], 'clear')
        self.assertAlmostEqual(metadata['chosen_period_seconds'], 2.0, delta=0.11)
        starts = [row['cells'][0]['seconds'] for row in metadata['cycles'] if row['cells'][0]]
        self.assertTrue(all(abs(b - a - 2.0) <= 0.11 for a, b in zip(starts, starts[1:])))
        self.assertGreaterEqual(len(starts), 4)
        # Phases within a cycle stay ordered, and the sheet registers as source evidence.
        for row in metadata['cycles']:
            seconds = [c['seconds'] for c in row['cells'] if c]
            self.assertEqual(seconds, sorted(seconds))
        registered = EvidenceLedger(self.inspector).register('loop.mp4', 'video_periodicity', metadata, jpeg)
        self.assertTrue(registered['inspection_id'].startswith('I'))

    def test_non_periodic_clip_reports_none_without_a_sheet(self):
        metadata, jpeg = inspect_periodicity(self.inspector, 'noise.mp4', sample_fps=10)
        self.assertEqual(metadata['verdict'], 'none')
        self.assertIsNone(jpeg)

    def test_parameter_bounds(self):
        with self.assertRaises(ValueError):
            inspect_periodicity(self.inspector, 'loop.mp4', sample_fps=50)
        with self.assertRaises(ValueError):
            inspect_periodicity(self.inspector, 'loop.mp4', phases=1)


if __name__ == '__main__':
    unittest.main()
