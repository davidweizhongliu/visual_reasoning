"""Frame selection accepts the agents' natural spellings instead of failing the turn."""
import unittest

from frame_sampling import select_frames


class FrameSamplingTests(unittest.TestCase):
    def setUp(self):
        self.video = dict(elapsed=[i / 10 for i in range(100)], duration_seconds=9.9)

    def test_explicit_frames_ignore_the_mode_word(self):
        for mode in ('exact', 'frames', 'explicit', 'overview'):
            indices, sampling = select_frames(self.video, mode=mode, frame_indices=[5, 9, 2])
            self.assertEqual(indices, [2, 5, 9], mode)
        with self.assertRaisesRegex(ValueError, 'frame_indices'):
            select_frames(self.video, mode='exact')

    def test_time_modes_still_validated(self):
        with self.assertRaises(ValueError):
            select_frames(self.video, mode='crops', start_seconds=0, end_seconds=2)
        indices, _ = select_frames(self.video, mode='sequence', start_seconds=1, end_seconds=2, count=4)
        self.assertEqual(len(indices), 4)


if __name__ == '__main__':
    unittest.main()
