"""bouldering_v5: each candidate row's median speed of the limb relative to the object."""
import unittest

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import holds


class SpeedTests(unittest.TestCase):
    def test_a_resting_limb_is_slower_relative_to_the_hold_than_a_passing_one(self):
        n = 60
        video = dict(elapsed=[i / 30 for i in range(n)], height=200)
        positions = {'H1': [[100.0 + i, 100.0] for i in range(n)]}       # the camera pans: the hold moves
        rows = []
        for i in range(n):
            if i < 20:
                foot = [101.0 + i, 100.0, 0.9]                          # rests on it
            elif i < 35:
                foot = [10.0, 10.0, 0.9]                                 # away
            else:
                foot = [100.0 + i + 3 * (i - 47), 100.0, 0.9]             # sweeps past
            rows.append(dict(shin=40.0, **{l: (foot if l == 'right foot' else [10.0, 10.0, 0.9]) for l in holds.LIMBS}))
        found = holds.candidates(video, positions, rows)
        speeds = [c['median_speed'] for c in found]
        self.assertEqual(speeds[0], 0.0)                                # still relative to the moving hold
        self.assertGreater(speeds[-1], 0.5)


if __name__ == '__main__':
    unittest.main()
