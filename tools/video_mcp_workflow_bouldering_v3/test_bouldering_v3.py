"""bouldering_v3: the clear reference beside the current view in the touch frames' inset."""
import unittest

import numpy as np

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
import holds


def rows(n, near):
    """Limb rows: the right foot on the object at frames in near, every limb far from it otherwise."""
    return [dict(shin=20.0, **{l: ([31.0, 30.0, 0.9] if (l == 'right foot' and k in near) else [150.0, 150.0, 0.9])
                               for l in holds.LIMBS}) for k in range(n)]


class ReferenceTests(unittest.TestCase):
    def test_the_nearest_frame_with_no_limb_near_is_the_reference(self):
        path = [[30.0, 30.0]] * 40
        limb_rows = rows(40, near=set(range(10, 20)))
        self.assertEqual(holds.clear_reference([12, 30], path, limb_rows, 17), 20)
        limb_rows[20]['right foot'][2] = 0.1   # a low-confidence foot on the object still rules the frame out
        limb_rows[20]['right foot'][:2] = [31.0, 30.0]
        self.assertEqual(holds.clear_reference([12, 30], path, limb_rows, 17), 21)
        everywhere = rows(40, near=set(range(40)))
        self.assertEqual(holds.clear_reference([12, 30], path, everywhere, 17), 12)   # none clear: nearest anchor

    def test_chained_homographies_compose_both_ways(self):
        shift = np.array([[1, 0, 2], [0, 1, 0], [0, 0, 1]], float)
        hs = [shift] * 5
        self.assertAlmostEqual(holds.chain(hs, 1, 4)[0, 2], 6.0)
        self.assertAlmostEqual(holds.chain(hs, 4, 1)[0, 2], -6.0)


class DrawTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown = W.setUp, W.tearDown

    def test_touch_frames_pair_the_clear_view_with_the_current_one(self):
        video = self.inspector._load('clip.mp4')
        n = len(video['elapsed'])
        positions = {'H1': [[30.0, 30.0]] * n}
        hs = [np.eye(3)] * (n - 1)
        jpeg, mapping = holds.draw(video, [0, 1, 2], positions, rows(n, {1}), focus=('H1', 'right foot'), scale=3,
                                   reference=(n - 1, hs))
        self.assertTrue(jpeg.startswith(b'\xff\xd8'))
        self.assertEqual([m['frame_index'] for m in mapping], [0, 1, 2])


if __name__ == '__main__':
    unittest.main()
