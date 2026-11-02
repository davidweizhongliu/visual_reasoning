"""bouldering_v4: the object's outline from the clear view, and clear moments checked for something on the object."""
import unittest

import numpy as np

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import holds
from test_bouldering_v3 import rows


def frame(hand=False):
    img = np.zeros((60, 60, 3), np.uint8)
    img[26:34, 24:36] = 200                     # the hold: a light blob on the dark wall
    if hand:
        img[20:44, 14:46] = 180                 # a light hand over it, larger than the hold
    return img


class OutlineTests(unittest.TestCase):
    def test_the_outline_is_the_blob_at_the_object(self):
        contour = holds.outline(frame(), 30, 30)
        xs, ys = contour[:, 0, 0], contour[:, 0, 1]
        self.assertEqual((xs.min(), xs.max(), ys.min(), ys.max()), (24, 35, 26, 33))

    def test_a_clear_moment_with_something_large_on_the_object_is_skipped(self):
        n = 40
        path = [[30.0, 30.0]] * n
        limb_rows = rows(n, near=set(range(10, 20)))
        frames = [frame(hand=k in (20, 21)) for k in range(n)]
        self.assertEqual(holds.clear_reference([0], path, limb_rows, 17), 20)
        self.assertEqual(holds.clear_reference([0], path, limb_rows, 17, frames), 22)


if __name__ == '__main__':
    unittest.main()
