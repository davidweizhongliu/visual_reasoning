"""bouldering_v2: more_touches inside one row, the wider reach and joined rows, and the drawn limb ends and inset."""
import unittest

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
import holds
from test_bouldering_v1 import LedgerTests


class MoreTouchesTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview
    prepared = LedgerTests.prepared

    def test_further_touches_in_a_row_are_counted(self):
        views = self.prepared()
        t3, f3 = views['T03']
        verdict = dict(event='T03', inspection_id=t3, decision='new touch', limb_seen='right foot',
                       touch_seconds=f3[2]['seconds'], note='right shoe placed on the hold')
        with self.assertRaises(ValueError):  # a further touch needs a frame of the cited view
            self.flow.touch_review('clip.mp4', [dict(verdict, more_touches=[dict(limb_seen='left foot', touch_seconds=9.0,
                                                                                note='left shoe joins it')])])
        with self.assertRaises(ValueError):  # the same limb at the same moment is the same touch
            self.flow.touch_review('clip.mp4', [dict(verdict, more_touches=[dict(limb_seen='right foot',
                                                                                touch_seconds=f3[2]['seconds'],
                                                                                note='right shoe on the hold')])])
        self.flow.touch_review('clip.mp4', [dict(verdict, more_touches=[dict(limb_seen='left foot', touch_seconds=f3[5]['seconds'],
                                                                            note='left shoe placed beside it on the hold')])])
        self.assertEqual(self.flow.touch_tally(self.flow.load())['H1'], 2)

    def test_touch_frames_draw_every_limb_and_an_inset(self):
        video = self.inspector._load('clip.mp4')
        n = len(video['elapsed'])
        positions = {'H1': [[30.0, 30.0]] * n}
        limb_rows = [dict(shin=20.0, **{l: [30.0 + 5 * j, 40.0, 0.9] for j, l in enumerate(holds.LIMBS)})] * n
        jpeg, mapping = holds.draw(video, [0, 1, 2], positions, limb_rows, focus=('H1', 'left foot'), scale=3)
        self.assertTrue(jpeg.startswith(b'\xff\xd8'))
        self.assertEqual(len(mapping), 3)


class GeometryV2Tests(unittest.TestCase):
    def test_a_limb_staying_on_a_hold_through_a_short_break_is_one_row(self):
        video = dict(elapsed=[i / 30 for i in range(60)], height=200)
        positions = {'H1': [[100.0, 100.0]] * 60}
        rows = []
        for i in range(60):
            near = 10 <= i < 25 or 34 <= i < 50   # out of reach for 0.3 s
            rows.append(dict(shin=40.0, **{l: ([128.0, 100.0, 0.9] if (l == 'right foot' and near) else [10.0, 10.0, 0.9])
                                           for l in holds.LIMBS}))
        found = holds.candidates(video, positions, rows)  # 0.7 shin lengths: within the reach
        self.assertEqual([(c['limb'], c['start_seconds'], c['end_seconds']) for c in found], [('right foot', 0.333, 1.633)])


if __name__ == '__main__':
    unittest.main()
