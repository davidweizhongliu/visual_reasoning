"""bouldering_v7: another limb taking over an object (one foot leaves as the other stays) is a new touch."""
import unittest

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import holds
from test_bouldering_v1 import LedgerTests


def limb_rows(n, right_until, left_from):
    """Right foot on the hold until frame right_until, then away; left foot on it from frame left_from."""
    out = []
    for k in range(n):
        row = dict(shin=40.0, **{l: [500.0, 500.0, 0.9] for l in holds.LIMBS})
        if k < right_until:
            row['right foot'] = [102.0, 100.0, 0.9]
        if k >= left_from:
            row['left foot'] = [98.0, 100.0, 0.9]
        out.append(row)
    return out


class HandoverTests(unittest.TestCase):
    def rows(self, left_until):
        video = dict(elapsed=[k / 30 for k in range(120)])
        positions = {'H1': [[100.0, 100.0]] * 120}
        rows = [dict(event='T01', hold='H1', limb='right foot', start_seconds=0.0, end_seconds=1.0),
                dict(event='T02', hold='H1', limb='left foot', start_seconds=0.9, end_seconds=left_until)]
        return holds.mark_handover(rows, video, positions, limb_rows(120, 31, 27))

    def test_the_other_foot_staying_on_as_one_leaves_is_a_handover(self):
        self.assertEqual(self.rows(3.5)[1].get('handover_from'), 'T01')

    def test_a_brief_overlap_at_the_end_is_not(self):
        self.assertIsNone(self.rows(1.3)[1].get('handover_from'))


class ReviewTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview
    prepared = LedgerTests.prepared

    def test_a_handover_row_cannot_continue_the_other_limbs_touch(self):
        views = self.prepared()
        state = self.flow.load()
        state['ledger']['rows'][1]['handover_from'] = 'T01'          # T02 takes over H1 from T01
        self.flow.save(state)
        t1, f1 = views['T01']
        t2, f2 = views['T02']
        self.flow.touch_review('clip.mp4', [dict(event='T01', inspection_id=t1, decision='new touch', limb_seen='right foot',
                                                 touch_seconds=f1[3]['seconds'], note='right shoe on the hold')])
        with self.assertRaisesRegex(ValueError, 'hand-over'):
            self.flow.touch_review('clip.mp4', [dict(event='T02', inspection_id=t2, decision='continues touch',
                                                     continues_event='T01', note='same foot, label swap')])
        self.flow.touch_review('clip.mp4', [dict(event='T02', inspection_id=t2, decision='new touch', limb_seen='left foot',
                                                 touch_seconds=f2[3]['seconds'], note='left shoe replaces the right')])
        self.assertEqual(self.flow.touch_tally(self.flow.load())['H1'], 2)


if __name__ == '__main__':
    unittest.main()
