"""bouldering_v8: a brief row inside another limb's resting grip on the object is not a new touch."""
import unittest

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import holds
from test_bouldering_v1 import LedgerTests


class InsideGripTests(unittest.TestCase):
    def test_brief_rows_inside_a_resting_grip_are_marked(self):
        rows = [dict(event='T01', hold='H1', limb='right hand', start_seconds=0.8, end_seconds=10.8, resting_contact=True),
                dict(event='T02', hold='H1', limb='left hand', start_seconds=1.0, end_seconds=1.8, resting_contact=False),
                dict(event='T03', hold='H1', limb='left hand', start_seconds=3.8, end_seconds=5.0, resting_contact=True),
                dict(event='T04', hold='H1', limb='left foot', start_seconds=2.0, end_seconds=2.5, resting_contact=False),
                dict(event='T05', hold='H2', limb='left hand', start_seconds=27.8, end_seconds=30.2, resting_contact=True)]
        marked = {r['event']: r.get('inside_grip') for r in holds.mark_inside_grip(rows)}
        self.assertEqual(marked, {'T01': None, 'T02': 'T01', 'T03': None, 'T04': None, 'T05': None})


class ReviewTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview
    prepared = LedgerTests.prepared

    def test_an_inside_grip_row_cannot_be_a_new_touch(self):
        views = self.prepared()
        state = self.flow.load()
        state['ledger']['rows'][1]['inside_grip'] = 'T01'
        self.flow.save(state)
        t2, f2 = views['T02']
        with self.assertRaisesRegex(ValueError, 'measured inside T01'):
            self.flow.touch_review('clip.mp4', [dict(event='T02', inspection_id=t2, decision='new touch', limb_seen='left hand',
                                                     touch_seconds=f2[2]['seconds'], note='the other hand on the hold')])
        self.flow.touch_review('clip.mp4', [dict(event='T02', inspection_id=t2, decision='no touch',
                                                 note='the other wrist passes; the right hand alone grips')])


if __name__ == '__main__':
    unittest.main()
