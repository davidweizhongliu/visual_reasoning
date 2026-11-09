"""bouldering_v6: a row measured as resting contact cannot be decided "no touch"."""
import unittest

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
from test_bouldering_v1 import LedgerTests


class RestingContactTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview
    prepared = LedgerTests.prepared

    def test_a_resting_contact_row_is_a_new_or_continuing_touch(self):
        views = self.prepared()
        state = self.flow.load()
        state['ledger']['rows'][2]['resting_contact'] = True      # T03: left foot on H1
        self.flow.save(state)
        t3, f3 = views['T03']
        with self.assertRaisesRegex(ValueError, 'measured resting contact'):
            self.flow.touch_review('clip.mp4', [dict(event='T03', inspection_id=t3, decision='no touch',
                                                     note='the shoe rests beside the hold')])
        self.flow.touch_review('clip.mp4', [dict(event='T03', inspection_id=t3, decision='new touch', limb_seen='left foot',
                                                 touch_seconds=f3[2]['seconds'], note='shoe edge on the hold rim')])


if __name__ == '__main__':
    unittest.main()
