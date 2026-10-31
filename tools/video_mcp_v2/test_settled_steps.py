"""Settled steps: part changes become steps, whole-object moves and pauses do not."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from events import EventLedger
from settled_steps import inspect_settled_steps, review_settled_steps
from test_change_events import FRAMES, SHIFT_FRAMES, TURNS, object_frames, write_sam3, write_video
from video import VideoInspector


class SettledStepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        frames, boxes = object_frames(np.random.default_rng(0))
        write_video(self.root / 'object.mp4', frames)
        write_sam3(self.root / 'sam3_object', boxes)
        self.inspector = VideoInspector(self.root, timeout=60)
        self.events = EventLedger(self.inspector)

    def tearDown(self):
        self.tmp.cleanup()

    def page(self, page=0):
        summary, metadata, jpeg = inspect_settled_steps(self.inspector, 'object.mp4', fps=4,
                                                        results_path='sam3_object', page=page)
        return summary, self.events.evidence.register('object.mp4', 'video_settled_steps', metadata, jpeg)

    def test_each_slide_is_one_changed_step_and_the_whole_object_shift_is_not(self):
        summary, _ = self.page()
        self.assertEqual(summary['changed_steps'], len(TURNS), summary['steps'])
        for turn, step in zip(TURNS, summary['steps']):
            self.assertLess(step['before_frame'], turn + 1)
            self.assertGreaterEqual(step['after_frame'], turn + SHIFT_FRAMES - 1)
        # The object moves sideways at frame 100 without changing: aligned, it is unchanged.
        self.assertTrue(any(a < 100 <= b for a, b, *_ in summary['unchanged']), summary['unchanged'])

    def test_reviews_count_through_the_ledger(self):
        self.events.contract('object.mp4', 'count', 'strip slides', 0, FRAMES - 1, 'each slide', 'whole clip', 'slides')
        summary, sheet = self.page()
        ids = [s['step_id'] for s in summary['steps']]
        review = lambda verdicts, **kw: review_settled_steps(self.events, 'object.mp4', summary['analysis_id'],
                                                             sheet['inspection_id'], verdicts, 'object', 'slide', **kw)
        out = review([dict(step_id=ids[0], verdict='one_change', note='strip shifted'),
                      dict(step_id=ids[1], verdict='multiple', changes=2, note='shifted twice'),
                      dict(step_id='S999', verdict='one_change', note='x')])
        self.assertEqual((out['counted_changes'], out['unreviewed_count']), (3, 1))
        self.assertEqual([e['step_id'] for e in out['errors']], ['S999'])
        self.assertTrue(review([dict(step_id=ids[1], verdict='one_change', note='one shift')])['errors'])
        out = review([dict(step_id=ids[1], verdict='one_change', note='one shift'),
                      dict(step_id=ids[2], verdict='whole_object', note='only moved')], revision_reason='closer look')
        self.assertEqual((out['counted_changes'], out['unreviewed_count']), (2, 0))
        submitted = self.events.submit('object.mp4', 'Sum of step verdicts', 'Every step reviewed',
                                       operation='count', confidence='medium')
        self.assertEqual(submitted['answer'], '2')

    def test_review_needs_a_viewed_settled_steps_page(self):
        summary, _ = self.page()
        with self.assertRaisesRegex(ValueError, 'inspection_id'):
            review_settled_steps(self.events, 'object.mp4', summary['analysis_id'], 'Inothing',
                                 [dict(step_id='S001', verdict='one_change', note='x')], 'object', 'slide')
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            inspect_settled_steps(self.inspector, 'object.mp4')


if __name__ == '__main__':
    unittest.main()
