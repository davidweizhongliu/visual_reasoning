"""Workflow: steps are required in order; the answer is computed from per-event verdicts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'video_mcp_v2')]

import numpy as np  # noqa: E402

from change_events import inspect_change_events  # noqa: E402
from dense_scan import dense_scan  # noqa: E402
from event_strips import inspect_event_strips  # noqa: E402
from test_change_events import write_video  # noqa: E402
from video import VideoInspector  # noqa: E402
from video_evidence import EvidenceLedger  # noqa: E402
from workflow import Workflow  # noqa: E402
import evidence_repair  # noqa: E402


def bars():
    """A bar sweeps left->right at 0.5-1.0 s, right->left at 2.0-2.5 s and left->right at 3.5-4.0 s."""
    frames = []
    for i in range(150):
        t, x = i / 30, None
        frame = np.full((60, 120, 3), 220)
        for a, forward in ((0.5, True), (2.0, False), (3.5, True)):
            if a <= t <= a + 0.5:
                step = int((t - a) / 0.5 * 110)
                x = step if forward else 110 - step
        if x is not None:
            frame[10:50, x:x + 10] = 20
        frames.append(frame)
    return frames


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_video(self.root / 'clip.mp4', bars())
        self.inspector = VideoInspector(self.root, timeout=60)
        self.evidence = EvidenceLedger(self.inspector)
        self.flow = Workflow(self.root, self.inspector)

    def tearDown(self):
        self.tmp.cleanup()

    def register(self, tool, metadata, jpeg):
        return self.evidence.register('clip.mp4', tool, metadata, jpeg)['inspection_id']

    def key(self, event, seconds):
        window = self.flow.key_window('clip.mp4', event, seconds)
        _, metadata, jpeg = inspect_event_strips(self.inspector, 'clip.mp4', [window], None, 0, 12, False, 0, 200)
        iid = self.register('video_event_strips', metadata, jpeg)
        self.flow.record_key(iid, event)
        return iid

    def overview(self):
        page, pages, first = 0, 1, None
        while page < pages:
            summary, metadata, jpeg = dense_scan(self.inspector, 'clip.mp4', 0, None, 10, None, page)
            pages = summary.get('pages', 1)
            iid = self.register('video_dense_scan', metadata, jpeg)
            first, page = first or iid, page + 1
        return first

    def test_quick_events_end_to_end(self):
        self.assertEqual(self.flow.answer('clip.mp4', 'sum')['answer'], None) if self.flow.load() else None
        with self.assertRaises(ValueError):
            self.flow.reference('clip.mp4', 'a bar moving', 'fixed camera, not mirrored', {'L->R': 1}, 'x' * 20, 'I0')
        self.flow.start('clip.mp4', 'quick_events', 'one sweep of the bar across the frame', [])
        blocked = self.flow.answer('clip.mp4', 'sum')
        self.assertIsNone(blocked['answer'])
        self.assertTrue(any(m.startswith('overview') for m in blocked['missing_steps']))
        scan = self.overview()
        self.flow.reference('clip.mp4', 'the dark bar', 'fixed camera, image left is left',
                            {'L->R': 1, 'R->L': -1}, 'start side and end side of the bar in the image', scan,
                            subject_appearance='the dark bar')
        summary = inspect_change_events(self.inspector, 'clip.mp4', 0, None, None, None, None, 'high')[0]
        events = self.flow.candidates('clip.mp4', [summary['analysis_id']])['events']
        self.assertGreaterEqual(len(events), 3)
        page_events, roi, _ = self.flow.strip_events(0)
        strip_summary, metadata, jpeg = inspect_event_strips(self.inspector, 'clip.mp4', page_events, roi, 0.2, 8,
                                                             False, 0, 200)
        self.assertEqual([e['event'] for e in strip_summary['events']], [e['event'] for e in events][:6])
        with self.assertRaises(ValueError):  # a strip not shown through the workflow cannot be cited
            self.flow.review('clip.mp4', [dict(event='E01', start='left 0.5', key_moment='mid', end='right 1.0',
                                               decision='include', label='L->R', note='sweeps',
                                               inspection_id=self.register('video_event_strips', metadata, jpeg))])
        iid = self.register('video_event_strips', metadata, jpeg)
        self.flow.record_strip(iid)
        with self.assertRaises(ValueError):  # exclusions need start and end too
            self.flow.review('clip.mp4', [dict(event='E01', decision='exclude', note='nothing', inspection_id=iid)])
        verdicts = []
        for e in events:
            t = e['start_seconds']
            direction = None
            for a, label in ((0.5, 'L->R'), (2.0, 'R->L'), (3.5, 'L->R')):
                if a - 0.4 <= t <= a + 0.5:
                    direction = label
            verdict = dict(event=e['event'], start='bar enters', key_moment='mid sweep', end='bar leaves',
                           decision='include' if direction else 'exclude', label=direction or '', actor_seen='the dark bar', actor_is_subject=True, event_type='sweep',
                           note='strip row', inspection_id=iid)
            if direction:
                mid = (e['motion_peaks_seconds'] or [round((e['start_seconds'] + e['end_seconds']) / 2, 3)])[0]
                verdict.update(key_moment_seconds=mid, key_frames_inspection_id=self.key(e['event'], mid))
            verdicts.append(verdict)
        include = next(v for v in verdicts if v['decision'] == 'include')
        with self.assertRaises(ValueError):  # an included event needs key frames around its decisive frame
            self.flow.review('clip.mp4', [{k: v for k, v in include.items() if not k.startswith('key_frames')}])
        with self.assertRaises(ValueError):  # ... and the key moment must be inside that view
            self.flow.review('clip.mp4', [dict(include, key_moment_seconds=include['key_moment_seconds'] + 0.3)])
        self.assertTrue(all(e['motion_peaks_seconds'] for e in events))  # candidates carry the measured peaks
        tallies = self.flow.review('clip.mp4', verdicts)['tallies_by_label']
        self.assertEqual(tallies, {'L->R': 2, 'R->L': 1})
        self.assertEqual(self.flow.answer('clip.mp4', 'sum')['answer'], '1')
        self.assertEqual(self.flow.answer('clip.mp4', 'percent', ['L->R'])['answer'], '67')
        gate = evidence_repair.check_evidence(self.root, '', 'reasoning\nANSWER: 3')
        self.assertTrue(gate['recovery_requested'])
        self.assertIn('differs', gate['hard_errors'][0])
        gate = evidence_repair.check_evidence(self.root, '', 'ANSWER: 67')
        self.assertEqual(gate['status'], 'accepted')

    def test_gate_lists_missing_steps(self):
        gate = evidence_repair.check_evidence(self.root, '', 'ANSWER: 4')
        self.assertTrue(gate['recovery_requested'])
        self.assertIn('workflow_start', gate['hard_errors'][0])
        self.assertIn('workflow_status', evidence_repair.repair_prompt(gate, 100))

    def test_uniform_labels_require_rechecks(self):
        self.flow.start('clip.mp4', 'quick_events', 'one sweep of the bar across the frame', [])
        scan = self.overview()
        self.flow.reference('clip.mp4', 'the dark bar', 'fixed camera, image left is left',
                            {'L->R': 1, 'R->L': -1}, 'start side and end side of the bar in the image', scan,
                            subject_appearance='the dark bar')
        state = self.flow.load()
        state['events'] = [dict(event=f'E{k + 1:02d}', start_seconds=0.3 + k, end_seconds=0.6 + k, source='t',
                                motion_peaks_seconds=[0.45 + k]) for k in range(5)]
        self.flow.save(state)
        page_events, roi, _ = self.flow.strip_events(0)
        _, metadata, jpeg = inspect_event_strips(self.inspector, 'clip.mp4', page_events, roi, 0.2, 8, False, 0, 200)
        iid = self.register('video_event_strips', metadata, jpeg)
        self.flow.record_strip(iid)
        keys = {f'E{k + 1:02d}': self.key(f'E{k + 1:02d}', 0.45 + k) for k in range(5)}
        result = self.flow.review('clip.mp4', [dict(event=f'E{k + 1:02d}', start='a' * 3, key_moment='mid', end='b' * 3,
                                                    decision='include', label='L->R', note='row', inspection_id=iid, actor_seen='the dark bar', actor_is_subject=True, event_type='sweep',
                                                    key_moment_seconds=0.45 + k,
                                                    key_frames_inspection_id=keys[f'E{k + 1:02d}'])
                                               for k in range(5)])
        self.assertIn('recheck', result)
        self.assertIsNone(self.flow.answer('clip.mp4', 'sum')['answer'])
        _, metadata, jpeg = inspect_event_strips(self.inspector, 'clip.mp4', page_events, roi, 0.2, 12, False, 0, 200)
        again = self.register('video_event_strips', metadata, jpeg)
        self.flow.record_strip(again)
        self.flow.review('clip.mp4', [dict(event=f'E0{k}', start='a' * 3, key_moment='mid', end='b' * 3,
                                           decision='include', label='L->R', note='row', inspection_id=again, actor_seen='the dark bar', actor_is_subject=True, event_type='sweep',
                                           key_moment_seconds=0.45 + (k - 1),
                                           key_frames_inspection_id=keys[f'E0{k}'])
                                      for k in (1, 2, 3)], revision_reason='re-checked start side')
        self.assertEqual(self.flow.answer('clip.mp4', 'count')['answer'], '5')

    def test_key_frames_are_consecutive_native_frames(self):
        self.flow.start('clip.mp4', 'quick_events', 'one sweep of the bar across the frame', [])
        state = self.flow.load()
        state['events'] = [dict(event='E01', start_seconds=2.0, end_seconds=2.5, source='t')]
        self.flow.save(state)
        window = self.flow.key_window('clip.mp4', 'E01', 2.2)
        summary = inspect_event_strips(self.inspector, 'clip.mp4', [window], None, 0, 12, False, 0, 200)[0]
        self.assertEqual(summary['events'][0]['frames'], 12)
        self.assertAlmostEqual(summary['events'][0]['frame_spacing_seconds'], 1 / 30, places=3)
        with self.assertRaises(ValueError):  # far outside the event window
            self.flow.key_window('clip.mp4', 'E01', 4.5)
        iid = self.key('E01', 2.2)
        self.assertTrue(self.flow._key_covers(self.flow.load(), iid, 'E01', 2.2))
        self.assertFalse(self.flow._key_covers(self.flow.load(), iid, 'E01', 2.4))  # moment too near the edge

    def setup_two_events(self, gap):
        self.flow.start('clip.mp4', 'quick_events', 'one sweep of the bar across the frame', [])
        scan = self.overview()
        self.flow.reference('clip.mp4', 'the dark bar', 'fixed camera, image left is left',
                            {'L->R': 1, 'R->L': -1}, 'start side and end side of the bar in the image', scan,
                            subject_appearance='the dark bar')
        state = self.flow.load()
        state['events'] = [dict(event='E01', start_seconds=1.0, end_seconds=1.4, source='t', motion_peaks_seconds=[1.2]),
                           dict(event='E02', start_seconds=1.0 + gap, end_seconds=1.4 + gap, source='t',
                                motion_peaks_seconds=[1.2 + gap])]
        self.flow.save(state)
        rows, roi, _ = self.flow.strip_events(0)
        _, metadata, jpeg = inspect_event_strips(self.inspector, 'clip.mp4', rows, roi, 0.2, 8, False, 0, 200)
        strip = self.register('video_event_strips', metadata, jpeg)
        self.flow.record_strip(strip)
        return strip

    def verdict(self, event, seconds, strip, **extra):
        return dict(event=event, start='bar on the left', key_moment='bar mid frame', end='bar on the right',
                    decision='include', label='L->R', note='sweep', inspection_id=strip,
                    actor_seen='the dark bar', actor_is_subject=True, event_type='sweep',
                    key_moment_seconds=seconds, key_frames_inspection_id=self.key(event, seconds), **extra)

    def test_key_moment_far_from_motion_peak_needs_a_reason(self):
        strip = self.setup_two_events(2.0)
        with self.assertRaises(ValueError):
            self.flow.review('clip.mp4', [self.verdict('E01', 1.6, strip)])
        result = self.flow.review('clip.mp4', [self.verdict('E01', 1.6, strip,
                                                            key_offset_reason='peak frames show only the hand moving')])
        self.assertEqual(result['included'], 1)
        self.assertEqual(self.flow.key_window('clip.mp4', 'E02', None)['name'], 'E02')  # defaults to the peak

    def test_close_included_events_need_confirmation(self):
        strip = self.setup_two_events(0.6)
        result = self.flow.review('clip.mp4', [self.verdict('E01', 1.2, strip), self.verdict('E02', 1.8, strip)])
        self.assertEqual(result['close_pairs']['pairs'], [('E01', 'E02')])
        self.assertIsNone(self.flow.answer('clip.mp4', 'count')['answer'])
        with self.assertRaises(ValueError):  # must cite views of both events and say what separates them
            self.flow.confirm_separate('clip.mp4', ['E01', 'E02'], [strip], 'x')
        self.flow.confirm_separate('clip.mp4', ['E02', 'E01'], [strip],
                                   'the first sweep ends at the right edge before the second begins')
        self.assertEqual(self.flow.answer('clip.mp4', 'count')['answer'], '2')

    def test_close_pair_resolved_by_excluding_one_row(self):
        strip = self.setup_two_events(0.6)
        self.flow.review('clip.mp4', [self.verdict('E01', 1.2, strip), self.verdict('E02', 1.8, strip)])
        self.flow.review('clip.mp4', [dict(event='E02', start='bar mid sweep', key_moment='', end='bar at right',
                                           decision='exclude', note='same sweep as E01, its end', inspection_id=strip)],
                         revision_reason='one action split across two rows')
        self.assertEqual(self.flow.answer('clip.mp4', 'count')['answer'], '1')

    def test_side_labels_are_in_the_actors_own_terms_and_mirrored_for_facing_camera(self):
        strip = self.setup_two_events(2.0)
        scan = self.flow.load()['reference']['inspection_id']
        with self.assertRaises(ValueError):  # image sides are no longer accepted
            self.flow.reference('clip.mp4', 'the dark bar', 'fixed camera', {'L->R': 1, 'R->L': -1},
                                'side of the bar it hits with', scan, side_labels={'image-left': 'L->R', 'image-right': 'R->L'},
                                subject_appearance='the dark bar')
        self.flow.reference('clip.mp4', 'the dark bar', 'fixed camera', {'L->R': 1, 'R->L': -1},
                            'side of the bar it hits with', scan, side_labels={'own-right': 'L->R', 'own-left': 'R->L'},
                            subject_appearance='the dark bar')
        with self.assertRaises(ValueError):  # facing and image side are required
            self.flow.review('clip.mp4', [self.verdict('E01', 1.2, strip)])
        with self.assertRaises(ValueError):  # facing the camera, image-left is their own right -> L->R, not R->L
            self.flow.review('clip.mp4', [dict(self.verdict('E01', 1.2, strip), label='R->L',
                                               actor_facing='toward camera', contact_side_image='image-left')])
        result = self.flow.review('clip.mp4', [dict(self.verdict('E01', 1.2, strip), actor_facing='toward camera',
                                                    contact_side_image='image-left')])
        self.assertEqual(result['tallies_by_label'], {'L->R': 1})
        self.assertEqual(self.flow.load()['verdicts']['E01']['own_side'], 'own-right')
        # A stable measurement on the other image side needs a reason; facing away keeps image = own.
        self.flow.record_side('E02', dict(status='stable', start_side='image-left'), strip)
        with self.assertRaises(ValueError):
            self.flow.review('clip.mp4', [dict(self.verdict('E02', 3.2, strip), actor_facing='away from camera',
                                               contact_side_image='image-right')])
        result = self.flow.review('clip.mp4', [dict(self.verdict('E02', 3.2, strip), actor_facing='away from camera',
                                                    contact_side_image='image-right',
                                                    measurement_override_reason='the bar clearly starts at the right edge')])
        self.assertEqual(result['tallies_by_label'], {'L->R': 2})

    def test_actions_by_someone_else_cannot_be_included(self):
        strip = self.setup_two_events(2.0)
        other = dict(self.verdict('E01', 1.2, strip), actor_seen='a grey bar from the other side', actor_is_subject=False)
        with self.assertRaises(ValueError):
            self.flow.review('clip.mp4', [other])
        with self.assertRaises(ValueError):  # the actor must be stated
            self.flow.review('clip.mp4', [{k: v for k, v in self.verdict('E01', 1.2, strip).items() if k != 'actor_seen'}])
        result = self.flow.review('clip.mp4', [dict(other, decision='exclude', note='the other bar moves, not ours')])
        self.assertEqual(result['included'], 0)

    def test_excluded_event_types_cannot_be_included(self):
        with self.assertRaises(ValueError):  # quick_events must list excluded types
            self.flow.start('clip.mp4', 'quick_events', 'one return of an incoming ball by the bar')
        strip = self.setup_two_events(2.0)
        state = self.flow.load(); state['excluded_types'] = ['serve']; self.flow.save(state)
        with self.assertRaises(ValueError):  # event_type is required
            self.flow.review('clip.mp4', [{k: v for k, v in self.verdict('E01', 1.2, strip).items() if k != 'event_type'}])
        with self.assertRaises(ValueError):  # a serve is not a return
            self.flow.review('clip.mp4', [dict(self.verdict('E01', 1.2, strip), event_type='Serve (first shot of the point)')])
        result = self.flow.review('clip.mp4', [dict(self.verdict('E01', 1.2, strip), event_type='return of an incoming ball')])
        self.assertEqual(result['included'], 1)

    def test_cannot_escape_to_other_after_a_specific_family(self):
        with self.assertRaises(ValueError):  # other needs a reason
            self.flow.start('clip.mp4', 'other', 'what the question asks about the bar')
        self.flow.start('clip.mp4', 'quick_events', 'one sweep of the bar across the frame', [])
        with self.assertRaises(ValueError):
            self.flow.start('clip.mp4', 'other', 'what the question asks about the bar',
                            why_other='the events are too hard to separate, so answer freely instead')
        self.flow.start('clip.mp4', 'quick_events', 'one sweep of the bar across the frame', [])  # restart is fine
        self.assertEqual(self.flow.load()['families_tried'], ['quick_events', 'quick_events'])

    def test_many_candidates_are_paged_not_capped(self):
        self.flow.start('clip.mp4', 'quick_events', 'one sweep of the bar across the frame', [])
        state = self.flow.load()
        state['events'] = [dict(event=f'E{k + 1:02d}', start_seconds=0.05 * k, end_seconds=0.05 * k + 0.1, source='t')
                           for k in range(80)]
        self.flow.save(state)
        rows, _, pages = self.flow.strip_events(13)
        self.assertEqual(pages, 14)
        self.assertEqual([r['name'] for r in rows], ['E79', 'E80'])
        summary = inspect_event_strips(self.inspector, 'clip.mp4', rows, None, 0.2, 8, False, 0, 200)[0]
        self.assertEqual([e['event'] for e in summary['events']], ['E79', 'E80'])

    def test_distinct_entities(self):
        self.flow.start('clip.mp4', 'distinct_entities', 'each different bar that appears')
        scan = self.overview()
        with self.assertRaises(ValueError):  # no frame near the stated time
            self.flow.occurrences('clip.mp4', [dict(id='O1', seconds=99, description='dark bar', inspection_id=scan)])
        self.flow.occurrences('clip.mp4', [dict(id='O1', seconds=0.7, description='dark bar', inspection_id=scan),
                                           dict(id='O2', seconds=2.2, description='dark bar', inspection_id=scan)])
        with self.assertRaises(ValueError):
            self.flow.groups('clip.mp4', {'A': dict(members=['O1'], features='dark tall bar')})
        self.flow.groups('clip.mp4', {'A': dict(members=['O1', 'O2'], features='dark tall bar')})
        self.assertEqual(self.flow.answer('clip.mp4', 'groups')['answer'], '1')


if __name__ == '__main__':
    unittest.main()
