"""Event strips: one dense row per event window; the review takes one cited verdict per event."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from event_strips import inspect_event_strips, review_event_strips
from test_change_events import write_video
from video import VideoInspector
from video_evidence import EvidenceLedger


def sweeping_bar():
    """A bar crosses the frame left->right at 0.5-1.0 s and right->left at 2.0-2.5 s (30 fps, 3 s)."""
    frames = []
    for i in range(90):
        t = i / 30
        frame = np.full((60, 120, 3), 220)
        if 0.5 <= t <= 1.0:
            x = int((t - 0.5) / 0.5 * 110)
        elif 2.0 <= t <= 2.5:
            x = 110 - int((t - 2.0) / 0.5 * 110)
        else:
            x = None
        if x is not None:
            frame[10:50, x:x + 10] = 20
        frames.append(frame)
    return frames


class EventStripTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_video(self.root / 'clip.mp4', sweeping_bar())
        self.inspector = VideoInspector(self.root, timeout=60)
        self.evidence = EvidenceLedger(self.inspector)
        self.events = [dict(start_seconds=0.5, end_seconds=1.0), dict(start_seconds=2.0, end_seconds=2.5)]

    def tearDown(self):
        self.tmp.cleanup()

    def strips(self, **kw):
        summary, metadata, jpeg = inspect_event_strips(self.inspector, 'clip.mp4', self.events, **kw)
        metadata = self.evidence.register('clip.mp4', 'video_event_strips', metadata, jpeg)
        return summary, metadata

    def test_one_dense_row_per_event_with_margin(self):
        summary, metadata = self.strips(frames_per_event=8, margin_seconds=0.1)
        self.assertEqual([e['event'] for e in summary['events']], ['E01', 'E02'])
        for event, (start, end) in zip(summary['events'], [(0.5, 1.0), (2.0, 2.5)]):
            seconds = [f['seconds'] for f in metadata['frames'] if f['event'] == event['event']]
            self.assertEqual(len(seconds), 8)
            self.assertLessEqual(min(seconds), start)
            self.assertGreaterEqual(max(seconds), end)
        short = inspect_event_strips(self.inspector, 'clip.mp4', [dict(start_seconds=1.0, end_seconds=1.1)],
                                     margin_seconds=0, frames_per_event=12)[0]
        self.assertEqual(short['events'][0]['frames'], 4)  # every native frame of a short window

    def test_motion_onset_hint_reports_where_motion_starts(self):
        summary, _ = self.strips(motion_onset=True, margin_seconds=0)
        self.assertEqual([e['motion_onset']['starts_in'] for e in summary['events']], ['left', 'right'])

    def test_review_needs_a_cited_strip_per_event_and_tallies_labels(self):
        summary, metadata = self.strips()
        shown = metadata['inspection_id']
        with self.assertRaises(ValueError):  # cites an inspection that never showed the event
            review_event_strips(self.evidence, self.root, summary['strips_id'],
                                [dict(event='E01', decision='include', label='L->R', note='bar sweeps', inspection_id='Ifake')])
        first = review_event_strips(self.evidence, self.root, summary['strips_id'],
                                    [dict(event='E01', decision='include', label='L->R', note='bar sweeps right', inspection_id=shown)])
        self.assertEqual(first['unreviewed'], ['E02'])
        with self.assertRaises(ValueError):  # a second verdict needs a revision reason
            review_event_strips(self.evidence, self.root, summary['strips_id'],
                                [dict(event='E01', decision='exclude', label='', note='x', inspection_id=shown)])
        done = review_event_strips(self.evidence, self.root, summary['strips_id'],
                                   [dict(event='E02', decision='include', label='R->L', note='bar sweeps left', inspection_id=shown)])
        self.assertEqual(done['tallies_by_label'], {'L->R': 1, 'R->L': 1})
        self.assertEqual(done['unreviewed'], [])
        self.assertNotIn('check', done)

    def test_identical_labels_prompt_a_recheck(self):
        events = [dict(start_seconds=0.1 * k, end_seconds=0.1 * k + 0.2) for k in range(6)]
        summary, metadata, jpeg = inspect_event_strips(self.inspector, 'clip.mp4', events)
        metadata = self.evidence.register('clip.mp4', 'video_event_strips', metadata, jpeg)
        result = review_event_strips(self.evidence, self.root, summary['strips_id'], [
            dict(event=f'E{k + 1:02d}', decision='include', label='left', note='same', inspection_id=metadata['inspection_id'])
            for k in range(6)])
        self.assertIn('same label', result['check'])

    def test_inputs_are_validated(self):
        for bad in ([], [dict(start_seconds=2, end_seconds=1)], [dict(start_seconds=0, end_seconds=99)]):
            with self.assertRaises(ValueError):
                inspect_event_strips(self.inspector, 'clip.mp4', bad)
        with self.assertRaises(ValueError):
            inspect_event_strips(self.inspector, 'clip.mp4', self.events, frames_per_event=40)


if __name__ == '__main__':
    unittest.main()
