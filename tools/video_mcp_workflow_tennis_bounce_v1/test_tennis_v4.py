"""tennis_v4: rows split at measured hits; excluding a measured hit needs key frames (and, for non-responses,
a reason when the hit has no incoming ball)."""
import json
import unittest

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
from event_strips import inspect_event_strips  # noqa: E402


def hit(hit_id, seconds, incoming):
    return dict(hit_id=hit_id, contact_seconds=seconds, contact_frame=int(seconds * 30), window_seconds=[seconds - 0.1, seconds + 0.1],
                points=4, hitter=dict(box=[0, 0, 10, 10], half='near', colours=[]),
                incoming=dict(from_opponent=incoming, points_at_opponent=3 if incoming else 0),
                side=dict(image_side='unclear', offset_px=0, offset_heights=0, share_same_side=0))


class TennisV4Tests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, key, overview = W.setUp, W.tearDown, W.register, W.key, W.overview

    def prepared(self, counts_responses):
        self.flow.start('clip.mp4', 'quick_events', 'one stroke that starts a point', ['rally stroke'],
                        counts_responses=counts_responses)
        scan = self.overview()
        self.flow.reference('clip.mp4', 'the dark bar', 'fixed camera', {'start': 1}, 'the first stroke of a point',
                            scan, subject_appearance='the dark bar')
        # One long burst over two measured hits: the first starts play, the second answers it.
        report = dict(video_path='clip.mp4', interval_seconds=[0, 4.9], region='ball_hits', events=[
            dict(event_id='B01', peak_seconds=0.7, before_seconds=0.4, after_seconds=2.4, hit=hit('B01', 0.7, False)),
            dict(event_id='B02', peak_seconds=2.2, before_seconds=0.6, after_seconds=2.5, hit=hit('B02', 2.2, True))])
        (self.root / 'change_event_reports').mkdir(exist_ok=True)
        (self.root / 'change_event_reports' / 'bfixture.candidates.json').write_text(json.dumps(report))
        events = self.flow.candidates('clip.mp4', ['bfixture'])['events']
        page_events, roi, _ = self.flow.strip_events(0)
        _, metadata, jpeg = inspect_event_strips(self.inspector, 'clip.mp4', page_events, roi, 0.2, 8, False, 0, 200)
        strip = self.register('video_event_strips', metadata, jpeg)
        self.flow.record_strip(strip)
        return events, strip

    def verdict(self, event, strip, **extra):
        return dict(event=event, start='bar enters', key_moment='mid sweep', end='bar leaves', decision='exclude',
                    note='strip row', inspection_id=strip, **extra)

    def test_rows_are_split_between_measured_hits(self):
        events, _ = self.prepared(False)
        self.assertEqual([[h['hit_id'] for h in e['ball_hits']] for e in events], [['B01'], ['B02']])
        self.assertAlmostEqual(events[0]['end_seconds'], 1.45, places=2)
        self.assertEqual(events[0]['motion_peaks_seconds'], [0.7])

    def test_excluding_a_start_of_play_hit_needs_key_frames_and_a_reason(self):
        events, strip = self.prepared(False)
        first = events[0]['event']
        with self.assertRaisesRegex(ValueError, 'NO incoming ball'):  # from a strip alone
            self.flow.review('clip.mp4', [self.verdict(first, strip)])
        key = self.key(first, 0.7)
        with self.assertRaisesRegex(ValueError, 'B01'):  # key frames, but not at the hit
            self.flow.review('clip.mp4', [self.verdict(first, strip, key_moment_seconds=1.2, key_frames_inspection_id=key)])
        with self.assertRaisesRegex(ValueError, 'start_of_play_reason'):
            self.flow.review('clip.mp4', [self.verdict(first, strip, key_moment_seconds=0.7, key_frames_inspection_id=key)])
        self.flow.review('clip.mp4', [self.verdict(first, strip, key_moment_seconds=0.7, key_frames_inspection_id=key,
                                                   start_of_play_reason='the ball arrives from the far player before it')])
        recorded = self.flow.load()['verdicts'][first]
        self.assertEqual(recorded['ball_hit']['hit_id'], 'B01')

    def test_excluding_a_response_hit_needs_key_frames_only(self):
        events, strip = self.prepared(False)
        second = events[1]['event']
        with self.assertRaises(ValueError):
            self.flow.review('clip.mp4', [self.verdict(second, strip)])
        key = self.key(second, 2.2)
        self.flow.review('clip.mp4', [self.verdict(second, strip, key_moment_seconds=2.2, key_frames_inspection_id=key)])

    def test_counting_responses_needs_no_start_of_play_reason(self):
        events, strip = self.prepared(True)
        first = events[0]['event']
        key = self.key(first, 0.7)
        self.flow.review('clip.mp4', [self.verdict(first, strip, key_moment_seconds=0.7, key_frames_inspection_id=key)])


if __name__ == '__main__':
    unittest.main()
