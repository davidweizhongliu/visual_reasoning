"""table_tennis_v1: shots from flight starts/reversals, and the decisive_event family end to end."""
import unittest

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
from change_events import inspect_change_events  # noqa: E402
from event_strips import inspect_event_strips  # noqa: E402
from ball_hits import shots  # noqa: E402
import evidence_repair  # noqa: E402


def rally_track(fps=30.0, cut=None):
    """Right player serves toward the left, the left player returns; a small seated person sits near the
    left player's end. Image x grows to the right; the table runs left-right."""
    left = dict(box=[40, 60, 100, 200], torso=[70, 120], height=140, colours=[['red', 0.6]])
    right = dict(box=[420, 60, 480, 210], torso=[450, 120], height=150, colours=[['yellow', 0.6]])
    seated = dict(box=[120, 40, 140, 80], torso=[130, 60], height=40, colours=[['black', 0.9]])
    ball, persons = {}, {}
    for f in range(90):
        persons[str(f)] = [left, right, seated]
    for f in range(20, 32):       # serve: 400 -> 180
        ball[str(f)] = [400 - 20 * (f - 20), 120, 0.8]
    for f in range(32, 38):       # at the left player's bat: not detected
        ball[str(f)] = [150, 120, 0.05]
    for f in range(38, 52):       # return: 150 -> 360
        ball[str(f)] = [150 + 15 * (f - 38), 118 + (f - 38), 0.8]
    return dict(fps=fps, frames=90, ball=ball, persons=persons, frame_width=520, frame_height=260)


class ShotTests(unittest.TestCase):
    def test_flights_give_serve_and_reversal_with_the_player_behind_the_ball(self):
        hits, rally = shots(rally_track())
        self.assertEqual([h['kind'] for h in hits], ['first flight', 'reversal'])
        serve, ret = hits
        self.assertEqual(serve['hitter']['colours'][0][0], 'yellow')
        self.assertEqual(serve['flight_after']['heading'], 'image-left')
        self.assertEqual(ret['hitter']['colours'][0][0], 'red')  # not the nearer, smaller seated person
        self.assertEqual(ret['flight_after']['heading'], 'image-right')
        self.assertTrue(ret['incoming']['from_opponent'])
        self.assertIn('last_shot', ret)
        self.assertNotIn('last_shot', serve)
        self.assertEqual(len(rally['flights']), 2)
        self.assertTrue(31 / 30 < ret['contact_seconds'] <= 39 / 30)  # where the ball turned back

    def test_no_reversal_across_a_scene_cut(self):
        hits, _ = shots(rally_track(), cuts_seconds=[1.2])
        self.assertEqual([h['kind'] for h in hits], ['first flight', 'first flight'])

    def test_bounce_does_not_start_a_flight(self):
        track = rally_track()
        for f in range(38, 52):  # the return bounces: y goes down and up, x keeps increasing
            track['ball'][str(f)][1] = 120 + (abs(f - 45) * 4)
        self.assertEqual(len(shots(track)[0]), 2)


class DecisiveEventTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, key, overview = W.setUp, W.tearDown, W.register, W.key, W.overview

    def prepared(self):
        self.flow.start('clip.mp4', 'decisive_event', 'the sweep that ends at the right edge last')
        self.overview()
        summary = inspect_change_events(self.inspector, 'clip.mp4', 0, None, None, None, None, 'high')[0]
        events = self.flow.candidates('clip.mp4', [summary['analysis_id']])['events']
        page_events, roi, _ = self.flow.strip_events(0)
        _, metadata, jpeg = inspect_event_strips(self.inspector, 'clip.mp4', page_events, roi, 0.2, 8, False, 0, 200)
        self.flow.record_strip(self.register('video_event_strips', metadata, jpeg))
        return events

    def test_decision_needs_key_frames_outcome_and_every_other_row(self):
        events = self.prepared()
        self.assertIsNone(self.flow.answer('clip.mp4', 'choice')['answer'])  # decision missing
        last = events[-1]
        peak = last['motion_peaks_seconds'][0]
        key = self.key(last['event'], peak)
        outcome = self.key(last['event'], min(peak + 0.25, last['end_seconds'] + 0.4))
        others = {e['event']: 'an earlier sweep, the bar ends elsewhere' for e in events[:-1]}
        args = dict(event=last['event'], decisive_seconds=peak, key_inspection_id=key,
                    actor_seen='the dark bar moving right', outcome_seen='the bar leaves at the right edge',
                    outcome_inspection_id=outcome, option='b', other_events=others)
        for bad in (dict(other_events={}), dict(decisive_seconds=peak + 1.5), dict(option='B2'),
                    dict(outcome_inspection_id=self.overview())):
            with self.subTest(bad=list(bad)), self.assertRaises(ValueError):
                self.flow.decide('clip.mp4', **dict(args, **bad))
        self.flow.decide('clip.mp4', **args)
        self.assertEqual(self.flow.answer('clip.mp4', 'choice')['final_line'], 'ANSWER: B')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: B')['status'], 'accepted')
        self.assertTrue(evidence_repair.check_evidence(self.root, '', 'ANSWER: A')['recovery_requested'])

    def test_a_later_measured_shot_needs_a_reason(self):
        events = self.prepared()
        first = events[0]
        state = self.flow.load()
        state['events'][-1]['ball_hits'] = [dict(hit_id='S02', contact_seconds=events[-1]['motion_peaks_seconds'][0],
                                                  kind='reversal')]
        self.flow.save(state)
        peak = first['motion_peaks_seconds'][0]
        args = dict(event=first['event'], decisive_seconds=peak, key_inspection_id=self.key(first['event'], peak),
                    actor_seen='the dark bar moving right', outcome_seen='the bar reaches the right edge',
                    outcome_inspection_id=self.key(first['event'], peak + 0.25), option='A',
                    other_events={e['event']: 'a later sweep in the other direction' for e in events[1:]})
        with self.assertRaises(ValueError):
            self.flow.decide('clip.mp4', **args)
        self.flow.decide('clip.mp4', **args, later_shot_reason='the later shot is a ball handed back after the point')
        self.assertEqual(self.flow.answer('clip.mp4', 'choice')['answer'], 'A')


if __name__ == '__main__':
    unittest.main()
