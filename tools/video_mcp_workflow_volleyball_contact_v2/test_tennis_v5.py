"""tennis_v5: measured starts of play (no hit since the last cut, no incoming ball; toss shape) cannot be
counted as returns or dropped from a count of starts of play without the opponent's earlier hit."""
import unittest

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
import test_tennis_v4 as v4
from ball_hits import analyse  # noqa: E402


def rally():
    """A cut at 2 s; the near player tosses (ball still above his head) and serves; the far player returns
    and the ball travels down the court to the near player, who hits again."""
    fps = 25.0
    near = dict(box=[290, 200, 310, 260], torso=[300, 225], height=60, colours=[['red', 0.9]])
    far = dict(box=[295, 30, 305, 60], torso=[300, 45], height=30, colours=[['yellow', 0.8]])
    ball, persons = {}, {str(f): [near, far] for f in range(200)}
    for f in range(52, 67):
        ball[str(f)] = [300 + (f % 3), 186 - 4 * abs(f - 59) / 7, 0.8]   # toss: nearly still above the head
    for f in range(67, 71):
        ball[str(f)] = [312, 205, 0.8]                                   # serve contact
    for f in range(90, 94):
        ball[str(f)] = [300, 45, 0.8]                                    # far player's return
    for f in range(94, 104):
        ball[str(f)] = [300, 60 + 14 * (f - 94), 0.8]                    # travels down the court
    for f in range(104, 108):
        ball[str(f)] = [312, 215, 0.8]                                   # near player's next shot
    return dict(fps=fps, ball=ball, persons=persons, frame_height=300)


class StartOfPlayMeasureTests(unittest.TestCase):
    def test_first_hit_after_a_cut_with_a_toss(self):
        hits = analyse(rally(), cuts_seconds=[2.0])
        serve, ret, shot = hits
        self.assertTrue(serve['start_of_play']['first_hit_since_cut'])
        self.assertFalse(serve['incoming']['from_opponent'])
        self.assertTrue(serve['start_of_play']['toss']['detected'])
        self.assertEqual(serve['start_of_play']['since_seconds'], 2.0)
        for h in (ret, shot):
            self.assertFalse(h['start_of_play']['first_hit_since_cut'])
        self.assertTrue(shot['incoming']['from_opponent'])
        self.assertFalse(shot['start_of_play']['toss']['detected'])  # arrives from the far end: travels too far


def start(hit, seconds=0.0, toss=True):
    return dict(hit, start_of_play=dict(first_hit_since_cut=True, since_seconds=seconds,
                                        toss=dict(detected=toss, points=14, above_head=14, spread_heights=[0.5, 0.9],
                                                  start_distance_heights=1.4)))


class StartOfPlayReviewTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, key, overview = W.setUp, W.tearDown, W.register, W.key, W.overview
    prepared, verdict = v4.TennisV4Tests.prepared, v4.TennisV4Tests.verdict

    def measured(self, counts_responses):
        events, strip = self.prepared(counts_responses)
        state = self.flow.load()
        state['events'][0]['ball_hits'] = [start(state['events'][0]['ball_hits'][0])]
        self.flow.save(state)
        return events, strip

    def test_a_measured_start_is_not_dropped_from_a_count_of_serves(self):
        events, strip = self.measured(False)
        first = events[0]['event']
        key = self.key(first, 0.7)
        base_verdict = self.verdict(first, strip, key_moment_seconds=0.7, key_frames_inspection_id=key,
                                    start_of_play_reason='he slides to a ball that arrived from the far side')
        with self.assertRaisesRegex(ValueError, 'as in a toss.*nothing could have been returned'):
            self.flow.review('clip.mp4', [base_verdict])
        early = self.key(first, 0.3)  # a view of the opponent's contact before it (after the cut at 0 s)
        self.flow.review('clip.mp4', [dict(base_verdict, opponent_hit_seconds=0.3, opponent_hit_inspection_id=early)])
        self.assertEqual(self.flow.load()['verdicts'][first]['opponent_hit_seconds'], 0.3)

    def test_the_opponent_hit_must_lie_after_the_cut_and_before_the_hit(self):
        events, strip = self.measured(False)
        first = events[0]['event']
        key = self.key(first, 0.7)
        with self.assertRaises(ValueError):
            self.flow.review('clip.mp4', [self.verdict(first, strip, key_moment_seconds=0.7, key_frames_inspection_id=key,
                                                       opponent_hit_seconds=0.7, opponent_hit_inspection_id=key)])

    def test_another_players_start_of_play_is_excluded_as_not_the_subject(self):
        events, strip = self.measured(False)
        first = events[0]['event']
        key = self.key(first, 0.7)
        self.flow.review('clip.mp4', [self.verdict(first, strip, key_moment_seconds=0.7, key_frames_inspection_id=key,
                                                   actor_seen='the other player, in blue', actor_is_subject=False)])

    def test_a_measured_start_is_not_counted_as_a_return(self):
        events, strip = self.measured(True)
        first = events[0]['event']
        key = self.key(first, 0.7)
        verdict = dict(self.verdict(first, strip), decision='include', label='start', key_moment_seconds=0.7,
                       key_frames_inspection_id=key, actor_seen='the dark bar', actor_is_subject=True,
                       event_type='return of the opponent shot', ball_before='arriving from another player',
                       ball_reason='the ball comes from the other end of the court', swing_back_seconds=0.7 - 2 / 30,
                       swing_through_seconds=0.7 + 2 / 30, swing_seen='the bar is drawn back, then sweeps through',
                       ball_after_contact='back toward the opponent', ball_after_seconds=0.7 + 3 / 30)
        with self.assertRaisesRegex(ValueError, 'nothing could have been returned'):
            self.flow.review('clip.mp4', [verdict])


if __name__ == '__main__':
    unittest.main()
