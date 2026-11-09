"""tennis_v7: implied hits from the rally, ball_after_contact for responses, static balls barred from responses."""
import unittest

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
import test_tennis_v4 as v4
import test_tennis_v5 as v5
from ball_hits import analyse  # noqa: E402


class ImpliedHitTests(unittest.TestCase):
    def test_two_same_end_hits_imply_the_other_players_hit(self):
        track = v5.rally()
        for f in range(90, 104):        # remove the far player's return and its flight: the tracker missed it
            track['ball'].pop(str(f), None)
        for f in range(104, 108):       # the near player's next shot: the ball moves through contact
            track['ball'][str(f)] = [306 + 4 * (f - 104), 215 - 3 * (f - 104), 0.8]
        hits = analyse(track, cuts_seconds=[2.0])
        implied = [h for h in hits if 'implied' in h]
        self.assertEqual(len(implied), 1)
        self.assertEqual(implied[0]['hitter']['half'], 'far')
        self.assertTrue(2.68 < implied[0]['contact_seconds'] < 4.2)

    def test_no_implied_hit_when_the_ends_alternate_or_hits_are_too_close(self):
        self.assertFalse([h for h in analyse(v5.rally(), cuts_seconds=[2.0]) if 'implied' in h])


class ReviewTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, key, overview = W.setUp, W.tearDown, W.register, W.key, W.overview
    prepared, verdict = v4.TennisV4Tests.prepared, v4.TennisV4Tests.verdict

    def included(self, strip, event, key, **extra):
        base_verdict = dict(self.verdict(event, strip), decision='include', label='start', key_moment_seconds=2.2,
                            key_frames_inspection_id=key, actor_seen='the dark bar', actor_is_subject=True,
                            event_type='return of the opponent shot', ball_before='arriving from another player',
                            swing_back_seconds=2.2 - 2 / 30, swing_through_seconds=2.2 + 2 / 30,
                            swing_seen='racket drawn back, then through the ball')
        return dict(base_verdict, **extra)

    def test_a_return_shows_where_the_ball_goes(self):
        events, strip = self.prepared(True)
        second = events[1]['event']
        key = self.key(second, 2.2)
        with self.assertRaisesRegex(ValueError, 'ball_after_contact'):
            self.flow.review('clip.mp4', [self.included(strip, second, key)])
        with self.assertRaisesRegex(ValueError, 'not a return'):
            self.flow.review('clip.mp4', [self.included(strip, second, key, ball_after_contact='not reached',
                                                        ball_after_seconds=2.2 + 3 / 30)])
        with self.assertRaisesRegex(ValueError, 'AFTER the contact'):
            self.flow.review('clip.mp4', [self.included(strip, second, key, ball_after_contact='into the net',
                                                        ball_after_seconds=2.2 - 3 / 30)])
        self.flow.review('clip.mp4', [self.included(strip, second, key, ball_after_contact='into the net',
                                                    ball_after_seconds=2.2 + 3 / 30)])

    def test_a_static_ball_is_never_a_response(self):
        events, strip = self.prepared(True)
        second = events[1]['event']
        key = self.key(second, 2.2)
        state = self.flow.load()
        state['events'][1]['ball_hits'][0]['contact_motion'] = dict(points=3, max_step_px=1.4, static=True)
        self.flow.save(state)
        with self.assertRaisesRegex(ValueError, 'cannot be counted as a return'):
            self.flow.review('clip.mp4', [self.included(strip, second, key, ball_after_contact='back toward the opponent',
                                                        ball_after_seconds=2.2 + 3 / 30)])

    def test_an_implied_hit_is_excluded_only_with_a_reason(self):
        events, strip = self.prepared(True)
        second = events[1]['event']
        state = self.flow.load()
        state['events'][1]['ball_hits'][0]['implied'] = dict(between=['B01', 'B03'], note='the rally continued')
        self.flow.save(state)
        key = self.key(second, 2.2)
        exclude = self.verdict(second, strip, key_moment_seconds=2.2, key_frames_inspection_id=key)
        with self.assertRaisesRegex(ValueError, 'implied_reason'):
            self.flow.review('clip.mp4', [exclude])
        self.flow.review('clip.mp4', [dict(exclude, implied_reason='B03 is a ball kid catching the ball after the point')])


if __name__ == '__main__':
    unittest.main()
