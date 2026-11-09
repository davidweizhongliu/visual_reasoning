"""tennis_v6: an included return records the swing on its key frames; a static ball at "contact" is flagged."""
import unittest

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
import test_tennis_v4 as v4
import test_tennis_v5 as v5
from ball_hits import analyse  # noqa: E402


class ContactMotionTests(unittest.TestCase):
    def test_a_ball_that_does_not_move_at_contact_is_static(self):
        track = v5.rally()
        for f in range(150, 154):  # three frames of a "ball" frozen on the near player's kit
            track['ball'][str(f)] = [311, 210, 0.8]
        hits = analyse(track, cuts_seconds=[2.0])
        frozen = hits[-1]
        self.assertTrue(frozen['contact_motion']['static'])
        self.assertTrue(all(not h['contact_motion']['static'] for h in hits[1:-1]))  # real shots move


class SwingTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, key, overview = W.setUp, W.tearDown, W.register, W.key, W.overview
    prepared, verdict = v4.TennisV4Tests.prepared, v4.TennisV4Tests.verdict

    def included(self, strip, event, key, **extra):
        return dict(self.verdict(event, strip), decision='include', label='start', key_moment_seconds=2.2,
                    key_frames_inspection_id=key, actor_seen='the dark bar', actor_is_subject=True,
                    event_type='return of the opponent shot', ball_before='arriving from another player', **extra)

    def test_a_return_needs_the_swing_on_its_key_frames(self):
        events, strip = self.prepared(True)
        second = events[1]['event']
        key = self.key(second, 2.2)
        state = self.flow.load()
        state['events'][1]['ball_hits'][0]['contact_motion'] = dict(points=3, max_step_px=1.4, static=True)
        self.flow.save(state)
        with self.assertRaisesRegex(ValueError, 'actually swinging.*NOT moving'):
            self.flow.review('clip.mp4', [self.included(strip, second, key)])
        for bad in (dict(swing_back_seconds=2.3, swing_through_seconds=2.4),      # contact not between them
                    dict(swing_back_seconds=2.2 - 2 / 30, swing_through_seconds=3.5),  # not a frame of the view
                    dict(swing_back_seconds=2.2 - 2 / 30, swing_through_seconds=2.2 + 2 / 30, swing_seen='x')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.flow.review('clip.mp4', [self.included(strip, second, key, **{'swing_seen': 'racket back then through', **bad})])
        state = self.flow.load()  # tennis_v7: a static ball is never a response, so clear the flag for the success case
        state['events'][1]['ball_hits'][0]['contact_motion']['static'] = False
        self.flow.save(state)
        self.flow.review('clip.mp4', [self.included(strip, second, key, ball_after_contact='back toward the opponent',
                                                    ball_after_seconds=2.2 + 3 / 30, swing_back_seconds=2.2 - 2 / 30,
                                                    swing_through_seconds=2.2 + 2 / 30,
                                                    swing_seen='racket drawn back, then through the ball')])
        self.assertEqual(self.flow.load()['verdicts'][second]['swing_through_seconds'], 2.2 + 2 / 30)

    def test_counts_of_other_actions_need_no_swing(self):
        events, strip = self.prepared(False)
        first = events[0]['event']
        key = self.key(first, 0.7)
        self.flow.review('clip.mp4', [dict(self.verdict(first, strip), decision='include', label='start',
                                           key_moment_seconds=0.7, key_frames_inspection_id=key,
                                           actor_seen='the dark bar', actor_is_subject=True, event_type='serve')])


if __name__ == '__main__':
    unittest.main()
