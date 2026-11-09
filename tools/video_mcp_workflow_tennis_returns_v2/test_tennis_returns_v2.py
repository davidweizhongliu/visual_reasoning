"""tennis_returns_v2: measured point-structure gates - serve evidence (dead ball, toss, server at the baseline), one
contact one shot, returns validated by the ball's direction change, and stable stroke-side measurements binding."""
import unittest

import numpy as np

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import rally_checks  # noqa: E402
import stroke_side  # noqa: E402
from test_tennis_returns_v1 import CORNERS, LedgerBase, person  # noqa: E402

FAR_BOX = [55, 3, 60, 10]      # feet on the far baseline of the synthetic court (y = 10)
NEAR_BOX = [55, 50, 62, 58]    # feet on the near baseline (y = 58)
INSIDE_BOX = [55, 16, 60, 24]  # feet well inside the far half
TIMING = dict(flights_measured=4, source='measured', typical_interval_seconds=0.5, shortest_flight_seconds=0.2,
              window_seconds=0.25, same_player_min_seconds=0.4, dead_ball_seconds=1.0)
TOSS = dict(start_of_play=dict(toss=dict(detected=True, points=8, above_head=8)), incoming=dict(from_opponent=False))
NO_TOSS = dict(start_of_play=dict(toss=dict(detected=False, points=2)), incoming=dict(from_opponent=False))


def motion(direction, travel=None, samples=6):
    if direction == 'insufficient':
        return dict(samples=1, travel_px=None, direction='insufficient')
    travel = travel if travel is not None else {'toward opponent': 40.0, 'toward hitter': -40.0, 'not moving': 1.0}[direction]
    return dict(samples=samples, span_seconds=0.2, travel_px=travel, direction=direction)


def measured_direction(status='returned', before='toward hitter', after='toward opponent'):
    return dict(status=status, before=motion(before), after=motion(after), threshold_px=5.0, window_seconds=[0.0, 1.0],
                hitter_end='far')


class GateBase(LedgerBase):
    def setup_points(self, points, labels_for=()):
        """points: one list of frame indices per point."""
        e = self.elapsed()
        self.flow.start('clip.mp4', 'return_ledger', 'one return = a shot by the named player answering the '
                                                     'opponent; serves excluded')
        self.overview()
        self.view = self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px',
                                                       frames=[dict(frame_index=1, seconds=e[1])]), b'\xff\xd8')
        self.flow.set_court('clip.mp4', CORNERS, e[1], self.view)
        self.flow.record_court_view(self.view)
        self.points = points
        self.flow.set_rallies('clip.mp4', [dict(point=i + 1, start_seconds=e[max(0, fr[0] - 1)],
                                                end_seconds=e[min(len(e) - 1, fr[-1] + 3)], shots=[e[f] for f in fr],
                                                ending='the last ball goes into the net') for i, fr in enumerate(points)])
        hand = lambda h: dict(hand=h, hand_evidence=dict(inspection_id=self.view, seconds=e[1],
                                                          note='the racket is held in this hand at the serve'))
        self.flow.set_players('clip.mp4', {'A': dict(appearance='white shirt', **hand('right')),
                                           'B': dict(appearance='blue shirt', **hand('left'))},
                              stroke_labels_for=list(labels_for))
        return e

    def ends(self, point, ends, boxes=None):
        """Measured rows for one point: A is at the far end, B at the near end."""
        e = self.elapsed()
        rows = []
        for k, (end, f) in enumerate(zip(ends, self.points[point - 1])):
            box = (boxes or {}).get(k + 1) or (FAR_BOX if end == 'far' else NEAR_BOX)
            rows.append(None if end is None else dict(end=end, hit_id=f'H{point}{k + 1}', contact_seconds=e[f], box=box))
        return rows

    def ev(self, direction=None, trip=None, hits=None, cuts=()):
        return dict(timing=dict(TIMING), cuts=list(cuts), hits=hits if hits is not None else {},
                    direction=direction or (lambda t, end, *bounds: measured_direction()),
                    there_and_back=trip or (lambda t1, t2, end: dict(changed_twice=False)))

    def owners(self, measured, evidence, points=None, **extra):
        points = points or [dict(point=i + 1, far_player='A', near_player='B', inspection_id=self.view)
                            for i in range(len(self.points))]
        return self.flow.set_shot_owners('clip.mp4', points, measured, extra.get('revision_reason', ''), evidence)


class ServeGateTests(GateBase):
    def test_a_serve_needs_a_dead_ball_before_it(self):
        # Point 2's "serve" by A comes 0.2 s after A's own last shot of point 1, with no cut between: live play.
        self.setup_points([[2, 10, 18], [24, 32]])
        measured = {1: self.ends(1, ['far', 'near', 'far']), 2: self.ends(2, ['far', 'near'])}
        hits = {'H11': TOSS, 'H21': TOSS}
        with self.assertRaises(ValueError) as caught:
            self.owners(measured, self.ev(hits=hits))
        text = str(caught.exception)
        self.assertIn('P2S1', text)
        self.assertIn('without serve evidence', text)
        self.assertIn('ball was live', text)
        self.assertIn('both A\'s', text)          # and the same contact listed twice
        self.assertIsNone(self.flow.load().get('owners', {}).get('1'))   # nothing recorded
        # A scene cut between them makes the ball dead (the duplicate rule still holds for one player's contacts).
        with self.assertRaises(ValueError) as caught:
            self.owners(measured, self.ev(hits=hits, cuts=[self.elapsed()[21]]))
        self.assertNotIn('ball was live', str(caught.exception))
        self.assertIn('both A\'s', str(caught.exception))

    def test_a_serve_after_a_long_dead_ball_is_accepted(self):
        self.setup_points([[2, 10, 18], [60, 68]])
        measured = {1: self.ends(1, ['far', 'near', 'far']), 2: self.ends(2, ['far', 'near'])}
        out = self.owners(measured, self.ev(hits={'H11': TOSS, 'H21': TOSS}))
        rows = {r['shot']: r for r in self.flow.owned_shots(self.flow.load())}
        self.assertTrue(rows['P2S1']['serve'])
        self.assertTrue(rows['P2S1']['serve_check']['accepted'])
        self.assertEqual(rows['P2S1']['serve_check']['toss']['source'], 'measured')
        self.assertEqual(out['per_player']['A'], dict(shots=3, serves=2, returns=1))

    def test_a_serve_needs_a_toss_measured_or_shown(self):
        self.setup_points([[2, 10, 18]])
        measured = {1: self.ends(1, ['far', 'near', 'far'])}
        with self.assertRaises(ValueError) as caught:
            self.owners(measured, self.ev(hits={'H11': NO_TOSS}))
        self.assertIn('no toss was measured', str(caught.exception))
        e = self.elapsed()
        iid = self.shot_view('P1S1', 2)
        bad = [dict(point=1, far_player='A', near_player='B', inspection_id=self.view,
                    serve_evidence=[dict(shot=1, inspection_ids=[iid], toss_seconds=e[40], note='x' * 25)])]
        with self.assertRaises(ValueError):   # the toss frame must be a frame of the cited view, before the contact
            self.owners(measured, self.ev(hits={'H11': NO_TOSS}), points=bad)
        good = [dict(point=1, far_player='A', near_player='B', inspection_id=self.view,
                     serve_evidence=[dict(shot=1, inspection_ids=[iid], toss_seconds=e[0],
                                          note='the ball is released above his head and he reaches up to it')])]
        self.owners(measured, self.ev(hits={'H11': NO_TOSS}), points=good)
        row = self.flow.owned_shots(self.flow.load())[0]
        self.assertEqual(row['serve_check']['toss']['source'], 'frames')

    def test_a_server_inside_the_court_is_refused(self):
        self.setup_points([[2, 10, 18]])
        measured = {1: self.ends(1, ['far', 'near', 'far'], boxes={1: INSIDE_BOX})}
        with self.assertRaises(ValueError) as caught:
            self.owners(measured, self.ev(hits={'H11': TOSS}))
        self.assertIn('inside the far baseline', str(caught.exception))
        pos = rally_checks.feet_position(self.flow.load()['court']['homography'], [57.5, 10], 'far', None, 7)
        self.assertLessEqual(pos['metres_in_front_of_baseline'], pos['tolerance_metres'])

    def test_in_progress_start_only_without_earlier_play(self):
        # The footage joins point 1 mid-rally: S1 is not a serve; it counts as a return only with an incoming ball.
        self.setup_points([[2, 10, 18]])
        points = [dict(point=1, far_player='A', near_player='B', inspection_id=self.view, start='in progress')]
        self.owners({1: self.ends(1, ['far', 'near', 'far'])}, self.ev(), points=points)
        rows = self.flow.owned_shots(self.flow.load())
        self.assertEqual([(r['serve'], r['is_return']) for r in rows], [(False, True), (False, True), (False, True)])
        # A second point "in progress" right after point 1, with no cut between, is refused.
        self.tearDown()
        self.setUp()
        self.setup_points([[2, 10, 18], [60, 68]])
        points = [dict(point=1, far_player='A', near_player='B', inspection_id=self.view),
                  dict(point=2, far_player='A', near_player='B', inspection_id=self.view, start='in progress')]
        measured = {1: self.ends(1, ['far', 'near', 'far']), 2: self.ends(2, ['far', 'near'])}
        with self.assertRaises(ValueError) as caught:
            self.owners(measured, self.ev(hits={'H11': TOSS}), points=points)
        self.assertIn('starts "in progress"', str(caught.exception))
        self.owners(measured, self.ev(hits={'H11': TOSS}, cuts=[self.elapsed()[40]]), points=points)


class DuplicateContactTests(GateBase):
    def test_two_shots_of_one_player_too_close_are_one_contact(self):
        # A's last shot of point 1 (frame 18) and A's first of point 2 (frame 24) are 0.2 s apart; a scene cut
        # between them satisfies the dead-ball rule, so only the one-contact rule is at stake.
        self.setup_points([[2, 10, 18], [24, 32]])
        measured = {1: self.ends(1, ['far', 'near', 'far']), 2: self.ends(2, ['far', 'near'])}
        hits, cut = {'H11': TOSS, 'H21': TOSS}, [self.elapsed()[21]]
        with self.assertRaises(ValueError) as caught:
            self.owners(measured, self.ev(hits=hits, cuts=cut))
        text = str(caught.exception)
        self.assertIn('P1S3', text)
        self.assertIn('P2S1', text)
        self.assertIn('one contact listed twice', text)
        self.assertNotIn('without serve evidence', text)
        # Accepted when the ball track shows the ball going to the opponent and back between them.
        self.owners(measured, self.ev(hits=hits, cuts=cut, trip=lambda t1, t2, end: dict(changed_twice=True)))
        # Shots of different players 0.27 s apart (P1S2 B, P1S3 A) are not refused by this rule: only A's pair is.
        problems = self.flow._duplicate_contacts(self.ev(), self.flow.load()['owners'])
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith('P1S3'))

    def test_there_and_back_from_the_track(self):
        fps = 25.0
        ball = {}
        for f in range(50, 76):    # far hitter at t=2.0 and t=3.0: the ball goes down the frame and comes back up
            t = f / fps
            y = 100 + 400 * (t - 2.0) if t <= 2.5 else 300 - 400 * (t - 2.5)
            ball[str(f)] = [200.0, y, 0.9]
        track = dict(fps=fps, ball=ball, frame_height=360)
        self.assertTrue(rally_checks.there_and_back(track, 2.0, 3.0, 'far')['changed_twice'])
        one_way = dict(fps=fps, ball={str(f): [200.0, 100 + 400 * (f / fps - 2.0), 0.9] for f in range(50, 76)},
                       frame_height=360)
        self.assertFalse(rally_checks.there_and_back(one_way, 2.0, 3.0, 'far')['changed_twice'])
        self.assertFalse(rally_checks.there_and_back(track, 2.0, 3.0, 'far', cuts_seconds=[2.5])['changed_twice'])


class ReturnDirectionTests(GateBase):
    def test_a_candidate_without_the_ball_going_back_is_dismissed(self):
        self.setup_points([[2, 10, 18, 26]])
        e = self.elapsed()
        last = e[26]
        direction = lambda t, end, *bounds: (measured_direction('not toward opponent', 'toward hitter', 'not moving')
                                    if abs(t - last) < 1e-6 else measured_direction())
        with self.assertRaises(ValueError) as caught:
            self.owners({1: self.ends(1, ['far', 'near', 'far', 'near'])},
                        self.ev(hits={'H11': TOSS}, direction=direction))
        text = str(caught.exception)
        self.assertIn('P1S4', text)
        self.assertIn('dismissed as a return', text)
        self.assertIn('not moving (1.0 px', text)      # the measurement is shown
        # The last shot of a point has no following measured shot: frames cannot override the track there.
        iid = self.shot_view('P1S4', 26)
        reads = [dict(shot=4, inspection_ids=[iid], swing_back_seconds=e[23], contact_seconds=e[26],
                      ball_after=[[e[27], 50, 40], [e[28], 50, 20]], note='he swings and the ball flies back')]
        points = [dict(point=1, far_player='A', near_player='B', inspection_id=self.view, ball_reads=reads)]
        with self.assertRaises(ValueError):
            self.owners({1: self.ends(1, ['far', 'near', 'far', 'near'])},
                        self.ev(hits={'H11': TOSS}, direction=direction), points=points)

    def test_a_static_hit_with_no_ball_going_back_is_no_stroke(self):
        # The last listed shot matches only a static measured hit (the tracker on a player standing still); the
        # track is too sparse after it. Frames cannot turn it into a return: it is dismissed with the measurement.
        self.setup_points([[2, 10, 18, 26]])
        e = self.elapsed()
        sparse = lambda t, end, *bounds: (measured_direction('unmeasured', 'toward hitter', 'insufficient')
                                          if abs(t - e[26]) < 1e-6 else measured_direction())
        measured = {1: self.ends(1, ['far', 'near', 'far', 'near'])}
        measured[1][3] = dict(end=None, why_not='static', static_hit=dict(hit_id='B09', max_step_px=1.2))
        iid = self.shot_view('P1S4', 26)
        added = [dict(shot=4, inspection_id=iid, stroke_seconds=e[26], ball_leaving_seconds=e[28],
                      note='he reaches up and the ball leaves the racket')]
        reads = [dict(shot=4, inspection_ids=[iid], swing_back_seconds=e[24], contact_seconds=e[26],
                      ball_after=[[e[27], 50, 40], [e[28], 50, 20]], note='racket back, then the ball flies away')]
        points = [dict(point=1, far_player='A', near_player='B', inspection_id=self.view, added_shots=added,
                       ball_reads=reads)]
        with self.assertRaises(ValueError) as caught:
            self.owners(measured, self.ev(hits={'H11': TOSS}, direction=sparse), points=points)
        self.assertIn('B09', str(caught.exception))
        self.assertIn('is static', str(caught.exception))
        # The measured ends report the static hit for such a shot.
        import shot_owners
        hits = [dict(hit_id='B01', contact_seconds=1.0, window_seconds=[0.95, 1.05], hitter=dict(box=[0, 0, 4, 8], half='far'),
                     contact_motion=dict(static=True, max_step_px=0.5), start_of_play=dict(first_hit_since_cut=False))]
        out, _ = shot_owners.measure_ends([dict(point=1, start_seconds=0.5, end_seconds=1.5, shots=[1.0])], hits, fps=30)
        self.assertEqual(out[1][0]['static_hit'], dict(hit_id='B01', max_step_px=0.5))

    def test_a_ball_already_travelling_to_the_opponent_is_no_new_contact(self):
        before, after = motion('toward opponent'), motion('toward opponent')
        self.assertEqual(rally_checks.classify(before, after), 'no direction change')
        self.assertEqual(rally_checks.classify(motion('toward hitter'), after), 'returned')
        self.assertEqual(rally_checks.classify(motion('insufficient'), after), 'returned')
        self.assertEqual(rally_checks.classify(motion('toward hitter'), motion('insufficient')), 'unmeasured')

    def test_sparse_track_needs_frame_reads_and_mid_rally_frames_can_confirm(self):
        self.setup_points([[2, 10, 18, 26]])
        e = self.elapsed()
        sparse = lambda t, end, *bounds: (measured_direction('unmeasured', 'insufficient', 'insufficient')
                                 if abs(t - e[18]) < 1e-6 else measured_direction())
        with self.assertRaises(ValueError) as caught:
            self.owners({1: self.ends(1, ['far', 'near', 'far', 'near'])},
                        self.ev(hits={'H11': TOSS}, direction=sparse))
        self.assertIn('ball_reads', str(caught.exception))
        iid = self.shot_view('P1S3', 18)
        # A is at the far end: toward the opponent is DOWN the image (y grows). Reads going up are refused.
        wrong = [dict(shot=3, inspection_ids=[iid], swing_back_seconds=e[16], contact_seconds=e[18],
                      ball_after=[[e[19], 50, 30], [e[20], 50, 20]], note='racket back, then through the ball')]
        with self.assertRaises(ValueError):
            self.owners({1: self.ends(1, ['far', 'near', 'far', 'near'])},
                        self.ev(hits={'H11': TOSS}, direction=sparse),
                        points=[dict(point=1, far_player='A', near_player='B', inspection_id=self.view, ball_reads=wrong)])
        right = [dict(wrong[0], ball_after=[[e[19], 50, 20], [e[20], 50, 32]])]
        self.owners({1: self.ends(1, ['far', 'near', 'far', 'near'])}, self.ev(hits={'H11': TOSS}, direction=sparse),
                    points=[dict(point=1, far_player='A', near_player='B', inspection_id=self.view, ball_reads=right)])
        rows = {r['shot']: r for r in self.flow.owned_shots(self.flow.load())}
        self.assertEqual(rows['P1S3']['return_check']['source'], 'frames')
        self.assertTrue(rows['P1S3']['is_return'])
        # Mid-rally, with the opponent's next shot a measured hit, frames may confirm a stroke the track dismissed.
        dismissed = lambda t, end, *bounds: (measured_direction('not toward opponent', 'toward hitter', 'not moving')
                                    if abs(t - e[18]) < 1e-6 else measured_direction())
        self.owners({1: self.ends(1, ['far', 'near', 'far', 'near'])},
                    self.ev(hits={'H11': TOSS}, direction=dismissed), revision_reason='re-checked with frames',
                    points=[dict(point=1, far_player='A', near_player='B', inspection_id=self.view, ball_reads=right)])

    def test_direction_from_a_synthetic_track(self):
        fps = 25.0
        timing = dict(TIMING, window_seconds=0.5)
        # Far hitter at t = 2.0 s: the ball comes up the frame to him, then goes back down.
        ball = {str(f): [200.0, 100 + 300 * abs(f / fps - 2.0), 0.9] for f in range(38, 63)}
        track = dict(fps=fps, ball=ball, frame_height=360)
        self.assertEqual(rally_checks.direction(track, 2.0, 'far', timing)['status'], 'returned')
        # The same ball seen from a near hitter's side is not sent toward his opponent.
        self.assertEqual(rally_checks.direction(track, 2.0, 'near', timing)['status'], 'not toward opponent')
        # The ball stops at the player (the tracker stuck on him): stuck detections are dropped -> unmeasured.
        still = {str(f): ([200.0, 100 + 300 * (2.0 - f / fps), 0.9] if f <= 50 else [200.0, 100.0, 0.9])
                 for f in range(38, 63)}
        d = rally_checks.direction(dict(fps=fps, ball=still, frame_height=360), 2.0, 'far', timing)
        self.assertEqual(d['status'], 'unmeasured')
        self.assertEqual(d['before']['direction'], 'toward hitter')
        # Jitter around one place after "contact": enough samples, no travel -> not toward the opponent.
        rng = np.random.default_rng(0)
        jitter = dict(still, **{str(f): [200.0 + rng.uniform(-8, 8), 100.0 + rng.uniform(-8, 8), 0.9]
                                for f in range(51, 63)})
        self.assertEqual(rally_checks.direction(dict(fps=fps, ball=jitter, frame_height=360), 2.0, 'far', timing)['status'],
                         'not toward opponent')

    def test_an_outgoing_track_must_start_at_the_contact(self):
        fps = 25.0
        timing = dict(TIMING, window_seconds=0.6)
        # Incoming to a far hitter at (200, 100) at t = 2.0; afterwards detections move down the frame but along a
        # line that passes nowhere near him (another object), so the track does not measure a return.
        ball = {str(f): [200.0, 100 + 300 * (2.0 - f / fps), 0.9] for f in range(36, 50)}
        ball['50'] = [200.0, 100.0, 0.9]
        ball.update({str(f): [420.0 + 2 * (f - 51), 200.0 + 8 * (f - 51), 0.9] for f in range(51, 65)})
        d = rally_checks.direction(dict(fps=fps, ball=ball, frame_height=360), 2.0, 'far', timing)
        self.assertEqual(d['status'], 'unmeasured')
        self.assertFalse(d['origin']['starts_at_contact'])
        # Detections jumping between unrelated places are not one flight.
        rng = np.random.default_rng(1)
        jumpy = dict(ball, **{str(f): [float(rng.uniform(0, 600)), float(rng.uniform(0, 360)), 0.9] for f in range(51, 65)})
        self.assertEqual(rally_checks.direction(dict(fps=fps, ball=jumpy, frame_height=360), 2.0, 'far', timing)
                         ['after']['direction'], 'insufficient')

    def test_clip_timing_comes_from_the_measured_hits(self):
        def hit(t, half, static=False, implied=False):
            return dict(contact_seconds=t, hitter=dict(half=half), contact_motion=dict(static=static),
                        **({'implied': {}} if implied else {}))
        hits = [hit(1.0, 'far'), hit(2.2, 'near'), hit(3.0, 'far'), hit(3.1, 'far', static=True),
                hit(4.4, 'near'), hit(5.0, 'far', implied=True), hit(20.0, 'far')]
        t = rally_checks.clip_timing(hits, cuts_seconds=[], fps=25)
        self.assertEqual(t['flights_measured'], 3)                 # 1.2, 0.8, 1.4 (static/implied/long gaps dropped)
        self.assertAlmostEqual(t['typical_interval_seconds'], 1.2)
        self.assertAlmostEqual(t['shortest_flight_seconds'], 0.8)
        self.assertAlmostEqual(t['same_player_min_seconds'], 1.6)
        self.assertAlmostEqual(t['dead_ball_seconds'], 2.4)
        self.assertEqual(rally_checks.clip_timing([], fps=25)['source'], 'tracker default (no measured flights)')


class StrokeOverrideTests(GateBase):
    def labelled(self):
        self.setup_points([[2, 10, 18, 26, 34]], labels_for=('A',))
        self.owners({1: self.ends(1, ['far', 'near', 'far', 'near', 'far'])}, self.ev(hits={'H11': TOSS}))
        return self.elapsed()

    def stroke(self, k, label, side, measure, **extra):
        e = self.elapsed()
        shot = f'P1S{k}'
        iid = self.shot_view(shot, self.points[0][k - 1])
        self.flow.record_stroke_measure(shot, measure)
        return dict(shot=shot, label=label, actor_facing='toward camera', contact_side_image=side,
                    contact_seconds=e[self.points[0][k - 1]], key_frames_inspection_id=iid,
                    note='the racket meets the ball beside the body', **extra)

    def test_a_stable_measurement_decides_unless_it_posed_someone_else(self):
        e = self.labelled()
        stable = dict(status='stable', label='backhand', side='image-right', facing='toward camera', own_side='own-left',
                      contact_seconds=e[18], hitter_check=dict(distance_hitter_heights=0.1, mismatch=False))
        for extra in ({}, dict(measurement_note='I read the racket on his right side in the frames, so forehand'),
                      dict(measurement_override='posed person is not the hitter')):
            with self.assertRaises(ValueError):
                self.flow.set_strokes('clip.mp4', [self.stroke(3, 'forehand', 'image-left', stable, **extra)])
        wrong_person = dict(stable, hitter_check=dict(distance_hitter_heights=1.8, mismatch=True))
        with self.assertRaises(ValueError):   # the override must be named
            self.flow.set_strokes('clip.mp4', [self.stroke(3, 'forehand', 'image-left', wrong_person)])
        self.flow.set_strokes('clip.mp4', [self.stroke(3, 'forehand', 'image-left', wrong_person,
                                                       measurement_override='posed person is not the hitter')])
        self.assertEqual(self.flow.load()['strokes']['P1S3']['measurement_override']['reason'],
                         'posed person is not the hitter')
        # Uncertain measurements are decided from the frames.
        self.flow.set_strokes('clip.mp4', [self.stroke(5, 'forehand', 'image-left',
                                                       dict(status='uncertain', label='backhand', contact_seconds=e[34]))])

    def test_a_stable_measurement_must_cover_the_cited_contact(self):
        e = self.labelled()
        away = dict(status='stable', label='forehand', side='image-left', facing='toward camera', own_side='own-right',
                    contact_seconds=e[18] + 0.2)
        with self.assertRaises(ValueError) as caught:
            self.flow.set_strokes('clip.mp4', [self.stroke(3, 'forehand', 'image-left', away)])
        self.assertIn('contact_seconds', str(caught.exception))
        self.flow.set_strokes('clip.mp4', [self.stroke(3, 'forehand', 'image-left', dict(away, contact_seconds=e[18]))])
        self.assertEqual(len(self.flow.load()['stroke_measures']['P1S3']['history']), 1)   # the earlier reading is kept

    def test_hitter_check_measures_the_posed_person(self):
        track = [person(+1, 160) for _ in range(5)]   # keypoints around x 70..160, y 65..300 (crop pixels)
        crop, scale = (100, 50, 400, 350), 2.0
        here = stroke_side.hitter_check(track, (2, 10), crop, scale, [130, 80, 190, 200])
        self.assertFalse(here['mismatch'])
        elsewhere = stroke_side.hitter_check(track, (2, 10), crop, scale, [300, 80, 360, 200])
        self.assertTrue(elsewhere['mismatch'])
        self.assertIsNone(stroke_side.hitter_check(track, (2, 10), crop, scale, None))


if __name__ == '__main__':
    unittest.main()
