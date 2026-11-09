"""tennis_returns_v1: the return ledger - shots from the rally, owners by measured court end with alternation, serves
excluded, stroke sides mirrored for a player facing the camera, measurement contradictions noted, answer ops."""
import unittest

import numpy as np

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import evidence_repair  # noqa: E402
import shot_owners  # noqa: E402
import stroke_side  # noqa: E402
from workflow import own_side, stroke_label, _round_half_up  # noqa: E402

CORNERS = [[30, 10], [90, 10], [110, 58], [10, 58]]   # the synthetic clip is 120 x 60


class LedgerBase(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview

    def elapsed(self):
        return self.inspector._load('clip.mp4')['elapsed']

    def shot_view(self, shot, frame):
        e = self.elapsed()
        frames = [dict(frame_index=i, seconds=e[i]) for i in range(max(0, frame - 5), min(len(e), frame + 7))]
        iid = self.register('video_event_strips', dict(video_path='clip.mp4', coordinate_system='px', frames=frames),
                            b'\xff\xd8')
        self.flow.record_shot_view(iid, shot)
        return iid

    def prepared(self, n_shots=4, labels_for=('A',)):
        e = self.elapsed()
        self.flow.start('clip.mp4', 'return_ledger', 'one return = a shot by the named player answering the '
                                                     'opponent; serves excluded')
        self.overview()
        self.view = self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px',
                                                       frames=[dict(frame_index=1, seconds=e[1])]), b'\xff\xd8')
        self.flow.set_court('clip.mp4', CORNERS, e[1], self.view)
        self.flow.record_court_view(self.view)
        self.frames = [2 + 8 * k for k in range(n_shots)]
        self.flow.set_rallies('clip.mp4', [dict(point=1, start_seconds=e[0], end_seconds=e[self.frames[-1] + 10],
                                                shots=[e[f] for f in self.frames], ending='the last ball goes into the net')])
        hand = lambda h: dict(hand=h, hand_evidence=dict(inspection_id=self.view, seconds=e[1],
                                                          note='the racket is held in this hand at the serve'))
        self.flow.set_players('clip.mp4', {'A': dict(appearance='white shirt', **hand('right')),
                                           'B': dict(appearance='blue shirt', **hand('left'))},
                              stroke_labels_for=list(labels_for))
        return e

    def measured(self, ends):
        e = self.elapsed()
        return {1: [None if end is None else dict(end=end, hit_id=f'B{k + 1:02d}', contact_seconds=e[f], box=[0, 0, 4, 8])
                    for k, (end, f) in enumerate(zip(ends, self.frames))]}

    def point(self, **extra):
        return [dict(point=1, far_player='A', near_player='B', inspection_id=self.view, **extra)]


class OwnerTests(LedgerBase):
    def test_two_consecutive_shots_from_one_end_need_a_rule_exception(self):
        self.prepared(n_shots=4)
        same = self.measured(['far', 'far', 'near', 'far'])
        with self.assertRaises(ValueError) as caught:
            self.flow.set_shot_owners('clip.mp4', self.point(), same)
        self.assertIn('alternate', str(caught.exception))
        with self.assertRaises(ValueError):   # an exception must be shown in frames of those shots
            self.flow.set_shot_owners('clip.mp4', self.point(rule_exceptions=[dict(
                after_shot=1, kind='second serve', reason='the first serve is a fault into the net', inspection_id=self.view)]), same)
        iid = self.shot_view('P1S2', self.frames[1])
        out = self.flow.set_shot_owners('clip.mp4', self.point(rule_exceptions=[dict(
            after_shot=1, kind='second serve', reason='the first serve is a fault into the net', inspection_id=iid)]), same)
        rows = {r['shot']: r for r in self.flow.owned_shots(self.flow.load())}
        self.assertTrue(rows['P1S1']['serve'] and rows['P1S2']['serve'])
        self.assertEqual([r['is_return'] for r in rows.values()], [False, False, True, True])
        self.assertEqual(out['per_player']['A'], dict(shots=3, serves=2, returns=1))

    def test_serves_are_not_returns(self):
        self.prepared(n_shots=5, labels_for=())
        self.flow.set_shot_owners('clip.mp4', self.point(), self.measured(['far', 'near', 'far', 'near', 'far']))
        self.assertEqual(self.flow.answer('clip.mp4', 'returns', labels=['A'])['answer'], '2')   # S3, S5 (S1 serve)
        self.assertEqual(self.flow.answer('clip.mp4', 'returns', labels=['B'])['answer'], '2')   # S2, S4

    def test_an_unmeasured_motion_is_not_a_shot_without_key_frames(self):
        self.prepared(n_shots=4)
        gap = self.measured(['far', 'near', None, 'near'])
        with self.assertRaises(ValueError) as caught:
            self.flow.set_shot_owners('clip.mp4', self.point(), gap)
        self.assertIn('no ball hit was measured', str(caught.exception))
        iid = self.shot_view('P1S3', self.frames[2])
        e = self.elapsed()
        self.flow.set_shot_owners('clip.mp4', self.point(added_shots=[dict(
            shot=3, inspection_id=iid, stroke_seconds=e[self.frames[2]], ball_leaving_seconds=e[self.frames[2] + 2],
            note='the racket meets the ball and it flies back over the net')]), gap)
        rows = {r['shot']: r for r in self.flow.owned_shots(self.flow.load())}
        self.assertEqual((rows['P1S3']['end'], rows['P1S3']['player'], rows['P1S3']['end_source']), ('far', 'A', 'added'))
        # Anything that is not a listed shot cannot be labelled or counted.
        for bogus in ('E05', 'P1S9', 'P2S1'):
            with self.assertRaises(ValueError):
                self.flow.set_strokes('clip.mp4', [dict(shot=bogus, label='forehand', actor_facing='toward camera',
                                                        contact_side_image='image-left', contact_seconds=e[10],
                                                        key_frames_inspection_id=iid, note='a racket swing at the ball')])

    def test_an_added_shot_cannot_break_the_alternation(self):
        self.prepared(n_shots=4)
        iid = self.shot_view('P1S3', self.frames[2])
        e = self.elapsed()
        with self.assertRaises(ValueError):   # S2 and S4 measured at the same end leave no end for S3 either way
            self.flow.set_shot_owners('clip.mp4', self.point(added_shots=[dict(
                shot=3, inspection_id=iid, stroke_seconds=e[self.frames[2]], ball_leaving_seconds=e[self.frames[2] + 2],
                note='the racket meets the ball and it flies back over the net')]),
                self.measured(['far', 'near', None, 'far']))

    def test_measured_ends_match_shots_to_real_hits_only(self):
        hits = [dict(hit_id='B01', contact_seconds=1.0, window_seconds=[0.95, 1.05], hitter=dict(box=[0, 0, 4, 8], half='far'),
                     contact_motion=dict(static=False), start_of_play=dict(first_hit_since_cut=True)),
                dict(hit_id='B02', contact_seconds=2.0, window_seconds=[1.95, 2.05], hitter=dict(box=[0, 50, 4, 58], half='near'),
                     contact_motion=dict(static=True, max_step_px=0.5), start_of_play=dict(first_hit_since_cut=False)),
                dict(hit_id='B03', contact_seconds=3.0, window_seconds=[2.95, 3.05], hitter=dict(box=[0, 0, 4, 8], half='far'),
                     contact_motion=dict(static=False), start_of_play=dict(first_hit_since_cut=False))]
        rallies = [dict(point=1, start_seconds=0.5, end_seconds=3.5, shots=[1.0, 2.0])]
        out, unlisted = shot_owners.measure_ends(rallies, hits, fps=30)
        self.assertEqual(out[1][0]['end'], 'far')
        self.assertIsNone(out[1][1]['end'])
        self.assertIn('static', out[1][1]['why_not'])
        self.assertEqual([h['hit_id'] for h in unlisted[1]], ['B03'])


class StrokeTests(LedgerBase):
    def owned(self):
        self.prepared(n_shots=17)
        self.flow.set_shot_owners('clip.mp4', self.point(), self.measured(['far' if k % 2 == 0 else 'near' for k in range(17)]))
        return self.elapsed()

    def stroke(self, k, label, side, facing='toward camera', **extra):
        e = self.elapsed()
        shot = f'P1S{k}'
        iid = self.shot_view(shot, self.frames[k - 1])
        self.flow.record_stroke_measure(shot, extra.pop('measure', dict(status='unavailable', reason='no pose')))
        return dict(shot=shot, label=label, actor_facing=facing, contact_side_image=side,
                    contact_seconds=e[self.frames[k - 1]], key_frames_inspection_id=iid,
                    note='the racket meets the ball beside the body', **extra)

    def test_side_is_mirrored_for_a_player_facing_the_camera(self):
        self.assertEqual(own_side('image-left', 'toward camera'), 'own-right')
        self.assertEqual(own_side('image-left', 'away from camera'), 'own-left')
        self.assertEqual(stroke_label('own-right', 'right'), 'forehand')
        self.assertEqual(stroke_label('own-right', 'left'), 'backhand')
        self.owned()
        # A (right-handed) is at the far end, facing the camera: contact on image-left is his right, a forehand.
        with self.assertRaises(ValueError):
            self.flow.set_strokes('clip.mp4', [self.stroke(3, 'backhand', 'image-left')])
        self.flow.set_strokes('clip.mp4', [self.stroke(3, 'forehand', 'image-left')])
        # Recording him with his back to the camera at the far end contradicts his court end: a note is needed.
        with self.assertRaises(ValueError):
            self.flow.set_strokes('clip.mp4', [self.stroke(5, 'forehand', 'image-right', facing='away from camera')])
        self.flow.set_strokes('clip.mp4', [self.stroke(5, 'forehand', 'image-right', facing='away from camera',
                                                       facing_note='he has turned fully sideways to chase a wide ball')])
        with self.assertRaises(ValueError):   # serves are not labelled
            self.flow.set_strokes('clip.mp4', [self.stroke(1, 'forehand', 'image-left')])

    def test_a_label_against_a_stable_measurement_needs_a_note(self):
        self.owned()
        stable = dict(status='stable', label='backhand', side='image-right', facing='toward camera', own_side='own-left')
        with self.assertRaises(ValueError) as caught:
            self.flow.set_strokes('clip.mp4', [self.stroke(3, 'forehand', 'image-left', measure=stable)])
        self.assertIn('measurement_override', str(caught.exception))
        # tennis_returns_v2 (changed from v1): a free-text measurement_note no longer overrides a stable measurement.
        with self.assertRaises(ValueError):
            self.flow.set_strokes('clip.mp4', [self.stroke(3, 'forehand', 'image-left', measure=stable,
                                                           measurement_note='the pose model took the left arm; the racket is in the right hand at contact')])
        self.flow.set_strokes('clip.mp4', [self.stroke(3, 'backhand', 'image-right', measure=stable)])
        uncertain = dict(status='uncertain', label='backhand')
        self.flow.set_strokes('clip.mp4', [self.stroke(5, 'forehand', 'image-left', measure=uncertain)])
        with self.assertRaises(ValueError):   # a measurement must at least be attempted
            e = self.elapsed()
            self.flow.set_strokes('clip.mp4', [dict(shot='P1S7', label='forehand', actor_facing='toward camera',
                                                    contact_side_image='image-left', contact_seconds=e[self.frames[6]],
                                                    key_frames_inspection_id=self.shot_view('P1S7', self.frames[6]),
                                                    note='the racket meets the ball beside the body')])

    def test_answer_ops_and_half_up_ratio(self):
        self.owned()
        self.assertIsNone(self.flow.answer('clip.mp4', 'ratio', labels=['A', 'forehand'])['answer'])  # labels missing
        # A's returns: S3, S5, ..., S17 (8); three forehands -> 37.5 % -> 38.
        strokes = [self.stroke(k, 'forehand' if k in (3, 5, 7) else 'backhand',
                               'image-left' if k in (3, 5, 7) else 'image-right') for k in range(3, 18, 2)]
        self.flow.set_strokes('clip.mp4', strokes)
        self.assertEqual(self.flow.answer('clip.mp4', 'returns', labels=['A'])['answer'], '8')
        self.assertEqual(self.flow.answer('clip.mp4', 'returns_with', labels=['A', 'forehand'])['answer'], '3')
        self.assertEqual(self.flow.answer('clip.mp4', 'ratio', labels=['A', 'forehand'])['answer'], '38')
        self.assertEqual((_round_half_up(12.5), _round_half_up(62.5), _round_half_up(37.4)), (13, 63, 37))
        with self.assertRaises(ValueError):   # B's returns were not labelled
            self.flow.answer('clip.mp4', 'ratio', labels=['B', 'forehand'])
        with self.assertRaises(ValueError):
            self.flow.answer('clip.mp4', 'option', labels=['ratio', 'A', 'forehand'], value='C', derivation='most are backhands')
        self.assertEqual(self.flow.answer('clip.mp4', 'option', labels=['ratio', 'A', 'forehand'], value='C',
                                          derivation='38 percent forehands, option C')['answer'], 'C')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: C')['status'], 'accepted')


def person(order, wrist_x, face=0.9, limbs=0.8, jitter=0.0, rng=None):
    """A synthetic pose: torso centred at x=100, torso length 100 px. order +1 puts the model's LEFT shoulder and
    hip on image-right (facing the camera), -1 on image-left (back to it). The acting (right) wrist at wrist_x."""
    k = np.zeros((17, 2))
    k[[5, 6]] = [[100 + 20 * order, 100], [100 - 20 * order, 100]]
    k[[11, 12]] = [[100 + 15 * order, 200], [100 - 15 * order, 200]]
    k[[0, 1, 2]] = [[100, 70], [95, 65], [105, 65]]
    k[[7, 8, 9]] = [[100 + 30 * order, 150], [100 - 30 * order, 150], [100 + 30 * order, 190]]
    k[[13, 14, 15, 16]] = [[100, 250], [100, 250], [100, 300], [100, 300]]
    k[10] = [wrist_x, 150]
    if rng is not None:
        k = k + rng.normal(0, jitter, k.shape)
    scores = [face] * 3 + [0.9] * 4 + [limbs] * 6 + [limbs] * 4
    scores[7:11] = [limbs] * 4
    return dict(keypoints=k.tolist(), keypoint_scores=scores)


def swing(order, side, face, court_end, rng, n=28, fps=30.0, contact=20):
    """The right wrist drawn back on image side `side` (+1 right, -1 left), swept across the body fastest at contact."""
    track, times = [], []
    for i in range(n):
        x = 100 - side * 60 * np.tanh((i - contact) / 2.0)
        track.append(person(order, x, face=face, jitter=0.5, rng=rng))
        times.append(i / fps)
    return stroke_side.analyse(track, times, contact / fps, fps, source_px=1.0, court_end=court_end, hand='right')[0]


class StrokeSideMeasureTests(unittest.TestCase):
    def test_camera_facing_player_is_mirrored(self):
        rng = np.random.default_rng(0)
        # Facing the camera (far end): racket back on image-left = his right = a right-hander's forehand.
        far = swing(order=+1, side=-1, face=0.95, court_end='far', rng=rng)
        self.assertEqual((far['side'], far['facing'], far['own_side'], far['label']),
                         ('image-left', 'toward camera', 'own-right', 'forehand'))
        self.assertEqual(far['status'], 'stable')
        # Back to the camera (near end): the same image side is his left = a backhand.
        near = swing(order=-1, side=-1, face=0.2, court_end='near', rng=rng)
        self.assertEqual((near['side'], near['facing'], near['own_side'], near['label']),
                         ('image-left', 'away from camera', 'own-left', 'backhand'))
        self.assertEqual(near['status'], 'stable')

    def test_conflicting_facing_cues_are_uncertain(self):
        rng = np.random.default_rng(1)
        # Keypoints say facing the camera, the court end says back to it: the tie goes to the court end, and the
        # conflict makes the measurement uncertain. Face visibility is reported but does not vote.
        result = swing(order=+1, side=+1, face=0.95, court_end='near', rng=rng)
        self.assertEqual(result['facing'], 'away from camera')
        self.assertEqual(result['status'], 'uncertain')
        self.assertEqual(result['facing_detail']['cues']['face_visibility']['facing'], 'toward camera')
        # Keypoint order too close to call (side-on): the court end alone decides, with no cue against it.
        side_on = swing(order=0, side=-1, face=0.2, court_end='far', rng=rng)
        self.assertEqual((side_on['facing'], side_on['own_side']), ('toward camera', 'own-right'))

    def test_noise_bound_comes_from_the_track(self):
        rng = np.random.default_rng(2)
        quiet = [person(+1, 160, jitter=0.2, rng=rng) for _ in range(20)]
        noisy = [person(+1, 160, jitter=4.0, rng=rng) for _ in range(20)]
        self.assertLess(stroke_side.noise_sigma(quiet)[0], stroke_side.noise_sigma(noisy)[0])

    def test_unposed_hitter_is_unavailable(self):
        result, pick = stroke_side.analyse([None] * 10, [i / 30 for i in range(10)], 0.2, 30.0)
        self.assertEqual(result['status'], 'unavailable')
        self.assertIsNone(pick)


if __name__ == '__main__':
    unittest.main()
