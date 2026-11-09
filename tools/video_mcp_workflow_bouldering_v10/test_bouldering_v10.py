"""bouldering_v10: geometric contact (a limb on an object whose light it hides), dismissals that must be geometric,
one id per physical object (registrations merged after the follow), and each limb's starting check.

A synthetic clip: a dark wall with two bright objects (H1 low left, H2 low right). The left foot stands on H1 from
the first frame, its shoe hiding the object's light, then leaves; a duplicate registration of H1 (H1b, counted
false) is anchored later at nearly the same point. The pose keypoints are written to the limb-track cache, so
workflow_limb_track runs end to end without the pose model."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
from test_change_events import write_video
from video import VideoInspector
from video_evidence import EvidenceLedger
import holds as H
import limb_track as L
from workflow import Workflow, LIMB_NAMES, LIGHT_WORDS

W, HT, N = 160, 120, 120
H1, H2 = (40, 90), (130, 95)
FOOT_ON = 40          # the left foot stays on H1 for frames 0..FOOT_ON


def foot_xy(k):
    return (40.0, 84.0) if k <= FOOT_ON else (min(100.0, 40.0 + 3.0 * (k - FOOT_ON)), 84.0)


def clip_frames():
    import cv2
    frames = []
    for k in range(N):
        img = np.full((HT, W, 3), 30, np.uint8)
        for x, y in (H1, H2):
            cv2.circle(img, (x, y), 6, (255, 255, 120), -1)          # a lit object (RGB)
        # texture so the frame-to-frame motion is measured as still
        for j in range(0, W, 23):
            cv2.rectangle(img, (j, 5), (j + 4, 9), (90, 60, 60), -1)
        fx, fy = foot_xy(k)
        # the shoe: a dark sole from the ankle down past the toe; on H1 it hides the light except a thin edge
        cv2.rectangle(img, (int(fx) - 8, int(fy) - 2), (int(fx) + 5, int(fy) + 13), (45, 40, 40), -1)
        frames.append(img)
    return frames


def keypoint_rows(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(N):
        kp = np.zeros((17, 2))
        kp[5], kp[6], kp[11], kp[12] = (70, 30), (90, 30), (70, 60), (90, 60)      # torso 30 px
        kp[7], kp[8] = (60, 25), (100, 25)
        kp[9], kp[10] = (20, 15), (150, 15)                                         # hands far from objects
        kp[13], kp[14] = (40, 64), (110, 45)
        kp[15] = foot_xy(k)
        kp[16] = (110, 60)
        kp += rng.normal(0, 0.3, kp.shape)
        rows.append(dict(k=[[round(float(x), 2), round(float(y), 2)] for x, y in kp], s=[0.9] * 17,
                         box=[10.0, 10.0, 150.0, 110.0]))
    return rows


def seg(state, a, b, hold=None, iid='I0', note=''):
    return dict(state=state, start_seconds=a, end_seconds=b, inspection_id=iid, note=note,
                **({'hold_id': hold} if hold else {}))


class GeometricLedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.frames = clip_frames()
        write_video(self.root / 'clip.mp4', self.frames)
        os.environ['VR_LIMB_TRACK_CACHE'] = str(self.root / 'pose_cache')
        self.inspector = VideoInspector(self.root, timeout=60)
        self.evidence = EvidenceLedger(self.inspector)
        self.flow = Workflow(self.root, self.inspector)
        video = self.inspector._load('clip.mp4')
        self.elapsed = video['elapsed']
        cache = L.cache_dir(self.root) / f'{L.cache_key(video)}.json'
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(keypoint_rows()))

    def tearDown(self):
        os.environ.pop('VR_LIMB_TRACK_CACHE', None)
        self.tmp.cleanup()

    def register(self, tool, metadata, jpeg=b'\xff\xd8'):
        return self.evidence.register('clip.mp4', tool, metadata, jpeg)['inspection_id']

    def view_of(self, frames):
        return self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px', frames=frames))

    def tracked(self, duplicate=True):
        self.flow.start('clip.mp4', 'contact_ledger', 'one placement of a hand or foot onto a lit hold')
        base.WorkflowTests.overview(self)
        self.view = self.view_of([dict(frame_index=i, seconds=self.elapsed[i]) for i in range(0, N, 3)])
        holds = [dict(hold_id='H1', appearance='lit hold low on the left',
                      anchors=[dict(seconds=self.elapsed[90], xy=list(H1), inspection_id=self.view)]),
                 dict(hold_id='H2', appearance='lit hold low on the right',
                      anchors=[dict(seconds=self.elapsed[90], xy=list(H2), inspection_id=self.view)])]
        if duplicate:
            holds.append(dict(hold_id='H1b', appearance='hold under the left foot', counted=False,
                              anchors=[dict(seconds=self.elapsed[60], xy=[H1[0] + 1, H1[1] + 1], inspection_id=self.view)]))
        self.flow.set_holds('clip.mp4', holds)
        state = self.flow.load(); state['ledger'].update(follow_pages=1, follow_seen=[0]); self.flow.save(state)
        track = self.flow.limb_track('clip.mp4')
        state = self.flow.load()
        for limb in LIMB_NAMES:
            state['ledger']['limb_track']['sheets_seen'][limb] = [0]
            state['ledger']['limb_track']['pages'][limb] = 1
        self.flow.save(state)
        self.end = track['end_seconds']
        return track

    def foot_candidate(self, track):
        lf = [c for c in track['candidates'] if c['limb'] == 'left foot']
        self.assertEqual(len(lf), 1)
        return lf[0]

    # -- geometric contact with the light hidden ----------------------------------------------------
    def test_a_foot_hiding_the_light_is_a_geometric_contact_and_counts(self):
        track = self.tracked()
        c = self.foot_candidate(track)
        self.assertEqual(c['hold'], 'H1')
        self.assertTrue(c['geometric_contact'])
        self.assertTrue(c['starting_position'])
        # the light is measured as mostly hidden (report only) and the contact stands regardless
        self.assertIsNotNone(c['led_visible_share'])
        self.assertLess(c['led_visible_share'], 0.5)
        v = self.view
        for limb in ('left hand', 'right hand', 'right foot'):
            self.flow.limb_timeline('clip.mp4', limb, [seg('free', 0, self.end, iid=v)])
        leave = round(self.elapsed[FOOT_ON + 2], 3)
        self.flow.limb_timeline('clip.mp4', 'left foot', [seg('on', 0, leave, 'H1', v), seg('free', leave, self.end, iid=v)])
        result = self.flow.answer('clip.mp4', 'touch_count')
        self.assertEqual(result['answer'], '1')
        self.assertTrue(result['breakdown']['touches'][0]['starting_position'])

    # -- dismissals ---------------------------------------------------------------------------------
    def test_light_based_dismissals_of_a_geometric_contact_are_rejected(self):
        track = self.tracked()
        c = self.foot_candidate(track)
        v, end = self.view, self.end
        free = [seg('free', 0, end, iid=v)]
        inside = dict(seconds=self.elapsed[9], xy=[H1[0], H1[1] - 4])
        for reason in ('the toe is on a plain hold with the light a few pixels away, not under the shoe',
                       'the nearby object stays fully visible the whole time',
                       'the shoe does not cover the glowing ring of the hold'):
            with self.assertRaisesRegex(ValueError, 'light'):
                self.flow.limb_timeline('clip.mp4', 'left foot', free,
                                        [dict(candidate=c['candidate'], reason=reason, reason_kind='limb elsewhere',
                                              inspection_id=v, seen=[inside])])
        with self.assertRaisesRegex(ValueError, 'reason_kind'):          # a reason without a geometric kind
            self.flow.limb_timeline('clip.mp4', 'left foot', free,
                                    [dict(candidate=c['candidate'], reason='foot resting beside the object',
                                          inspection_id=v)])
        with self.assertRaisesRegex(ValueError, 'within H1'):            # the seen point is on the object
            self.flow.limb_timeline('clip.mp4', 'left foot', free,
                                    [dict(candidate=c['candidate'], reason='the foot is beside the object, not on it',
                                          reason_kind='limb elsewhere', inspection_id=v, seen=[inside])])
        with self.assertRaisesRegex(ValueError, 'one physical object'):  # the "other" object is H1 itself
            self.flow.limb_timeline('clip.mp4', 'left foot', free,
                                    [dict(candidate=c['candidate'], reason='the foot stands on the hold H1b instead',
                                          reason_kind='on another object', other_hold_id='H1b', inspection_id=v,
                                          seen=[inside])])
        with self.assertRaisesRegex(ValueError, 'no other limb'):         # no label swap is measured
            self.flow.limb_timeline('clip.mp4', 'left foot', free,
                                    [dict(candidate=c['candidate'], reason='the pose model labels the other foot here',
                                          reason_kind='other limb', inspection_id=v)])
        with self.assertRaisesRegex(ValueError, 'within its reach'):      # a still foot is not "in motion"
            self.flow.limb_timeline('clip.mp4', 'left foot', free,
                                    [dict(candidate=c['candidate'], reason='the foot swings past the object',
                                          reason_kind='in motion', inspection_id=v,
                                          seen=[dict(seconds=self.elapsed[3], xy=[40, 84]),
                                                dict(seconds=self.elapsed[30], xy=[41, 84])])])
        # a geometric dismissal with support far from the object is accepted (and the starting check needs one too)
        far = dict(seconds=self.elapsed[9], xy=[120, 30])
        far0 = dict(seconds=self.elapsed[0], xy=[120, 30])
        done = self.flow.limb_timeline('clip.mp4', 'left foot', free, [
            dict(candidate=c['candidate'], reason='the foot end is up beside the right hand, far from the circle',
                 reason_kind='limb elsewhere', inspection_id=v, seen=[far]),
            dict(candidate='LF00', reason='the foot end is up beside the right hand, far from the circle',
                 reason_kind='limb elsewhere', inspection_id=v, seen=[far0])])
        self.assertEqual(done['placements'], [])

    def test_light_words(self):
        for text in ('not on the lit hold', 'the LED is uncovered', 'its glow stays visible', 'the hold remains visible',
                     "the shoe doesn't cover it", 'without covering the object'):
            self.assertTrue(LIGHT_WORDS.search(text), text)
        for text in ('the foot swings past toward the next hold', 'the wrist marker is on the torso',
                     'the foot is not visible behind the knee', 'split second reach'):
            self.assertFalse(LIGHT_WORDS.search(text), text)

    # -- one id per physical object ------------------------------------------------------------------
    def test_a_duplicate_registration_is_merged_and_its_id_counts_as_the_kept_one(self):
        track = self.tracked()
        self.assertEqual(track['merged'], {'H1b': 'H1'})
        self.assertEqual(track['counted'], ['H1', 'H2'])
        c = self.foot_candidate(track)
        self.assertNotIn('H1b', c['near_holds'])
        self.assertNotIn('H1b', c['hold_distances_torso'])
        self.assertEqual(sorted(self.flow.hold_positions('clip.mp4')), ['H1', 'H2'])
        v = self.view
        for limb in ('left hand', 'right hand', 'right foot'):
            self.flow.limb_timeline('clip.mp4', limb, [seg('free', 0, self.end, iid=v)])
        leave = round(self.elapsed[FOOT_ON + 2], 3)
        # the agent names the duplicate: it is the counted object H1
        self.flow.limb_timeline('clip.mp4', 'left foot', [seg('on', 0, leave, 'H1b', v), seg('free', leave, self.end, iid=v)])
        result = self.flow.answer('clip.mp4', 'max_on_one')
        self.assertEqual(result['answer'], '1')
        self.assertEqual(result['breakdown']['per_hold'], {'H1': 1, 'H2': 0})

    def test_same_objects_from_positions_and_from_blobs(self):
        torso = np.full(10, 30.0)
        frame = np.full((HT, W, 3), 30, np.uint8)
        import cv2
        cv2.circle(frame, (40, 60), 9, (255, 255, 255), -1)
        cv2.circle(frame, (100, 60), 9, (255, 255, 255), -1)
        frames = [frame] * 10
        # B is anchored at the edge of A's blob and its follow drifts away later (median distance large)
        positions = {'A': [[40.0, 60.0]] * 10,
                     'B': [[47.0, 60.0 + 6.0 * k] for k in range(10)],
                     'C': [[100.0, 60.0]] * 10,
                     'D': [[40.5, 60.5]] * 10}
        anchors = {'A': [dict(frame=0, xy=[40, 60])], 'B': [dict(frame=0, xy=[47, 60])],
                   'C': [dict(frame=0, xy=[100, 60])], 'D': [dict(frame=5, xy=[40.5, 60.5])]}
        radius = {h: 9 / 30 for h in anchors}
        merged, evidence = L.same_objects(frames, anchors, positions, radius, torso, order=['A', 'B', 'C', 'D'],
                                          counted=['A', 'C'])
        self.assertEqual(merged, {'B': 'A', 'D': 'A'})                 # C, two radii from A, stays separate
        tests = {tuple(e['holds']): e['test'] for e in evidence}
        self.assertEqual(tests[('A', 'B')], 'one lies inside the other\'s blob')
        self.assertEqual(tests[('A', 'D')], 'followed positions coincide')
        # the kept id is a counted one, whatever the order
        merged, _ = L.same_objects(frames, anchors, positions, radius, torso, order=['D', 'A', 'B', 'C'], counted=['A'])
        self.assertEqual(merged, {'D': 'A', 'B': 'A'})

    # -- starting positions ----------------------------------------------------------------------------
    def test_the_starting_check_must_be_accounted_for(self):
        track = self.tracked(duplicate=False)
        starts = track['start_checks']
        self.assertEqual((starts['left foot']['check'], starts['left foot']['hold'], starts['left foot']['verdict']),
                         ('LF00', 'H1', 'on'))
        self.assertEqual(starts['left hand']['verdict'], 'off')
        self.assertEqual(starts['right foot']['verdict'], 'off')
        v = self.view
        c = self.foot_candidate(track)
        # covering the candidate later but starting "free" leaves the starting check unaccounted for
        with self.assertRaisesRegex(ValueError, 'LF00'):
            self.flow.limb_timeline('clip.mp4', 'left foot', [seg('free', 0, 0.2, iid=v), seg('on', 0.2, 1.3, 'H1', v),
                                                              seg('free', 1.3, self.end, iid=v)])
        # the starting check can be viewed like a candidate
        row, indices = self.flow.touch_window('clip.mp4', 'LF00')
        self.assertEqual((row['hold'], row['start_seconds']), ('H1', starts['left foot']['seconds']))
        self.assertIn(0, indices)
        ok = self.flow.limb_timeline('clip.mp4', 'left foot', [seg('on', 0, 1.3, 'H1', v), seg('free', 1.3, self.end, iid=v)])
        self.assertEqual([(p['hold'], p['starting_position']) for p in ok['placements']], [('H1', True)])
        self.assertTrue(c['starting_position'])

    def test_start_checks_unit(self):
        elapsed = [k / 30 for k in range(5)]
        rows = keypoint_rows()[:5]
        rows[0]['s'][16] = 0.1                    # right foot unmeasured in the first frame, measured in the next
        holds_xy = {'H1': [list(H1)] * 5, 'H2': [list(H2)] * 5, 'U': [[110.0, 62.0]] * 5}
        bounds = {l: dict(reach_torso=0.6) for l in LIMB_NAMES}
        out = L.start_checks(elapsed, rows, holds_xy, ['H1', 'H2'], {'H1': 0.2, 'H2': 0.2, 'U': 0.1}, bounds,
                             np.full(5, 30.0), window=0.5)
        self.assertEqual((out['left foot']['hold'], out['left foot']['verdict']), ('H1', 'on'))
        self.assertEqual(out['right foot']['frame_index'], 1)
        self.assertEqual(out['right foot']['nearest_registered']['hold'], 'U')   # on an uncounted object
        self.assertEqual(out['right foot']['verdict'], 'off')


if __name__ == '__main__':
    unittest.main()
