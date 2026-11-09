"""bouldering_v9: limb timelines (tiling, placements, candidate coverage, answers) and pose placement candidates.

Adapted in bouldering_v10: the recorded track's bounds carry reach_torso and torso_px_median, and dismissals give a
geometric reason_kind (here "limb elsewhere" with the point where the limb is seen)."""
import json
import unittest

import numpy as np

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import evidence_repair
import limb_track as L
from test_bouldering_v1 import LedgerTests
from workflow import LIMB_NAMES, OTHER_SURFACE, timeline_touches


def seg(state, a, b, hold=None, iid='I0', note=''):
    return dict(state=state, start_seconds=a, end_seconds=b, inspection_id=iid, note=note,
                **({'hold_id': hold} if hold else {}))


class TouchCountTests(unittest.TestCase):
    def count(self, segments, min_stay=0.0, counted=('H1', 'H2')):
        return timeline_touches({'left foot': dict(segments=segments)}, set(counted), {'left foot': min_stay})

    def test_starting_position_counts(self):
        touches, short, _ = self.count([seg('on', 0, 2, 'H1'), seg('free', 2, 5)])
        self.assertEqual([(t['hold'], t['starting_position']) for t in touches], [('H1', True)])
        self.assertEqual(short, [])

    def test_a_continuing_stay_counts_once(self):
        touches, _, _ = self.count([seg('on', 0, 1, 'H1'), seg('on', 1, 3, 'H1'), seg('free', 3, 5)])
        self.assertEqual(len(touches), 1)
        self.assertEqual((touches[0]['start_seconds'], touches[0]['end_seconds']), (0, 3))

    def test_a_replacement_after_free_counts_again(self):
        touches, _, _ = self.count([seg('free', 0, 1), seg('on', 1, 2, 'H1'), seg('free', 2, 3), seg('on', 3, 5, 'H1')])
        self.assertEqual([t['start_seconds'] for t in touches], [1, 3])
        self.assertFalse(touches[0]['starting_position'])

    def test_moving_to_another_object_and_back_counts_again(self):
        touches, _, _ = self.count([seg('on', 0, 1, 'H1'), seg('on', 1, 2, 'H2'), seg('on', 2, 5, 'H1')])
        self.assertEqual([t['hold'] for t in touches], ['H1', 'H2', 'H1'])

    def test_a_short_stay_is_not_a_placement(self):
        touches, short, _ = self.count([seg('free', 0, 1), seg('on', 1, 1.1, 'H1'), seg('free', 1.1, 5)], min_stay=0.3)
        self.assertEqual(touches, [])
        self.assertEqual([(s['hold'], s['min_stay_seconds']) for s in short], [('H1', 0.3)])

    def test_uncounted_objects_and_other_surfaces_are_not_touches(self):
        touches, _, _ = self.count([seg('on', 0, 2, 'H3'), seg('on', 2, 4, OTHER_SURFACE), seg('free', 4, 5)])
        self.assertEqual(touches, [])

    def test_hidden_between_two_stays_counts_two_and_warns(self):
        touches, _, warnings = self.count([seg('on', 0, 1, 'H1'), seg('not visible', 1, 2), seg('on', 2, 5, 'H1')])
        self.assertEqual(len(touches), 2)
        self.assertEqual(len(warnings), 1)


class TimelineTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview
    prepared = LedgerTests.prepared

    def tracked(self, candidates=()):
        """LedgerTests' objects (H1, H2 counted) plus a recorded limb track (no pose run) and a view every 0.1 s."""
        self.views = self.prepared()
        video = self.inspector._load('clip.mp4')
        self.elapsed = video['elapsed']
        state = self.flow.load()
        ledger = state['ledger']
        ledger['limb_track'] = dict(
            holds_signature=self.flow._holds_signature(ledger), candidates=list(candidates),
            bounds={l: dict(min_stay_seconds=0.2, reach_torso=0.5, torso_px_median=20.0) for l in LIMB_NAMES}, not_measured={l: [] for l in LIMB_NAMES},
            hold_radius_torso={}, frame_seconds=1 / 30, end_seconds=state['duration'],
            last_frame_seconds=self.elapsed[-1], sheets_seen={l: [0] for l in LIMB_NAMES}, pages={l: 1 for l in LIMB_NAMES})
        self.flow.save(state)
        self.flow._series_path().write_text(json.dumps(dict(series={})))
        frames = [dict(frame_index=i, seconds=self.elapsed[i]) for i in range(0, len(self.elapsed), 3)]
        self.view = self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px', frames=frames), b'\xff\xd8')
        self.end = self.flow.load()['ledger']['limb_track']['end_seconds']

    def free_all(self, limb):
        return self.flow.limb_timeline('clip.mp4', limb, [seg('free', 0, self.end, iid=self.view)])

    def test_segments_must_tile_the_video(self):
        self.tracked()
        v, end = self.view, self.end
        with self.assertRaisesRegex(ValueError, 'Gap'):
            self.flow.limb_timeline('clip.mp4', 'left hand', [seg('free', 0, 1, iid=v), seg('on', 1.5, end, 'H1', v)])
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            self.flow.limb_timeline('clip.mp4', 'left hand', [seg('free', 0, 2, iid=v), seg('on', 1.5, end, 'H1', v)])
        with self.assertRaisesRegex(ValueError, 'start at 0'):
            self.flow.limb_timeline('clip.mp4', 'left hand', [seg('on', 0.5, end, 'H1', v)])
        with self.assertRaisesRegex(ValueError, 'end of the video'):
            self.flow.limb_timeline('clip.mp4', 'left hand', [seg('on', 0, end - 1, 'H1', v)])
        with self.assertRaisesRegex(ValueError, 'hold_id'):
            self.flow.limb_timeline('clip.mp4', 'left hand', [seg('on', 0, end, 'H9', v)])
        with self.assertRaisesRegex(ValueError, 'what hides the limb'):
            self.flow.limb_timeline('clip.mp4', 'left hand', [seg('not visible', 0, end, iid=v)])
        # a one-frame slip between segments is within tolerance
        result = self.flow.limb_timeline('clip.mp4', 'left hand', [seg('on', 0, 1.0, 'H1', v), seg('free', 1.02, end, iid=v)])
        self.assertEqual([(p['hold'], p['starting_position']) for p in result['placements']], [('H1', True)])

    def test_every_candidate_is_covered_or_dismissed(self):
        candidate = dict(candidate='LF01', limb='left foot', hold='H1', near_holds=['H1'], start_seconds=1.0,
                         end_seconds=2.0, closest_seconds=1.5, distance_torso=0.3, starting_position=False)
        self.tracked([candidate])
        v, end = self.view, self.end
        with self.assertRaisesRegex(ValueError, 'LF01'):
            self.free_all('left foot')
        with self.assertRaisesRegex(ValueError, 'not visible'):
            self.flow.limb_timeline('clip.mp4', 'left foot', [seg('free', 0, 0.8, iid=v),
                                                              seg('not visible', 0.8, 2.5, iid=v, note='behind the other leg'),
                                                              seg('free', 2.5, end, iid=v)])
        with self.assertRaisesRegex(ValueError, 'LF01'):  # on another object does not cover it
            self.flow.limb_timeline('clip.mp4', 'left foot', [seg('free', 0, 1.0, iid=v), seg('on', 1.0, 2.0, 'H2', v),
                                                              seg('free', 2.0, end, iid=v)])
        covered = self.flow.limb_timeline('clip.mp4', 'left foot', [seg('free', 0, 1.1, iid=v), seg('on', 1.1, 2.5, 'H1', v),
                                                                    seg('free', 2.5, end, iid=v)])
        self.assertEqual(len(covered['placements']), 1)
        sheet = self.register('workflow_limb_track', dict(video_path='clip.mp4', coordinate_system='px',
                                                          frames=[dict(frame_index=45, seconds=self.elapsed[45])]), b'\xff\xd8')
        with self.assertRaisesRegex(ValueError, 'not the limb-track sheet'):
            self.flow.limb_timeline('clip.mp4', 'left foot', [seg('free', 0, end, iid=v)],
                                    [dict(candidate='LF01', reason='the shoe hovers above the hold', inspection_id=sheet,
                                          reason_kind='limb elsewhere')])
        dismissed = self.flow.limb_timeline('clip.mp4', 'left foot', [seg('free', 0, end, iid=v)],
                                            [dict(candidate='LF01', reason='the shoe hovers above the hold, never on it',
                                                  inspection_id=v, reason_kind='limb elsewhere',
                                                  seen=[dict(seconds=self.elapsed[30], xy=[100, 50])])])
        self.assertEqual(dismissed['placements'], [])

    def test_answers_from_timelines(self):
        self.tracked()
        v, end = self.view, self.end
        with self.assertRaisesRegex(ValueError, 'limb_track'):  # nothing before the track for these objects
            state = self.flow.load(); state['ledger']['limb_track']['holds_signature'] = 'stale'; self.flow.save(state)
            self.free_all('left hand')
        self.tracked()
        self.flow.limb_timeline('clip.mp4', 'left hand', [seg('on', 0, 1, 'H1', v), seg('free', 1, 2, iid=v),
                                                          seg('on', 2, end, 'H1', v)])
        self.flow.limb_timeline('clip.mp4', 'right hand', [seg('free', 0, 3, iid=v), seg('on', 3, end, 'H2', v)])
        self.flow.limb_timeline('clip.mp4', 'left foot', [seg('on', 0, 2, OTHER_SURFACE, v), seg('on', 2, 2.1, 'H1', v),
                                                          seg('free', 2.1, end, iid=v)])
        self.assertIsNone(self.flow.answer('clip.mp4', 'touch_count')['answer'])   # right foot missing
        self.flow.limb_timeline('clip.mp4', 'right foot', [seg('on', 0, 1, 'H1', v), seg('on', 1, end, 'H1', v)])
        result = self.flow.answer('clip.mp4', 'touch_count')
        self.assertEqual(result['answer'], '4')                       # LH 2 on H1, RH 1 on H2, RF 1 on H1; LF too short
        self.assertEqual(result['breakdown']['per_hold'], {'H1': 3, 'H2': 1})
        self.assertEqual(result['breakdown']['per_limb'], {'left hand': 2, 'right hand': 1, 'left foot': 0, 'right foot': 1})
        self.assertEqual(len(result['breakdown']['short_stays_not_counted']), 1)
        self.assertEqual(self.flow.answer('clip.mp4', 'max_on_one')['answer'], '3')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: 3')['status'], 'accepted')

    def test_review_touches_must_appear_in_a_timeline(self):
        self.tracked()
        v, end = self.view, self.end
        t1, f1 = self.views['T01']
        self.flow.touch_review('clip.mp4', [dict(event='T01', inspection_id=t1, decision='new touch', limb_seen='right hand',
                                                 touch_seconds=f1[3]['seconds'], note='hand placed on the hold')])
        for limb in LIMB_NAMES:
            self.free_all(limb)
        steps = {s['step']: s for s in self.flow.steps(self.flow.load())}
        self.assertFalse(steps['consistency']['done'])
        self.assertIsNone(self.flow.answer('clip.mp4', 'touch_count')['answer'])
        self.flow.limb_timeline('clip.mp4', 'right hand', [seg('free', 0, 0.5, iid=v), seg('on', 0.5, 1.5, 'H1', v),
                                                           seg('free', 1.5, end, iid=v)])
        self.assertNotIn('consistency', {s['step'] for s in self.flow.steps(self.flow.load())})
        self.assertEqual(self.flow.answer('clip.mp4', 'touch_count')['answer'], '1')

    def test_changing_objects_keeps_timelines_and_needs_a_new_track(self):
        self.tracked()
        for limb in LIMB_NAMES:
            self.free_all(limb)
        state = self.flow.load()
        holds = [dict(hold_id=k, appearance=v['appearance'], counted=v['counted'],
                      anchors=[dict(seconds=self.elapsed[a['frame']], xy=a['xy'], inspection_id=a['inspection_id'])
                               for a in v['anchors']]) for k, v in state['ledger']['holds'].items()]
        holds.append(dict(hold_id='H3', appearance='unlit hold below', counted=False,
                          anchors=[dict(seconds=1.0, xy=[60, 50], inspection_id=holds[0]['anchors'][0]['inspection_id'])]))
        self.flow.set_holds('clip.mp4', holds)
        state = self.flow.load()
        self.assertEqual(sorted(state['ledger']['timelines']), sorted(LIMB_NAMES))
        missing = [s['step'] for s in self.flow.steps(state) if not s['done']]
        self.assertIn('limb_track', missing)
        self.assertIn('timelines', missing)


def synthetic(n=90, noise=1.0, seed=0, camera_shift=0.0):
    """Keypoint rows for a climber with a 60 px torso. left foot: still beside H1 from the first frame to frame 40,
    then moving away; right foot: moving, then still beside H2 from frame 50; left hand: still, far from any object;
    right hand: sweeping past H2 with a two-frame pause at it (a reach that touches and leaves). camera_shift: the
    camera moves so everything slides down by this many px per frame."""
    rng = np.random.default_rng(seed)
    rows, holds = [], {'H1': [], 'H2': [], 'H9': []}
    for k in range(n):
        dy = camera_shift * k
        kp = np.zeros((17, 2))
        kp[5], kp[6], kp[11], kp[12] = (100, 100), (120, 100), (100, 160), (120, 160)
        kp[9] = (300, 50)                                                     # left hand, alone
        kp[15] = (50, 300) if k <= 40 else (50 + 6 * (k - 40), 300)           # left foot
        kp[16] = (150 - 6 * (50 - k), 260) if k < 50 else (150, 260)          # right foot arrives at frame 50
        rh = 180 - 8 * (30 - k) if k < 30 else (180 if k < 32 else 180 + 8 * (k - 31))  # right hand passes, pauses 2 frames
        kp[10] = (rh, 30)
        kp[:, 1] += dy
        kp += rng.normal(0, noise, kp.shape)
        rows.append(dict(k=kp.tolist(), s=[0.9] * 17))
        holds['H1'].append([50.0, 310.0 + dy])
        holds['H2'].append([150.0, 270.0 + dy])
        holds['H9'].append([180.0, 30.0 + dy])     # where the right hand pauses, but not counted
    hs = [np.array([[1, 0, 0], [0, 1, camera_shift], [0, 0, 1]], float) for _ in range(n - 1)]
    return [k / 30 for k in range(n)], rows, holds, hs


class PlacementTests(unittest.TestCase):
    def found(self, **kw):
        elapsed, rows, holds, hs = synthetic(**kw)
        return L.placements(elapsed, rows, holds, ['H1', 'H2'], hs)

    def check(self, result):
        by = {(c['limb'], c['hold']): c for c in result['candidates']}
        self.assertEqual(sorted(by), [('left foot', 'H1'), ('right foot', 'H2')])
        lf, rf = by[('left foot', 'H1')], by[('right foot', 'H2')]
        self.assertTrue(lf['starting_position'])
        self.assertEqual(lf['start_seconds'], 0.0)
        self.assertAlmostEqual(lf['end_seconds'], 40 / 30, delta=2 / 30)
        self.assertFalse(rf['starting_position'])
        self.assertAlmostEqual(rf['start_seconds'], 50 / 30, delta=2 / 30)
        self.assertEqual(lf['candidate'], 'LF01')

    def test_still_near_an_object_is_a_candidate_moving_or_far_is_not(self):
        result = self.found()
        self.check(result)
        sigma = result['bounds']['left foot']['noise_sigma_torso']
        self.assertAlmostEqual(sigma, 1.0 / 60, delta=0.3 / 60)       # measured jitter, not assumed
        self.assertGreater(result['bounds']['right hand']['min_stay_seconds'], 1 / 30)

    def test_the_camera_motion_is_removed(self):
        self.check(self.found(camera_shift=2.0))

    def test_a_brief_pause_at_an_uncounted_object_or_a_reach_that_leaves_is_not(self):
        elapsed, rows, holds, hs = synthetic()
        result = L.placements(elapsed, rows, holds, ['H1', 'H2', 'H9'], hs)
        self.assertNotIn('right hand', {c['limb'] for c in result['candidates']})

    def test_unmeasured_limb_ends_make_no_candidates_and_are_reported(self):
        elapsed, rows, holds, hs = synthetic()
        for k in range(0, 30):
            rows[k]['s'][15] = 0.1
        result = L.placements(elapsed, rows, holds, ['H1', 'H2'], hs)
        lf = [c for c in result['candidates'] if c['limb'] == 'left foot']
        self.assertTrue(all(c['start_seconds'] >= 29 / 30 for c in lf))
        self.assertEqual(result['not_measured']['left foot'], [[0.0, round(29 / 30, 3)]])


if __name__ == '__main__':
    unittest.main()
