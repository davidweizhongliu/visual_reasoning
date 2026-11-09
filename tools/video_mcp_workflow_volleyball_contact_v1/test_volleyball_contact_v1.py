"""volleyball_contact_v1: contact candidates from synthetic ball tracks, and the contact ledger's checks."""
import hashlib
import json
import os
from pathlib import Path
import unittest

import numpy as np

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import contacts
import evidence_repair  # noqa: E402

FPS = 25.0


def synthetic(n=100, contact=50, noise=0.5, seed=0, missing=(), pan=None, compensate=True, turn=1.0):
    """A ball in free flight (parabola in image y) whose velocity is reflected at frame `contact` (turn scales the
    change: 1 = full reflection of the horizontal velocity and a new upward kick). pan: {frame: (dx, dy)} camera
    shift taking frame k-1 content to frame k; compensate=False hides it from the track (no motion fit)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FPS
    q = np.zeros((n, 2))
    pos, vel = np.array([100.0, 200.0]), np.array([150.0, -200.0])
    g = np.array([0.0, 400.0])
    for k in range(n):
        q[k] = pos
        if contact is not None and k == contact:
            vel = np.array([vel[0] * (1 - 2 * turn), vel[1] - turn * (vel[1] + 250.0)])
        pos = pos + vel / FPS + 0.5 * g / FPS ** 2
        vel = vel + g / FPS
    shift = np.zeros(2)
    motion = [None]
    p = np.zeros_like(q)
    for k in range(n):
        if k:
            d = np.array((pan or {}).get(k, (0.0, 0.0)))
            shift = shift + d
            motion.append([1.0, 0.0, float(d[0]), float(d[1])] if compensate else [1.0, 0.0, 0.0, 0.0])
        p[k] = q[k] + shift + rng.normal(0, noise, 2)
    ball = {str(k): [float(p[k, 0]), float(p[k, 1]), 5.0] for k in range(n) if k not in set(missing)}
    return dict(frames=n, seconds=list(t), width=640, height=360, heatmap_px=1.25, ball=ball, motion=motion,
                inliers=[0] + [400] * (n - 1), breaks=[], models={})


def direction_candidates(result, over=0.0):
    return [c for c in result['candidates'] if 'direction' in c['kinds'] and c['over_bound'] > over]


def gap_candidates(result):
    return [c for c in result['candidates'] if 'gap' in c['kinds']]


class CandidateTests(unittest.TestCase):
    def test_a_direction_change_is_a_candidate(self):
        result = contacts.analyse(synthetic())
        at = [c for c in direction_candidates(result) if c['start_frame'] <= 50 <= c['end_frame']]
        self.assertEqual(len(at), 1, result['candidates'])
        self.assertGreater(at[0]['over_bound'], 5)
        self.assertEqual(gap_candidates(result), [])

    def test_free_flight_exceeds_the_bound_only_at_its_nominal_rate(self):
        tested = over = 0
        for seed in range(20):
            result = contacts.analyse(synthetic(contact=None, noise=1.0, seed=seed))
            stats = [j['statistic'] for j in result['junctions'] if j['statistic'] is not None]
            tested, over = tested + len(stats), over + sum(s > contacts.BOUND for s in stats)
            self.assertEqual(gap_candidates(result), [])
        self.assertGreater(tested, 1000)
        self.assertLess(over / tested, 3 * contacts.P_TAIL)   # nominal 0.27% per junction

    def test_an_undetected_stretch_is_a_gap_candidate(self):
        result = contacts.analyse(synthetic(contact=None, missing=range(70, 80)))
        self.assertEqual([(c['start_frame'], c['end_frame']) for c in gap_candidates(result)], [(69, 80)])
        head = contacts.analyse(synthetic(contact=None, missing=range(0, 6)))
        self.assertEqual([(c['start_frame'], c['end_frame']) for c in gap_candidates(head)], [(0, 6)])

    def test_a_contact_inside_a_gap_is_still_listed(self):
        result = contacts.analyse(synthetic(missing=range(47, 54)))
        self.assertTrue(any(c['start_frame'] <= 50 <= c['end_frame'] for c in result['candidates']), result['candidates'])

    def test_the_bound_comes_from_the_measured_scatter(self):
        low = contacts.analyse(synthetic(contact=None, noise=1.0, seed=3))
        self.assertAlmostEqual(low['noise']['sigma_px'], 1.0, delta=0.35)
        quiet = contacts.analyse(synthetic(contact=None, noise=0.0))
        self.assertAlmostEqual(quiet['noise']['sigma_px'], 1.25 / 12 ** 0.5, places=3)   # quantisation floor
        # A small turn stands out against little scatter but not against a lot of it.
        small = dict(turn=0.15)
        self.assertTrue(direction_candidates(contacts.analyse(synthetic(noise=0.3, seed=1, **small))))
        self.assertFalse(direction_candidates(contacts.analyse(synthetic(noise=8.0, seed=1, **small))))

    def test_camera_pan_is_compensated(self):
        pan = {k: (6.0, -2.0) for k in range(30, 60)}
        self.assertEqual(direction_candidates(contacts.analyse(synthetic(contact=None, pan=pan)), over=2), [])
        raw = contacts.analyse(synthetic(contact=None, pan=pan, compensate=False))
        turns = direction_candidates(raw, over=1)   # uncompensated, the pan's start and end look like turns
        for f in (30, 60):
            self.assertTrue(any(c['start_frame'] - 2 <= f <= c['end_frame'] + 2 for c in turns), raw['candidates'])

    def test_a_failed_pan_fit_breaks_the_track(self):
        track = synthetic(contact=None)
        track['motion'][40] = None
        records = [dict(frame_index=k, ball=None) for k in range(100)]
        self.assertEqual(contacts.build_track(dict(records=records, width=640, height=360, heatmap_px=1.25),
                                              track['motion'], track['inliers'], [0.0] * 100, track['seconds'])['breaks'], [40])
        track['breaks'] = [40]
        self.assertEqual(contacts.shots(track), [(0, 39), (40, 99)])
        self.assertEqual(gap_candidates(contacts.analyse(track)), [])
        self.assertEqual(direction_candidates(contacts.analyse(track), over=2), [])

    def test_ball_path_interpolates_in_compensated_coordinates(self):
        track = synthetic(contact=None, noise=0.0, missing=range(20, 30), pan={k: (4.0, 0.0) for k in range(1, 100)})
        path = contacts.ball_path(track, [19, 25, 30])
        self.assertEqual([path[f][2] for f in (19, 25, 30)], ['detected', 'interpolated', 'detected'])
        truth = synthetic(contact=None, noise=0.0, pan={k: (4.0, 0.0) for k in range(1, 100)})['ball']['25']
        self.assertLess(abs(path[25][0] - truth[0]), 5.0)   # linear in reference coordinates, pan restored
        self.assertLess(abs(path[25][1] - truth[1]), 10.0)

    def test_plot_draws(self):
        track = synthetic(missing=range(70, 75))
        img = contacts.plot(track, contacts.analyse(track))
        self.assertEqual(img.shape[2], 3)


class LedgerTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview

    def view(self, frames, tool='workflow_contact_frames', roi=(0, 0, 60, 30)):
        elapsed = self.inspector._load('clip.mp4')['elapsed']
        return self.register(tool, dict(video_path='clip.mp4', coordinate_system='px', frames=[
            dict(frame_index=i, seconds=elapsed[i], roi=list(roi)) for i in frames]), b'\xff\xd8')

    def contact_view(self, a, b):
        elapsed = self.inspector._load('clip.mp4')['elapsed']
        iid = self.view(range(a, b + 1))
        self.flow.record_contact_view(iid, [elapsed[a], elapsed[b]])
        return iid

    def prepared(self):
        self.flow.start('clip.mp4', 'contact_ledger', 'one hit = a player touching the ball; floor, net, toss excluded')
        self.overview()
        e = self.inspector._load('clip.mp4')['elapsed']
        self.e = e
        with self.assertRaises(ValueError):        # a full-frame view is not magnified
            self.flow.set_players('clip.mp4', [dict(id='A1', team='A', description='number 1, front left',
                                                    inspection_id=self.view([5], 'video_frames', (0, 0, 120, 60)))])
        roster = self.view([5])
        with self.assertRaises(ValueError):        # both teams must be registered
            self.flow.set_players('clip.mp4', [dict(id='A1', team='A', description='number 1, front left',
                                                    inspection_id=roster)])
        players = [dict(id=f'{t}{n}', team=t, description=f'team {t} shirt number {n}', inspection_id=roster)
                   for t in 'AB' for n in (1, 2, 3)]
        out = self.flow.set_players('clip.mp4', players)
        self.assertEqual(out['on_court'], {'A': 3, 'B': 3})
        cands = [dict(candidate='C1', start_frame=10, end_frame=14, start_seconds=e[10], end_seconds=e[14], kinds=['direction']),
                 dict(candidate='C2', start_frame=40, end_frame=60, start_seconds=e[40], end_seconds=e[60], kinds=['gap']),
                 dict(candidate='C3', start_frame=90, end_frame=95, start_seconds=e[90], end_seconds=e[95], kinds=['gap'])]
        self.flow.set_ball_track(dict(candidates=cands))
        return e

    def hit(self, frame, player, view, **kw):
        return dict(dict(seconds=self.e[frame], kind='hit', player_id=player, inspection_id=view,
                         seen='forearms meet the ball, it rises back the way it came', direction_changed=True,
                         identity_check='shirt number and team colour as registered'), **kw)

    def test_ledger_end_to_end(self):
        e = self.prepared()
        self.assertTrue(any(m.startswith('contact_frames') for m in self.flow.missing()))
        v1 = self.contact_view(7, 17)
        v2a, v2b = self.contact_view(37, 50), self.contact_view(51, 63)   # two pages, one frame apart
        self.assertEqual(self.flow.uncovered_candidates(self.flow.load()), ['C3'])
        v3 = self.contact_view(87, 98)
        self.assertFalse(any(m.startswith('contact_frames') for m in self.flow.missing()))
        with self.assertRaises(ValueError):        # unregistered player
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A9', v1)])
        with self.assertRaises(ValueError):        # a swing without the ball changing direction is not a hit
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', v1, direction_changed=False)])
        with self.assertRaises(ValueError):        # the view must cover the contact
            self.flow.set_contacts('clip.mp4', [self.hit(30, 'A1', v1)])
        with self.assertRaises(ValueError):        # team must match the registry
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', v1, team='B')])
        toss = dict(seconds=e[9], kind='toss', player_id='A1', inspection_id=v1,
                    seen='the ball leaves A1\'s hand going straight up before the serve')
        contacts_ = [toss, self.hit(12, 'A1', v1), self.hit(45, 'B2', v2a),
                     dict(seconds=e[52], kind='fake', player_id='B3', inspection_id=v2b,
                          seen='B3 jumps and swings but the ball passes above the hand unchanged'),
                     self.hit(58, 'B2', v2b), self.hit(62, 'A3', v2b)]
        out = self.flow.set_contacts('clip.mp4', contacts_)
        self.assertEqual(out['unsettled_candidates'], ['C3'])
        self.assertIsNone(self.flow.answer('clip.mp4', 'hits')['answer'])
        with self.assertRaises(ValueError):        # a candidate holding a contact cannot be dismissed
            self.flow.set_contacts('clip.mp4', contacts_, revision_reason='dismissing C1 for the test',
                                   dismissed=[dict(candidate='C1', inspection_id=v1, reason='the ball flies on, no touch')])
        self.flow.set_contacts('clip.mp4', contacts_ + [dict(seconds=e[93], kind='floor', inspection_id=v3,
                                                             seen='the ball lands on the floor and bounces up')],
                               revision_reason='C3 checked: the ball lands')
        self.assertEqual(self.flow.answer('clip.mp4', 'hits')['answer'], '4')            # toss and fake not counted
        self.assertEqual(self.flow.answer('clip.mp4', 'team_touchers', ['B'])['answer'], '1')
        self.assertEqual(self.flow.answer('clip.mp4', 'team_touchers', ['A'])['answer'], '2')
        self.assertEqual(self.flow.answer('clip.mp4', 'team_non_touchers', ['A'])['answer'], '1')
        self.assertEqual(self.flow.answer('clip.mp4', 'contact_sequence')['answer'], 'A, B, B, A')
        with self.assertRaises(ValueError):
            self.flow.answer('clip.mp4', 'team_touchers', ['C'])
        with self.assertRaises(ValueError):        # the letter must be tied to the computed value
            self.flow.answer('clip.mp4', 'option', ['team_non_touchers', 'B'], value='C', derivation='three of them')
        result = self.flow.answer('clip.mp4', 'option', ['team_non_touchers', 'B'], value='C',
                                  derivation='team B has 3 registered players and 1 toucher, so 2 did not touch: C')
        self.assertEqual(result['answer'], 'C')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: C')['status'], 'accepted')

    def test_dismissed_candidates_settle_and_players_can_be_revised(self):
        e = self.prepared()
        views = [self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)]
        dismissed = [dict(candidate=c, inspection_id=v, reason='the ball flies on in a smooth arc, nobody near it')
                     for c, v in zip(('C2', 'C3'), views[1:])]
        self.flow.set_contacts('clip.mp4', [self.hit(12, 'A2', views[0])], dismissed=dismissed)
        self.assertEqual(self.flow.answer('clip.mp4', 'hits')['answer'], '1')
        with self.assertRaises(ValueError):        # registering again needs a reason
            self.flow.set_players('clip.mp4', [])
        roster = self.view([5])
        out = self.flow.set_players('clip.mp4', [dict(id=i, team=i[0], description=f'shirt number {i[1]}',
                                                      inspection_id=roster) for i in ('A1', 'B1')],
                                    revision_reason='re-read the shirt numbers')
        self.assertTrue(out['contacts_cleared'])  # A2 is gone, so the contacts must be recorded again
        self.assertIsNone(self.flow.answer('clip.mp4', 'hits')['answer'])


class ServerTests(unittest.TestCase):
    """workflow_ball_track and workflow_contact_frames on a cached synthetic track (no model run)."""
    W = base.WorkflowTests
    setUp, tearDown = W.setUp, W.tearDown

    def test_tools_on_a_cached_track(self):
        try:
            import server
        except ImportError as error:  # pragma: no cover - the MCP package is part of the harness venv
            self.skipTest(f'server imports unavailable: {error}')
        video = self.inspector._load('clip.mp4')
        source = Path(video.get('decode_path') or video['path'])
        cache = self.root / 'vcache'
        cache.mkdir()
        n = len(video['elapsed'])
        track = synthetic(n=n, contact=n // 2, missing=range(20, 26))
        track.update(seconds=video['elapsed'], width=video['width'], height=video['height'],
                     ball={k: [v[0] * video['width'] / 640, v[1] * video['height'] / 360, v[2]]
                           for k, v in track['ball'].items()})
        (cache / (hashlib.sha256(source.read_bytes()).hexdigest() + '.json')).write_text(json.dumps(track))
        os.environ['VR_VBALL_SHARED_CACHE'] = str(cache)
        try:
            app = server.create_server(self.root)
            tool = lambda name: app._tool_manager.get_tool(name).fn
            tool('workflow_start')('clip.mp4', 'contact_ledger', 'one hit = a player touching the ball')
            out = tool('workflow_ball_track')('clip.mp4')
            summary = json.loads(out[0])
            self.assertTrue(summary['candidates'])
            first = summary['candidates'][0]['candidate']
            shown = json.loads(tool('workflow_contact_frames')('clip.mp4', candidate=first)[0])
            self.assertIn(first, shown['candidates_shown'])
            self.assertTrue(all(r['roi'][2] - r['roi'][0] <= video['width'] for r in shown['frames']))
            self.assertNotIn(first, flow_uncovered(self.root, self.inspector))
        finally:
            os.environ.pop('VR_VBALL_SHARED_CACHE', None)


def flow_uncovered(root, inspector):
    from workflow import Workflow
    flow = Workflow(root, inspector)
    return flow.uncovered_candidates(flow.load())


if __name__ == '__main__':
    unittest.main()
