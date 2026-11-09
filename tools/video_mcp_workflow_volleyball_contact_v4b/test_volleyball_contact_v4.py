"""volleyball_contact_v4: contact candidates from synthetic ball tracks, person-track reach, and the contact ledger's checks
(the v2 tests, adapted only where v3 adds a required input: the net mark, a block's direction_frames, the touch view's
untracked region column), plus the v3 checks: people near the ball without a track, blocks without a measured
direction change, and the ball's side of the net."""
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


class ReachTests(unittest.TestCase):
    """people.reach: the envelope scales with the player's own size in the image."""
    import people as P

    def check(self, box, point, scale=1.0, boxes_extra=None):
        P = self.P
        b = [v * scale for v in box]
        boxes = {f: {'person:1': b} for f in (9, 10, 11)}
        for f, extra in (boxes_extra or {}).items():
            boxes.setdefault(f, {})['person:1'] = [v * scale for v in extra]
        return P.reach(boxes, 'person:1', 10, (point[0] * scale, point[1] * scale, 'detected'), 25.0)

    def test_in_and_out_of_reach_relative_to_box_height(self):
        box = [100, 100, 130, 200]            # a standing player 100 px tall, centre x = 115
        for scale in (1.0, 0.2, 3.0):         # the same body at any image size gives the same verdict
            self.assertTrue(self.check(box, (115 + 45, 120), scale)['in_reach'])        # 0.45 of height sideways
            self.assertFalse(self.check(box, (115 + 70, 120), scale)['in_reach'])       # 0.7 sideways: beyond arm span
            self.assertTrue(self.check(box, (115, 100 - 30), scale)['in_reach'])        # 0.3 above the head
            self.assertFalse(self.check(box, (115, 100 - 50), scale)['in_reach'])       # 0.5 above: beyond reach
            self.assertFalse(self.check(box, (115, 200 + 20), scale)['in_reach'])       # below the feet
            out = self.check(box, (115 + 70, 120), scale)['best']['outside_by_sizes']
            self.assertAlmostEqual(out, 0.7 - 0.5 - 0.055, places=2)

    def test_a_crouching_player_keeps_the_standing_size(self):
        crouched = [100, 150, 130, 200]       # 50 px tall at the contact, 100 px tall in neighbouring frames
        standing = {f: [100, 100, 130, 200] for f in range(0, 9)}
        self.assertTrue(self.check(crouched, (115 + 45, 170), boxes_extra=standing)['in_reach'])
        self.assertFalse(self.check(crouched, (115 + 45, 170))['in_reach'])   # alone, 50 px tall: out of reach

    def test_frames_either_side_count(self):
        P = self.P
        boxes = {9: {'person:1': [100, 100, 130, 200]}, 10: {'person:1': [300, 100, 330, 200]}}
        ball = {9: (120, 120, 'detected'), 10: (120, 120, 'interpolated')}
        self.assertTrue(P.reach(boxes, 'person:1', 10, ball, 25.0)['in_reach'])
        self.assertEqual(list(P.in_reach(boxes, 10, ball, 25.0)), ['person:1'])
        self.assertEqual(P.in_reach(boxes, 13, ball, 25.0), {})


# Synthetic court for the ledger tests (clip.mp4 is 120 x 60, 150 frames at 30 fps). Every person box is 20 px
# tall, so the reach envelope is centre x +/- 11.1 px and from 7.7 px above the head to 1.1 px below the feet.
TRACKS = {'person:1': 13, 'person:2': 28, 'person:3': 43,       # team A (centre x)
          'person:4': 73, 'person:5': 88, 'person:6': 103,      # team B
          'person:7': 58}                                       # switches from A4 to B4 at 2.5 s
FAR = (60.0, 2.0, 'detected')                                   # out of everyone's reach


def box_of(cx):
    return [cx - 3.0, 30.0, cx + 3.0, 50.0]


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

    def touch_view(self, frame, tracks):
        iid = self.view(range(frame - 3, frame + 4), 'workflow_touch_view')
        self.flow.record_touch_view(iid, frame, range(frame - 3, frame + 4), tracks)
        return iid

    def ball_at(self, positions):
        """Ball path: far away except at the given frames ({frame: (x, y) or (x, y, how)})."""
        path = {f: FAR for f in range(150)}
        for f, p in positions.items():
            path[f] = tuple(p) if len(p) == 3 else (float(p[0]), float(p[1]), 'detected')
        self.flow.set_ball_track(dict(candidates=self.cands), path)

    def link(self, track, view, a=0.0, b=5.0):
        return dict(track_id=track, start_seconds=a, end_seconds=b, inspection_id=view)

    def prepared(self, balls=None, net=None):
        self.flow.start('clip.mp4', 'contact_ledger', 'one hit = a player touching the ball; floor, net, toss excluded')
        self.overview()
        e = self.inspector._load('clip.mp4')['elapsed']
        self.e = e
        boxes = {f: {t: box_of(cx) for t, cx in TRACKS.items()} for f in range(150)}
        self.flow.set_player_tracks('sam3/person', boxes, dict(prompt='person'),
                                    [dict(track_id=t) for t in TRACKS])
        roster = self.view([5])
        sheet = self.view([5, 100], 'workflow_player_tracks', (0, 0, 120, 60))
        with self.assertRaises(ValueError):        # a full-frame view is not magnified
            self.flow.set_players('clip.mp4', [dict(id='A1', team='A', description='number 1, front left',
                                                    inspection_id=self.view([5], 'video_frames', (0, 0, 120, 60)),
                                                    tracks=[self.link('person:1', sheet)])])
        with self.assertRaises(ValueError):        # both teams must be registered
            self.flow.set_players('clip.mp4', [dict(id='A1', team='A', description='number 1, front left',
                                                    inspection_id=roster, tracks=[self.link('person:1', sheet)])])
        players = [dict(id=f'{t}{n}', team=t, description=f'team {t} shirt number {n}', inspection_id=roster,
                        tracks=[self.link(f'person:{n + (3 if t == "B" else 0)}', sheet)])
                   for t in 'AB' for n in (1, 2, 3)]
        players += [dict(id='A4', team='A', description='team A shirt number 4', inspection_id=roster,
                         tracks=[self.link('person:7', sheet, 0.0, 2.5)]),
                    dict(id='B4', team='B', description='team B shirt number 4', inspection_id=roster,
                         tracks=[self.link('person:7', sheet, 2.5, 5.0)])]
        with self.assertRaises(ValueError):        # every player is linked to a track (or says why not)
            self.flow.set_players('clip.mp4', [dict(p, tracks=[]) if p['id'] == 'A1' else p for p in players])
        with self.assertRaises(ValueError):        # one track cannot be two players at the same time
            self.flow.set_players('clip.mp4', [dict(p, tracks=[self.link('person:1', sheet)]) if p['id'] == 'A2'
                                               else p for p in players])
        plain = self.view([5], 'video_frames')
        with self.assertRaises(ValueError):        # the link view must show the track labels
            self.flow.set_players('clip.mp4', [dict(p, tracks=[self.link('person:1', plain)]) if p['id'] == 'A1'
                                               else p for p in players])
        with self.assertRaises(ValueError):        # unknown track
            self.flow.set_players('clip.mp4', [dict(p, tracks=[self.link('person:99', sheet)]) if p['id'] == 'A1'
                                               else p for p in players])
        out = self.flow.set_players('clip.mp4', players)
        self.assertEqual(out['on_court'], {'A': 4, 'B': 4})
        self.cands = [dict(candidate='C1', start_frame=10, end_frame=14, start_seconds=e[10], end_seconds=e[14],
                           kinds=['direction']),
                      dict(candidate='C2', start_frame=40, end_frame=60, start_seconds=e[40], end_seconds=e[60],
                           kinds=['gap']),
                      dict(candidate='C3', start_frame=90, end_frame=95, start_seconds=e[90], end_seconds=e[95],
                           kinds=['gap'])]
        self.ball_at(balls or {})
        if net is None:   # the v2 tests: the side is unknown everywhere (checked in SideTests)
            self.flow.set_net('clip.mp4', [], not_visible_reason='synthetic court without a net in these tests')
        else:
            self.flow.set_net('clip.mp4', net)
        return e

    def hit(self, frame, player, track, view, **kw):
        return dict(dict(seconds=self.e[frame], kind='hit', player_id=player, track_id=track, inspection_id=view,
                         seen='forearms meet the ball, it rises back the way it came', direction_changed=True,
                         identity_check='shirt number and team colour as registered'), **kw)

    def floor(self, frame, view):
        return dict(seconds=self.e[frame], kind='floor', inspection_id=view,
                    seen='the ball lands on the floor and bounces up')

    def test_ledger_end_to_end(self):
        e = self.prepared({12: (8, 28), 45: (75, 28), 58: (88, 28), 60: (43, 28)})
        self.assertTrue(any(m.startswith('contact_frames') for m in self.flow.missing()))
        v1 = self.contact_view(7, 17)
        v2a, v2b = self.contact_view(37, 50), self.contact_view(51, 63)   # two pages, one frame apart
        self.assertEqual(self.flow.uncovered_candidates(self.flow.load()), ['C3'])
        v3 = self.contact_view(87, 98)
        self.assertFalse(any(m.startswith('contact_frames') for m in self.flow.missing()))
        with self.assertRaises(ValueError):        # unregistered player
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A9', 'person:1', v1)])
        with self.assertRaises(ValueError):        # a swing without the ball changing direction is not a hit
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, direction_changed=False)])
        with self.assertRaises(ValueError):        # the view must cover the contact
            self.flow.set_contacts('clip.mp4', [self.hit(30, 'A1', 'person:1', v1)])
        with self.assertRaises(ValueError):        # team must match the registry
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, team='B')])
        with self.assertRaises(ValueError):        # a hit names the person track
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', '', v1)])
        toss = dict(seconds=e[9], kind='toss', player_id='A1', inspection_id=v1,
                    seen='the ball leaves A1\'s hand going straight up before the serve')
        contacts_ = [toss, self.hit(12, 'A1', 'person:1', v1), self.hit(45, 'B1', 'person:4', v2a),
                     dict(seconds=e[52], kind='fake', player_id='B3', inspection_id=v2b,
                          seen='B3 jumps and swings but the ball passes above the hand unchanged'),
                     self.hit(58, 'B2', 'person:5', v2b), self.hit(60, 'A3', 'person:3', v2b)]
        out = self.flow.set_contacts('clip.mp4', contacts_)
        self.assertEqual(out['unsettled_candidates'], ['C3'])
        self.assertIsNone(self.flow.answer('clip.mp4', 'hits')['answer'])
        with self.assertRaises(ValueError):        # a candidate holding a contact cannot be dismissed
            self.flow.set_contacts('clip.mp4', contacts_, revision_reason='dismissing C1 for the test',
                                   dismissed=[dict(candidate='C1', inspection_id=v1, reason='the ball flies on, no touch')])
        self.flow.set_contacts('clip.mp4', contacts_ + [self.floor(93, v3)], revision_reason='C3 checked: the ball lands')
        self.assertEqual(self.flow.answer('clip.mp4', 'hits')['answer'], '4')            # toss and fake not counted
        self.assertEqual(self.flow.answer('clip.mp4', 'team_touchers', ['B'])['answer'], '2')
        self.assertEqual(self.flow.answer('clip.mp4', 'team_touchers', ['A'])['answer'], '2')
        self.assertEqual(self.flow.answer('clip.mp4', 'team_non_touchers', ['A'])['answer'], '2')
        self.assertEqual(self.flow.answer('clip.mp4', 'contact_sequence')['answer'], 'A, B, B, A')
        with self.assertRaises(ValueError):
            self.flow.answer('clip.mp4', 'team_touchers', ['C'])
        with self.assertRaises(ValueError):        # the letter must be tied to the computed value
            self.flow.answer('clip.mp4', 'option', ['team_non_touchers', 'B'], value='C', derivation='three of them')
        result = self.flow.answer('clip.mp4', 'option', ['team_non_touchers', 'B'], value='C',
                                  derivation='team B has 4 registered players and 2 touchers, so 2 did not touch: C')
        self.assertEqual(result['answer'], 'C')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: C')['status'], 'accepted')
        hit = self.flow.load()['contacts'][1]
        self.assertEqual((hit['track_id'], hit['ball_estimated'], list(hit['in_reach'])), ('person:1', False, ['person:1']))

    def settled(self, views):
        return [dict(candidate=c, inspection_id=v, reason='the ball flies on in a smooth arc, nobody near it')
                for c, v in zip(('C1', 'C2', 'C3'), views) if v]

    def test_dismissed_candidates_settle_and_players_can_be_revised(self):
        self.prepared({12: (8, 28)})
        views = [self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)]
        self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', views[0]), self.floor(93, views[2])],
                               dismissed=self.settled([None, views[1], None]))
        self.assertEqual(self.flow.answer('clip.mp4', 'hits')['answer'], '1')
        with self.assertRaises(ValueError):        # registering again needs a reason
            self.flow.set_players('clip.mp4', [])
        roster, sheet = self.view([5]), self.view([5], 'workflow_player_tracks', (0, 0, 120, 60))
        out = self.flow.set_players('clip.mp4', [dict(id=i, team=i[0], description=f'shirt number {i[1]}',
                                                      inspection_id=roster, tracks=[self.link(t, sheet)])
                                                 for i, t in (('A2', 'person:1'), ('B1', 'person:4'))],
                                    revision_reason='re-read the shirt numbers')
        self.assertTrue(out['contacts_cleared'])  # A1 is gone, so the contacts must be recorded again
        self.assertIsNone(self.flow.answer('clip.mp4', 'hits')['answer'])

    # -- (a) track-linked identity and reach ---------------------------------------------------------
    def test_track_linked_identity(self):
        self.prepared({12: (8, 28), 45: (58, 28), 58: (58, 28), 60: (8, 28), 93: (58, 28)})
        v1, v2, v3 = self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)
        with self.assertRaises(ValueError) as caught:   # the ball is at person:1, who is A1, not A2
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A2', 'person:1', v1)])
        self.assertIn('not linked to A2', str(caught.exception))
        with self.assertRaises(ValueError) as caught:   # person:7 is A4 until 2.5 s and B4 after
            self.flow.set_contacts('clip.mp4', [self.hit(93, 'A4', 'person:7', v3)])
        self.assertIn('linked to B4', str(caught.exception))
        # The same track at two moments is the same player; a switching track follows its links.
        out = self.flow.set_contacts('clip.mp4', [
            self.hit(12, 'A1', 'person:1', v1), self.hit(45, 'A4', 'person:7', v2), self.hit(60, 'A1', 'person:1', v2),
            self.hit(93, 'B4', 'person:7', v3), self.floor(95, v3)])
        self.assertEqual(out['hits'], 4)
        self.assertEqual(self.flow.answer('clip.mp4', 'team_touchers', ['A'])['answer'], '2')   # A1 twice, A4 once
        self.assertEqual(self.flow.answer('clip.mp4', 'team_touchers', ['B'])['answer'], '1')   # B4 on the same track

    def test_ball_out_of_the_named_players_reach_is_rejected(self):
        self.prepared({12: (8, 28)})
        v1, v3 = self.contact_view(7, 17), self.contact_view(87, 98)
        sheet = self.view([5, 100], 'workflow_player_tracks', (0, 0, 120, 60))
        roster = self.view([5])
        players = self.flow.load()['players']
        # Register person:3 as A1 too (relinked from 0 to 5 s); the ball at x = 8 is out of person:3's reach.
        revised = [dict(id=p['id'], team=p['team'], description=p['description'], inspection_id=roster,
                        tracks=[self.link(l['track_id'], sheet, l['start_seconds'], l['end_seconds'])
                                for l in p['tracks']]) for p in players.values()]
        for p in revised:
            if p['id'] == 'A1':
                p['tracks'].append(self.link('person:3', sheet, 0.0, 1.0))
            if p['id'] == 'A3':
                p['tracks'] = [self.link('person:3', sheet, 1.1, 5.0)]
        self.flow.set_players('clip.mp4', revised, revision_reason='person:3 follows A1 early on')
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:3', v1)])
        self.assertIn('not within reach', str(caught.exception))
        self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1), self.floor(93, v3)])

    def test_estimated_ball_needs_the_body_part_in_seen(self):
        self.prepared({12: (8, 28, 'interpolated')})
        v1, v3 = self.contact_view(7, 17), self.contact_view(87, 98)
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1,
                                                         seen='the ball goes back up after this moment')])
        self.assertIn('interpolated', str(caught.exception))
        self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1), self.floor(93, v3)])
        self.assertTrue(self.flow.load()['contacts'][0]['ball_estimated'])

    def test_a_touch_where_the_tracker_saw_no_turn_needs_a_note(self):
        self.prepared({30: (8, 28)})
        v, v3 = self.contact_view(25, 35), self.contact_view(87, 98)
        with self.assertRaises(ValueError):
            self.flow.set_contacts('clip.mp4', [self.hit(30, 'A1', 'person:1', v), self.floor(93, v3)])
        self.flow.set_contacts('clip.mp4', [self.hit(30, 'A1', 'person:1', v, measurement_note='the tracker lost '
                                                     'the ball against the crowd here'), self.floor(93, v3)])

    # -- (b) who touched it -------------------------------------------------------------------------
    def test_several_players_in_reach_need_the_touch_view_and_others(self):
        self.prepared({12: (20, 28)})              # in reach of person:1 (A1) and person:2 (A2)
        v1, v3 = self.contact_view(7, 17), self.contact_view(87, 98)
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1), self.floor(93, v3)])
        self.assertIn('workflow_touch_view', str(caught.exception))
        partial = self.touch_view(12, ['person:1'])
        with self.assertRaises(ValueError):        # the view must show every player in reach
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, touch_inspection_id=partial),
                                                self.floor(93, v3)])
        tv = self.touch_view(12, ['person:1', 'person:2'])
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, touch_inspection_id=tv),
                                                self.floor(93, v3)])
        self.assertIn('others_not_touching', str(caught.exception))
        why = 'A2 jumps with arms up but the ball passes behind her head, direction unchanged at her'
        self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, touch_inspection_id=tv,
                                                     others_not_touching={'person:2': why}), self.floor(93, v3)])
        hit = self.flow.load()['contacts'][0]
        self.assertEqual(sorted(hit['in_reach']), ['person:1', 'person:2'])
        self.assertEqual(hit['in_reach']['person:2']['players'], ['A2'])
        self.assertEqual(hit['others_not_touching'], {'person:2': why})

    def test_a_decoy_jumper_in_reach_is_rejected_without_others_not_touching(self):
        self.prepared({12: (20, 28)})
        v1, v3 = self.contact_view(7, 17), self.contact_view(87, 98)
        tv = self.touch_view(12, ['person:1', 'person:2'])
        # Crediting the visible jumper (A2): the hitter behind (A1) is in reach and must be ruled out explicitly.
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A2', 'person:2', v1, touch_inspection_id=tv,
                                                         others_not_touching={'person:2': 'x' * 30}),
                                                self.floor(93, v3)])
        self.assertIn('person:1', str(caught.exception))

    # -- (c) rally structure -------------------------------------------------------------------------
    def test_rally_end(self):
        self.prepared({12: (8, 28), 45: (75, 28), 93: (88, 28)})
        v1, v2, v3 = self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)
        hits = [self.hit(12, 'A1', 'person:1', v1), self.hit(45, 'B1', 'person:4', v2)]
        with self.assertRaises(ValueError) as caught:  # a hit after the rally ended
            self.flow.set_contacts('clip.mp4', hits + [self.floor(50, v2), self.hit(93, 'B2', 'person:5', v3)])
        self.assertIn('after the end', str(caught.exception))
        with self.assertRaises(ValueError):            # two ends for one rally: the second is after the end
            self.flow.set_contacts('clip.mp4', hits + [self.floor(50, v2), self.floor(93, v3)])
        out = self.flow.set_contacts('clip.mp4', hits, dismissed=self.settled([None, None, v3]))
        self.assertEqual(out['rally_ends'], 0)         # recorded, but the answer is blocked
        blocked = self.flow.answer('clip.mp4', 'hits')
        self.assertIsNone(blocked['answer'])
        self.assertTrue(any(m.startswith('rally_end') for m in blocked['missing_steps']))
        self.flow.set_contacts('clip.mp4', hits + [self.floor(50, v2)], dismissed=self.settled([None, None, v3]),
                               revision_reason='the ball lands after B1')
        self.assertEqual(self.flow.answer('clip.mp4', 'hits')['answer'], '2')
        # Two rallies: two ends, hits between them belong to the second.
        self.flow.set_contacts('clip.mp4', hits + [self.floor(50, v2), self.hit(93, 'B2', 'person:5', v3),
                                                   self.floor(95, v3)], rallies=2, revision_reason='two rallies')
        self.assertEqual(self.flow.answer('clip.mp4', 'hits')['answer'], '3')
        with self.assertRaises(ValueError):            # a rally needs a hit before its end
            self.flow.set_contacts('clip.mp4', hits + [self.floor(50, v2), self.floor(93, v3)], rallies=2,
                                   revision_reason='two rallies')

    def test_three_hits_double_hits_and_blocks(self):
        # A1, A2, A3 then A1 again: four team-A hits in a row.
        balls = {10: (8, 28), 11: FAR, 12: (28, 28), 13: FAR, 14: (43, 28), 45: (8, 28), 46: FAR,
                 50: (73, 28), 55: (88, 28), 58: (103, 28), 60: (73, 28)}
        e = self.prepared(balls)
        v1, v2, v3 = self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)
        a3 = [self.hit(10, 'A1', 'person:1', v1), self.hit(12, 'A2', 'person:2', v1),
              self.hit(14, 'A3', 'person:3', v1)]
        end = [self.floor(93, v3)]
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', a3 + [self.hit(45, 'A1', 'person:1', v2)] + end)
        self.assertIn('4 times in a row', str(caught.exception))
        # The same with frame evidence of the exception is recorded.
        exc = dict(evidence='the ball came back off the net onto team A\'s side, so A played it again',
                   inspection_id=v2)
        self.flow.set_contacts('clip.mp4', a3 + [self.hit(45, 'A1', 'person:1', v2, rule_exception=exc)] + end)
        self.assertIn('rule_exception', self.flow.load()['contacts'][3])
        # A block by B resets the count: B blocks, then B plays three more times.
        # v4: no ball path is measured around this block, so it rests on block_evidence from a magnified view.
        evidence = dict(inspection_id=v2, contact='the ball meets B1\'s raised hands just above the tape',
                        ball_before=dict(seconds=e[48], direction='coming from team A\'s side towards the net'),
                        ball_after=dict(seconds=e[52], direction='going back towards team A\'s side'))
        block = dict(self.hit(50, 'B1', 'person:4', v2), kind='block', block_evidence=evidence,
                     direction_frames=dict(before_seconds=e[48], after_seconds=e[52], inspection_id=v2))
        ok = a3 + [block, self.hit(55, 'B2', 'person:5', v2), self.hit(58, 'B3', 'person:6', v2),
                   self.hit(60, 'B1', 'person:4', v2)] + end
        self.flow.set_contacts('clip.mp4', ok, revision_reason='block recorded')
        with self.assertRaises(ValueError) as caught:  # the same blocks as hits: four B hits in a row
            self.flow.set_contacts('clip.mp4', a3 + [dict(block, kind='hit')] + ok[4:],
                                   revision_reason='the block recorded as a hit')
        self.assertIn('4 times in a row', str(caught.exception))
        with self.assertRaises(ValueError) as caught:  # a block must answer the other team's hit
            self.flow.set_contacts('clip.mp4', [self.hit(10, 'A1', 'person:1', v1),
                                                dict(self.hit(12, 'A2', 'person:2', v1), kind='block',
                                                     direction_frames=dict(before_seconds=e[11], after_seconds=e[13],
                                                                           inspection_id=v1),
                                                     block_evidence=dict(evidence, inspection_id=v1,
                                                                         ball_before=dict(evidence['ball_before'],
                                                                                          seconds=e[11]),
                                                                         ball_after=dict(evidence['ball_after'],
                                                                                         seconds=e[13])))] + end,
                                   revision_reason='block by the same team')
        self.assertIn('block answers', str(caught.exception))
        with self.assertRaises(ValueError) as caught:  # a player hitting twice in a row
            self.flow.set_contacts('clip.mp4', [self.hit(10, 'A1', 'person:1', v1),
                                                self.hit(45, 'A1', 'person:1', v2)] + end, revision_reason='double hit check')
        self.assertIn('twice in a row', str(caught.exception))
        # answer ops with blocks
        with self.assertRaises(ValueError):            # with a block recorded the counting of blocks must be chosen
            self.flow.answer('clip.mp4', 'hits')
        self.assertEqual(self.flow.answer('clip.mp4', 'hits', ['exclude_blocks'])['answer'], '6')
        self.assertEqual(self.flow.answer('clip.mp4', 'hits', ['include_blocks'])['answer'], '7')
        self.assertEqual(self.flow.answer('clip.mp4', 'contact_sequence', ['include_blocks'])['answer'],
                         'A, A, A, B, B, B, B')
        self.assertEqual(self.flow.answer('clip.mp4', 'team_touchers', ['B'])['answer'], '3')   # B1 blocked, B2, B3 hit
        self.assertEqual(self.flow.answer('clip.mp4', 'team_non_touchers', ['B'])['answer'], '1')  # B4
        result = self.flow.answer('clip.mp4', 'option', ['hits', 'include_blocks'], value='B',
                                  derivation='7 touches including the block: option B')
        self.assertEqual(result['answer'], 'B')


# -- volleyball_contact_v3 --------------------------------------------------------------------------------------
# A vertical net line at x = 65.5 on the synthetic court (team A left of it, team B right), seen from the side: the
# image's up direction runs along the line, so the ball's height cannot move it across and both sides are measured.
NET_X = 65.5


def side_net(margin=2.0):
    return [dict(seconds=0.0, frame=0, shot=0, a=[NET_X, 0.0], b=[NET_X, 60.0], sign={'A': 1, 'B': -1},
                 margin=margin, height_px=60, inspection_id='I-net', points=[], team_points={})]


class UnitV3Tests(unittest.TestCase):
    import people as P

    def test_a_broken_track_is_predicted_at_the_contact(self):
        P = self.P
        boxes = {f: {'person:1': box_of(13), 'person:2': box_of(28)} for f in range(30)}
        for f in (11, 12, 13):
            del boxes[f]['person:2']                     # broken exactly at the contact (frame 12)
        near = P.near_absent(boxes, 12, (24.0, 28.0, 'detected'), 30.0)
        self.assertEqual(list(near), ['person:2'])
        self.assertIn('broken', near['person:2']['how'])
        self.assertEqual(P.near_absent(boxes, 12, (100.0, 28.0, 'detected'), 30.0), {})   # far from the ball
        ends = {f: {'person:2': box_of(28)} for f in range(0, 11)}   # a track that ends before the contact
        self.assertIn('ends', P.near_absent(ends, 12, (28.0, 28.0, 'detected'), 30.0)['person:2']['how'])
        late = {f: {'person:2': box_of(28)} for f in range(0, 2)}    # gone more than NEAR_WINDOW_S before
        self.assertEqual(P.near_absent(late, 20, (28.0, 28.0, 'detected'), 30.0), {})
        after_cut = {f: {'person:2': box_of(28)} for f in range(14, 30)}   # starts after a scene cut at frame 14
        self.assertIn('person:2', P.near_absent(after_cut, 12, (28.0, 28.0, 'detected'), 30.0))
        self.assertEqual(P.near_absent(after_cut, 12, (28.0, 28.0, 'detected'), 30.0, breaks=[14]), {})

    def test_a_moving_track_widens_its_predicted_reach_by_its_own_speed(self):
        P = self.P
        boxes = {f: {'person:2': box_of(28 + 2.0 * f)} for f in range(0, 10)}   # runs 2 px per frame, then lost
        pred = P.predicted_box(boxes, 'person:2', 13, 30.0)
        self.assertAlmostEqual(pred[1], 2.0 * 4, places=3)     # 4 frames from its last box at 2 px per frame

    def test_turn_at(self):
        line = {g: [10.0 + 6.0 * g, 30.0, 0, 0.0, -1.0, 1.0] for g in range(30, 71)}
        flat = contacts.turn_at(line, 50, 0.5)
        self.assertTrue(flat['tested'])
        self.assertFalse(flat['changed'])
        bent = {g: [v[0] if g <= 50 else 310.0 - 6.0 * (g - 50), v[1], 0, 0.0, -1.0, 1.0] for g, v in line.items()}
        self.assertTrue(contacts.turn_at(bent, 50, 0.5)['changed'])
        sparse = {g: v for g, v in line.items() if g < 49 or g > 70}   # no detections after the block
        self.assertFalse(contacts.turn_at(sparse, 50, 0.5)['tested'])

    def test_side_of_respects_the_balls_height(self):
        # Seen across the net (vertical line): both sides measured.
        across = side_net()[0]
        self.assertEqual(contacts.side_of([20.0, 10.0, 0, 0.0, -1.0, 1.0], across, 60)[1], {'A'})
        self.assertEqual(contacts.side_of([90.0, 10.0, 0, 0.0, -1.0, 1.0], across, 60)[1], {'B'})
        self.assertEqual(contacts.side_of([65.0, 10.0, 0, 0.0, -1.0, 1.0], across, 60)[1], {'A', 'B'})   # margin
        # Seen along the court (horizontal floor line, near team below it): a ball below the line is certainly on
        # the near side; above it, it may be a high ball over the near side, so the side is not measured.
        along = dict(a=[0.0, 30.0], b=[120.0, 30.0], sign={'near': 1, 'far': -1}, margin=2.0)
        self.assertEqual(contacts.side_of([50.0, 40.0, 0, 0.0, -1.0, 1.0], along, 60)[1], {'near'})
        self.assertEqual(contacts.side_of([50.0, 20.0, 0, 0.0, -1.0, 1.0], along, 60)[1], {'near', 'far'})


class V3LedgerTests(unittest.TestCase):
    L = LedgerTests
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview
    view, contact_view, touch_view, ball_at, link, prepared, hit, floor = (
        L.view, L.contact_view, L.touch_view, L.ball_at, L.link, L.prepared, L.hit, L.floor)

    def drop(self, track, frames):
        """Remove a track's boxes at the given frames (a broken or missing track)."""
        boxes = {f: {t: box_of(cx) for t, cx in TRACKS.items() if not (t == track and f in frames)} for f in range(150)}
        self.flow.set_player_tracks('sam3/person', boxes, dict(prompt='person'), [dict(track_id=t) for t in TRACKS])

    def with_ref(self, positions, sigma=0.5):
        """Ball path AND its compensated detections (identity camera) for the block and side checks."""
        path = {f: (float(p[0]), float(p[1]), p[2] if len(p) == 3 else 'detected') for f, p in positions.items()}
        ref = {f: [p[0], p[1], 0, 0.0, -1.0, 1.0] for f, p in path.items() if p[2] == 'detected'}
        self.flow.set_ball_track(dict(candidates=self.cands, noise=dict(sigma_px=sigma)), path, ref)

    # -- (a) people near the ball without a track ------------------------------------------------------------------
    def test_a_broken_track_near_the_ball_is_listed_and_needs_others_not_touching(self):
        self.prepared({12: (22, 28)})              # in reach of person:1 (A1); person:2 (A2) would reach it too
        self.drop('person:2', {11, 12, 13})        # ... but A2's track is broken exactly at the contact
        v1, v3 = self.contact_view(7, 17), self.contact_view(87, 98)
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1), self.floor(93, v3)])
        self.assertIn('person:2 absent at the contact', str(caught.exception))
        partial = self.touch_view(12, ['person:1', 'untracked'])
        with self.assertRaises(ValueError):        # the touch view must show the broken track too
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, touch_inspection_id=partial),
                                                self.floor(93, v3)])
        tv = self.touch_view(12, ['person:1', 'person:2', 'untracked'])
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, touch_inspection_id=tv),
                                                self.floor(93, v3)])
        self.assertIn('others_not_touching', str(caught.exception))
        self.assertIn('person:2', str(caught.exception))
        why = 'A2 stands behind A1 with both hands low; the ball meets A1\'s forearms and leaves from there'
        self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, touch_inspection_id=tv,
                                                     others_not_touching={'person:2': why}), self.floor(93, v3)])
        hit = self.flow.load()['contacts'][0]
        self.assertEqual(list(hit['near_without_track']), ['person:2'])
        self.assertEqual(hit['near_without_track']['person:2']['players'], ['A2'])
        self.assertTrue(hit['track_at_contact'])

    def test_a_player_without_a_track_at_the_contact_needs_the_identity_view(self):
        self.prepared({12: (28, 28)})              # at A2 only, whose track is broken at the contact
        self.drop('person:2', {11, 12, 13})
        v1, v3 = self.contact_view(7, 17), self.contact_view(87, 98)
        tv = self.touch_view(12, ['person:2', 'untracked'])
        a2 = lambda **kw: self.hit(12, 'A2', 'person:2', v1, touch_inspection_id=tv, **kw)
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [a2(), self.floor(93, v3)])
        self.assertIn('identity_view', str(caught.exception))
        with self.assertRaises(ValueError) as caught:  # the position must name a team-mate
            self.flow.set_contacts('clip.mp4', [a2(identity_view=dict(
                inspection_id=tv, features='team A shirt number 2 on the back',
                position='in the middle of the court near the others')), self.floor(93, v3)])
        self.assertIn('position', str(caught.exception))
        full = self.view([5], 'video_frames', (0, 0, 120, 60))
        with self.assertRaises(ValueError):            # the identity view must be magnified and show the contact
            self.flow.set_contacts('clip.mp4', [a2(identity_view=dict(
                inspection_id=full, features='team A shirt number 2 on the back',
                position='between A1 on her left and A3 on her right')), self.floor(93, v3)])
        ok = dict(inspection_id=tv, features='team A shirt number 2 on the back',
                  position='between A1 on her left and A3 on her right')
        self.flow.set_contacts('clip.mp4', [a2(identity_view=ok), self.floor(93, v3)])
        hit = self.flow.load()['contacts'][0]
        self.assertFalse(hit['track_at_contact'])
        self.assertEqual(hit['identity_rests_on_view']['inspection_id'], tv)
        # The same player credited as "untracked" (no track named) is accepted with the same identity view ...
        self.flow.set_contacts('clip.mp4', [self.hit(12, 'A2', 'untracked', v1, touch_inspection_id=tv,
                                                     identity_view=ok, others_not_touching={
                                                         'person:2': 'the broken track is A2 herself, credited '
                                                                     'here as untracked; no one else is there'}),
                                            self.floor(93, v3)], revision_reason='credited without a track')
        # ... but not while the player's own linked track is present at the contact.
        self.prepared({12: (8, 28)})
        v1 = self.contact_view(7, 17)
        tv1 = self.touch_view(12, ['person:1', 'untracked'])
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'untracked', v1, touch_inspection_id=tv1,
                                                         identity_view=dict(ok, position='in front of A2 and A3')),
                                                self.floor(93, v3)], revision_reason='untracked while tracked')
        self.assertIn('is present', str(caught.exception))

    def test_an_untracked_person_detected_near_the_ball_needs_others_not_touching(self):
        import people as P
        original = P.detect_people
        P.detect_people = lambda image, region, s: [[0.0, 30.0, 6.0, 50.0, 1.0]]   # a body at x 0..6, no mask
        try:
            self.prepared({12: (8, 28)})          # in reach of person:1 (A1) and of the untracked body
            v1, v3 = self.contact_view(7, 17), self.contact_view(87, 98)
            with self.assertRaises(ValueError) as caught:
                self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1), self.floor(93, v3)])
            self.assertIn('untracked:1', str(caught.exception))
            tv = self.touch_view(12, ['person:1', 'untracked:1', 'untracked'])
            with self.assertRaises(ValueError) as caught:
                self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, touch_inspection_id=tv),
                                                    self.floor(93, v3)])
            self.assertIn('untracked:1', str(caught.exception))
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1, touch_inspection_id=tv,
                                                         others_not_touching={'untracked:1': 'the untracked body at '
                                                                              'the left edge keeps its hands down'}),
                                                self.floor(93, v3)])
            self.assertEqual(list(self.flow.load()['contacts'][0]['untracked_people']), ['untracked:1'])
        finally:
            P.detect_people = original

    # -- (b) a block changes the ball's direction ------------------------------------------------------------------
    def block_ledger(self, v1, v2, v3, **kw):
        e = self.e
        block = dict(self.hit(50, 'B1', 'person:4', v2), kind='block',
                     direction_frames=dict(before_seconds=e[47], after_seconds=e[53], inspection_id=v2), **kw)
        return [self.hit(12, 'A1', 'person:1', v1), block, self.floor(93, v3)]

    def test_a_block_without_a_measured_direction_change_is_rejected(self):
        e = self.prepared()
        # passes B1's hands unchanged; fast enough to fly from A1 to B1 in the frames between their touches (the v4
        # close-touch check is tested separately)
        straight = {g: (73.0 + 2.0 * (g - 50), 25.0) for g in range(30, 71)}
        self.with_ref({**straight, 12: (8.0, 28.0)}, sigma=0.05)
        v1, v2, v3 = self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)
        no_frames = self.block_ledger(v1, v2, v3)
        del no_frames[1]['direction_frames']
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', no_frames)
        self.assertIn('direction_frames', str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', self.block_ledger(v1, v2, v3))
        self.assertIn('block attempt', str(caught.exception))
        # With a reason why the measurement misses the touch, it is recorded with the measurement beside it.
        self.flow.set_contacts('clip.mp4', self.block_ledger(v1, v2, v3, measurement_note='the detections at the '
                                                             'hands are on the blocker\'s white sleeve, not the ball'))
        self.assertFalse(self.flow.load()['contacts'][1]['measured_turn']['changed'])
        # A ball that turns back at the blocker is a block without any note.
        bent = {g: (p[0] if g <= 50 else 73.0 - 1.5 * (g - 50), p[1]) for g, p in straight.items()}
        self.with_ref({**bent, 12: (8.0, 28.0)}, sigma=0.05)
        self.flow.set_contacts('clip.mp4', self.block_ledger(v1, v2, v3), revision_reason='the ball turns back')
        self.assertTrue(self.flow.load()['contacts'][1]['measured_turn']['changed'])
        # Without detections after the block the direction is not measurable: v4 asks for block_evidence from a
        # magnified view of the block frames instead of accepting the claim.
        self.with_ref({**{g: p for g, p in straight.items() if g <= 50}, 12: (8.0, 28.0)}, sigma=0.05)
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', self.block_ledger(v1, v2, v3), revision_reason='ball lost after it')
        self.assertIn('block_evidence', str(caught.exception))
        evidence = dict(inspection_id=v2, contact='the ball meets B1\'s raised hands just above the tape',
                        ball_before=dict(seconds=e[48], direction='coming from team A\'s side towards the net'),
                        ball_after=dict(seconds=e[52], direction='going back towards team A\'s side'))
        self.flow.set_contacts('clip.mp4', self.block_ledger(v1, v2, v3, block_evidence=evidence),
                               revision_reason='ball lost after it')
        saved = self.flow.load()['contacts'][1]
        self.assertFalse(saved['measured_turn']['tested'])
        self.assertFalse(saved['block_measured'])

    # -- (c) the ball's side of the net ----------------------------------------------------------------------------
    def test_a_hit_while_the_ball_is_on_the_other_side_is_rejected(self):
        e = self.prepared(net=side_net())
        balls = {12: (8.0, 28.0), 45: (75.0, 28.0), 57: (70.0, 28.0), 58: (28.0, 28.0, 'interpolated')}
        self.with_ref(balls)
        v1, v2, v3 = self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)
        tv = self.touch_view(58, ['person:2', 'person:4', 'untracked'])
        ledger = [self.hit(12, 'A1', 'person:1', v1), self.hit(45, 'B1', 'person:4', v2),
                  self.hit(58, 'A2', 'person:2', v2, touch_inspection_id=tv, others_not_touching={
                      'person:4': 'B1 is on her own side with hands down when A2 plays it'}), self.floor(93, v3)]
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', ledger)
        self.assertIn('other team\'s side', str(caught.exception))
        exc = dict(evidence='the detection at frame 57 is a white shoe on team B\'s side, not the ball', inspection_id=v2)
        ledger[2] = dict(ledger[2], rule_exception=exc)
        out = self.flow.set_contacts('clip.mp4', ledger)
        self.assertIn('rule exception', out['touch_sequence'][2])
        sides = [c.get('ball_side', {}).get('at_touch') for c in self.flow.load()['contacts']]
        self.assertEqual(sides[:2], ['own side', 'own side'])

    def test_a_team_sequence_without_the_ball_crossing_is_rejected(self):
        e = self.prepared(net=side_net())
        v1, v2, v3 = self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)
        # B hits at 45, the ball stays on B's side (detected every frame) and reaches the net, then A "hits" it.
        balls = {12: (8.0, 28.0), 45: (75.0, 28.0)}
        balls.update({g: (74.0, 28.0) for g in range(46, 59)})
        balls.update({59: (65.0, 28.0), 61: (65.0, 28.0)})           # at the net (inside the margin) around the hit
        self.with_ref(balls)
        ledger = [self.hit(12, 'A1', 'person:1', v1), self.hit(45, 'B1', 'person:4', v2),
                  self.hit(60, 'A2', 'person:2', v2, ball_xy=[28.0, 28.0]), self.floor(93, v3)]
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', ledger)
        self.assertIn('never came over the net', str(caught.exception))
        # The same team continuing after the ball went over: A1 at 12, the ball followed on B's side, A2 at 45.
        balls = {12: (8.0, 28.0), 45: (28.0, 28.0)}
        balls.update({g: (74.0, 28.0) for g in range(14, 44)})
        self.with_ref(balls)
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1), self.hit(45, 'A2', 'person:2', v2),
                                                self.floor(93, v3)])
        self.assertIn('never came over the net', str(caught.exception))
        # A real crossing: the ball appears on A's side before A's hit.
        balls.update({g: (40.0, 28.0) for g in range(30, 44)})
        self.with_ref(balls)
        out = self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1),
                                                  self.hit(45, 'A2', 'person:2', v2), self.floor(93, v3)])
        self.assertEqual(out['side_unknown'], [])

    def test_an_unknown_side_does_not_block(self):
        e = self.prepared(net=side_net())
        v1, v2, v3 = self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)
        # As above, but the ball is lost for most of the way: it may have crossed unseen.
        balls = {12: (8.0, 28.0), 45: (75.0, 28.0), 47: (80.0, 28.0), 48: (80.0, 28.0)}
        self.with_ref(balls)
        out = self.flow.set_contacts('clip.mp4', [self.hit(12, 'A1', 'person:1', v1), self.hit(45, 'B1', 'person:4', v2),
                                                  self.hit(60, 'A2', 'person:2', v2, ball_xy=[28.0, 28.0]),
                                                  self.floor(93, v3)])
        self.assertEqual(len(out['side_unknown']), 2)   # B1's hit too: no detection between A1 and B1
        self.assertIn('no detection', out['side_unknown'][0])
        self.assertIn('crossed unseen', out['side_unknown'][1])
        self.assertTrue(self.flow.load()['contacts'][2]['ball_side']['at_touch'].startswith('unknown'))

    def test_the_net_mark_needs_both_teams_on_opposite_sides(self):
        self.prepared()
        bad = side_net()
        bad[0]['sign'] = {'A': 1, 'B': 1}
        with self.assertRaises(ValueError):
            self.flow.set_net('clip.mp4', bad, revision_reason='marking again')
        with self.assertRaises(ValueError):    # neither a mark nor a reason
            self.flow.set_net('clip.mp4', [], revision_reason='marking again')
        self.assertTrue(self.flow.load()['net']['not_visible'])


def write_sam3(root, video, tracks, prompt='person'):
    """A SAM3-style result: manifest.json, frames/NNNNNN.json, masks/NNNNNN.npz for constant boxes."""
    root.mkdir(parents=True)
    (root / 'frames').mkdir()
    (root / 'masks').mkdir()
    W, H, n = video['width'], video['height'], len(video['elapsed'])
    (root / 'manifest.json').write_text(json.dumps(dict(
        schema_version=2, status='complete', prompts=[prompt], prompt=None, width=W, height=H, frame_count=n,
        timestamps_seconds=video['elapsed'], coordinate_system='px', identity_note='')))
    for i in range(n):
        objects, masks, ids = [], [], []
        for k, (tid, box) in enumerate(tracks.items()):
            x0, y0, x1, y1 = box
            m = np.zeros((H, W), bool)
            m[int(y0):int(y1), int(x0):int(x1)] = True
            objects.append(dict(object_id=k, track_id=tid, prompt=prompt, mask_area_pixels=int(m.sum()),
                                box_xywh_normalized=[x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]))
            masks.append(m)
            ids.append(tid)
        (root / 'frames' / f'{i:06d}.json').write_text(json.dumps(dict(frame_index=i, seconds=video['elapsed'][i],
                                                                         objects=objects)))
        np.savez_compressed(root / 'masks' / f'{i:06d}.npz', masks=np.array(masks), track_ids=np.array(ids))


class ServerTests(unittest.TestCase):
    """workflow_ball_track, workflow_player_tracks, workflow_contact_frames and workflow_touch_view on a cached
    synthetic track and a synthetic SAM3 person result (no model run)."""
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
        # The ball stays inside the 120 x 60 frame: across to the middle, then back (a turn at n // 2).
        track.update(seconds=video['elapsed'], width=video['width'], height=video['height'],
                     ball={str(k): [10 + 0.6 * k if k <= n // 2 else 10 + 0.6 * (n - k), 25.0, 5.0]
                           for k in range(n) if not 20 <= k < 26})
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
            # Person tracks around the ball at the contact frame.
            c = n // 2
            bx, by = track['ball'][str(c)][:2]
            write_sam3(self.root / 'sam3' / 'people', video, {
                'person:0': [bx - 12, by - 2, bx - 6, by + 18],    # in reach (20 px tall, ball 9 px from its centre)
                'person:1': [bx + 4, by, bx + 10, by + 20],        # in reach
                'person:2': [5, 35, 11, 55] if bx > 40 else [105, 35, 111, 55]})   # far away
            out = tool('workflow_player_tracks')('clip.mp4', 'sam3/people')
            sheet = json.loads(out[0])
            self.assertEqual(sorted(t['track_id'] for t in sheet['tracks']), ['person:0', 'person:1', 'person:2'])
            frames = json.loads(tool('workflow_contact_frames')('clip.mp4', start_seconds=video['elapsed'][c],
                                                                end_seconds=video['elapsed'][c])[0])['frames']
            self.assertEqual(frames[0]['tracks_in_reach'], ['person:0', 'person:1'])
            touch = json.loads(tool('workflow_touch_view')('clip.mp4', video['elapsed'][c])[0])
            self.assertEqual(sorted(touch['in_reach']), ['person:0', 'person:1'])
            self.assertEqual([col['track_id'] for col in touch['columns']], ['person:0', 'person:1', 'untracked'])
            self.assertEqual(touch['contact_frame'], c)
        finally:
            os.environ.pop('VR_VBALL_SHARED_CACHE', None)


class ServerV3Tests(unittest.TestCase):
    """workflow_net, the ball side on workflow_contact_frames, and the absent-track and untracked-region columns of
    workflow_touch_view, on a cached synthetic track and a synthetic SAM3 result (no model run)."""
    W = base.WorkflowTests
    setUp, tearDown = W.setUp, W.tearDown

    def test_net_and_touch_view_columns(self):
        try:
            import server
        except ImportError as error:  # pragma: no cover
            self.skipTest(f'server imports unavailable: {error}')
        from workflow import Workflow
        video = self.inspector._load('clip.mp4')
        source = Path(video.get('decode_path') or video['path'])
        cache = self.root / 'vcache'
        cache.mkdir()
        n = len(video['elapsed'])
        c = n // 2
        track = synthetic(n=n, contact=None)
        track.update(seconds=video['elapsed'], width=video['width'], height=video['height'],
                     ball={str(k): [10 + 0.6 * k, 25.0, 5.0] for k in range(n)})
        (cache / (hashlib.sha256(source.read_bytes()).hexdigest() + '.json')).write_text(json.dumps(track))
        os.environ['VR_VBALL_SHARED_CACHE'] = str(cache)
        try:
            app = server.create_server(self.root)
            tool = lambda name: app._tool_manager.get_tool(name).fn
            tool('workflow_start')('clip.mp4', 'contact_ledger', 'one hit = a player touching the ball')
            tool('workflow_ball_track')('clip.mp4')
            bx, by = track['ball'][str(c)][:2]
            write_sam3(self.root / 'sam3' / 'people', video, {
                'person:0': [bx - 12, by - 2, bx - 6, by + 18],    # in reach at the contact
                'person:1': [bx + 4, by, bx + 10, by + 20],        # in reach, but its track breaks at the contact
                'person:2': [110, 35, 116, 55]})                   # far away, the other team
            for i in (c - 1, c, c + 1):
                path = self.root / 'sam3' / 'people' / 'frames' / f'{i:06d}.json'
                record = json.loads(path.read_text())
                record['objects'] = [o for o in record['objects'] if o['track_id'] != 'person:1']
                path.write_text(json.dumps(record))
            sheet = json.loads(tool('workflow_player_tracks')('clip.mp4', 'sam3/people', seconds=[1.0])[0])
            roster = json.loads(tool('workflow_contact_frames')('clip.mp4', start_seconds=1.0, end_seconds=1.0,
                                                                roi=[0, 0, 60, 30])[0])['inspection_id']
            link = lambda t: [dict(track_id=t, start_seconds=0.0, end_seconds=5.0, inspection_id=sheet['inspection_id'])]
            Workflow(self.root, self.inspector).set_players('clip.mp4', [
                dict(id='A1', team='A', description='team A shirt number 1', inspection_id=roster, tracks=link('person:0')),
                dict(id='A2', team='A', description='team A shirt number 2', inspection_id=roster, tracks=link('person:1')),
                dict(id='B1', team='B', description='team B shirt number 1', inspection_id=roster, tracks=link('person:2'))])
            with self.assertRaises(ValueError):            # both team points on one side of the line
                tool('workflow_net')('clip.mp4', 1.0, [[100, 10], [100, 55]], {'A': [20, 50], 'B': [30, 50]}, roster)
            net = json.loads(tool('workflow_net')('clip.mp4', 1.0, [[100, 10], [100, 55]],
                                                  {'A': [20, 50], 'B': [110, 50]}, roster)[0])
            self.assertEqual(net['marks'][0]['sides'], {'A': 'positive', 'B': 'negative'})
            self.assertTrue(all(seg['side'] in ('A', 'B', 'net or unsure') for seg in net['measured_side_by_detection']))
            rows = json.loads(tool('workflow_contact_frames')('clip.mp4', start_seconds=video['elapsed'][c],
                                                              end_seconds=video['elapsed'][c])[0])['frames']
            self.assertEqual(rows[0]['ball_side'], 'A')     # x = 10 + 0.6 c, left of the line at x = 100
            touch = json.loads(tool('workflow_touch_view')('clip.mp4', video['elapsed'][c])[0])
            self.assertEqual(sorted(touch['in_reach']), ['person:0'])
            self.assertEqual(sorted(touch['absent_at_contact']), ['person:1'])
            self.assertEqual([(col['track_id'], col['kind']) for col in touch['columns']],
                             [('person:0', 'track'), ('person:1', 'absent'), ('untracked', 'region')])
        finally:
            os.environ.pop('VR_VBALL_SHARED_CACHE', None)


def flow_uncovered(root, inspector):
    from workflow import Workflow
    flow = Workflow(root, inspector)
    return flow.uncovered_candidates(flow.load())


# -- volleyball_contact_v4 --------------------------------------------------------------------------------------
class V4LedgerTests(unittest.TestCase):
    L, V = LedgerTests, V3LedgerTests
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview
    view, contact_view, ball_at, link, prepared, hit, floor = (
        L.view, L.contact_view, L.ball_at, L.link, L.prepared, L.hit, L.floor)
    with_ref = V.with_ref

    def touches(self, f1, f2, second=('A3', 'person:3')):
        e = self.e
        return [dict(kind='hit', player_id='A1', track_id='person:1', frame=f1, seconds=e[f1], ball=dict(how='detected')),
                dict(kind='hit', player_id=second[0], track_id=second[1], frame=f2, seconds=e[f2],
                     ball=dict(how='detected'))]

    def close(self, saved, contacts):
        return self.flow._close_touches(saved, contacts, self.flow.load(), self.inspector._load('clip.mp4'), 1.0 / 30)

    def slow_ball(self):
        """Detections around A1 (x 13) at frames 4..10 and around A3 (x 43) at frames 14..20, moving 0.5 px/frame:
        at that speed the ball needs about 40 frames to fly the 30 px between the two touch points."""
        self.with_ref({**{f: (10.0 + 0.5 * (f - 4), 28.0) for f in range(4, 11)},
                       **{f: (43.0 + 0.5 * (f - 14), 28.0) for f in range(14, 21)}}, sigma=0.05)

    # -- (2) two different players touching it closer together than the ball can fly between them ----------------
    def test_close_touches_by_different_players_need_the_touch_view_and_both_touches_evidence(self):
        self.prepared()
        self.slow_ball()
        saved = self.touches(10, 14)
        with self.assertRaises(ValueError) as caught:
            self.close(saved, [{}, {}])
        self.assertIn('touch_inspection_id', str(caught.exception))
        tv = self.view(range(10, 15), 'workflow_touch_view')
        self.flow.record_touch_view(tv, 14, range(10, 15), ['person:1', 'person:3'])
        with self.assertRaises(ValueError) as caught:      # the evidence must name both players
            self.close(saved, [{}, dict(touch_inspection_id=tv, both_touches_evidence='the ball changes direction '
                                                                                        'twice in these frames')])
        self.assertIn('both_touches_evidence', str(caught.exception))
        only_one = self.view(range(13, 15), 'workflow_touch_view')
        self.flow.record_touch_view(only_one, 14, range(13, 15), ['person:1', 'person:3'])
        with self.assertRaises(ValueError):               # the touch view must include both contact frames
            self.close(saved, [{}, dict(touch_inspection_id=only_one, both_touches_evidence='x' * 50 + ' A1 A3')])
        out = self.close(saved, [{}, dict(touch_inspection_id=tv, both_touches_evidence=(
            'the ball rises off A1\'s forearms at frame 10, then turns again at A3\'s raised hands at frame 14'))])
        self.assertEqual(out[0]['check'], 'closer than the flight time; evidence given')
        self.assertIn('close_touch', saved[1])

    def test_far_apart_touches_or_one_players_touches_are_not_checked(self):
        self.prepared()
        self.slow_ball()
        self.assertEqual(self.close(self.touches(10, 100), [{}, {}])[0]['check'], 'plausible')
        self.assertEqual(self.close(self.touches(10, 14, ('A1', 'person:1')), [{}, {}]), [])

    def test_an_unknown_ball_speed_does_not_block(self):
        self.prepared()                                   # no detections at all: the speed is unknown
        out = self.close(self.touches(10, 14), [{}, {}])
        self.assertTrue(out[0]['check'].startswith('unknown'))

    # -- (3) a candidate with a measured turn is dismissed only with frame evidence -------------------------------
    def test_a_measured_turn_cannot_be_dismissed_without_unchanged_evidence(self):
        self.prepared({45: (8, 28)})                      # C1 is a direction candidate: a measured turn
        v1, v2, v3 = self.contact_view(7, 17), self.contact_view(37, 63), self.contact_view(87, 98)
        contacts = [self.hit(45, 'A1', 'person:1', v2), self.floor(93, v3)]
        reason = dict(candidate='C1', inspection_id=v1, reason='the ball flies on in a smooth arc, nobody near it')
        with self.assertRaises(ValueError) as caught:
            self.flow.set_contacts('clip.mp4', contacts, dismissed=[reason])
        self.assertIn('unchanged_evidence', str(caught.exception))
        with self.assertRaises(ValueError):               # the evidence must come from a view of that junction
            self.flow.set_contacts('clip.mp4', contacts, dismissed=[dict(reason, unchanged_evidence=dict(
                inspection_id=v3, seen='the tracker jumps to a bright sign on the wall; nobody meets the ball'))])
        self.flow.set_contacts('clip.mp4', contacts, dismissed=[dict(reason, unchanged_evidence=dict(
            inspection_id=v1, seen='the tracker jumps to a bright sign on the wall and back; nobody meets the ball'))])
        self.assertIn('unchanged_evidence', self.flow.load()['contacts_dismissed']['C1'])


if __name__ == '__main__':
    unittest.main()
