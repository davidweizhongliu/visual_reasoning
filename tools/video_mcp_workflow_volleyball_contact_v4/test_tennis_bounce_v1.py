"""tennis_bounce_v1: the court from its corners, zones (on-the-line points are in), and the bounce ledger answers."""
import unittest

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import court
import evidence_repair  # noqa: E402

# A synthetic court seen from behind the near baseline: far baseline at y=60, near baseline at y=300.
CORNERS = [[220, 60], [420, 60], [500, 300], [140, 300]]


class CourtTests(unittest.TestCase):
    def test_zones_follow_each_players_own_left_and_right(self):
        H = court.fit(CORNERS)
        near_left_box = court.to_image(H, (3.5, court.NET + 2))
        far_left_box = court.to_image(H, (7.5, court.NET - 2))   # image right is the far player's left
        far_back = court.to_image(H, (5.0, 2.0))
        self.assertEqual(court.zone(H, near_left_box)['zone'], 'left service box')
        self.assertEqual(court.zone(H, far_left_box)['zone'], 'left service box')
        self.assertEqual(court.zone(H, far_back)['zone'], 'backcourt')
        self.assertEqual(court.zone(H, court.to_image(H, (5.0, -2.0)))['zone'], 'out')

    def test_a_point_nearer_a_line_than_its_measured_error_has_both_candidates(self):
        H = court.fit(CORNERS)
        x, y = court.to_image(H, (court.ALLEY, 3.0))
        sigma = court.bounce_uncertainty(H, (x - 1.0, y), fit_px=0.8, speed_px_per_frame=3.0)
        near = court.zone(H, (x - 1.0, y), sigma)
        self.assertTrue(near['uncertain'])
        self.assertEqual(near['candidates'], ['backcourt', 'out'])
        far_out = court.zone(H, (x - 15.0, y), sigma)
        self.assertFalse(far_out['uncertain'])
        self.assertEqual(far_out['zone'], 'out')

    def test_the_line_is_in_a_ball_touching_it_counts(self):
        H = court.fit(CORNERS)
        self.assertEqual(court.zone(H, court.to_image(H, (court.ALLEY - 0.02, 3.0)))['zone'], 'backcourt')
        self.assertEqual(court.zone(H, court.to_image(H, (court.ALLEY - 0.05, 3.0)))['zone'], 'out')


class LedgerTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview

    def prepared(self):
        self.flow.start('clip.mp4', 'bounce_ledger', 'the court zone of a given bounce of the first point')
        self.overview()
        elapsed = self.inspector._load('clip.mp4')['elapsed']
        view = self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px',
                                                  frames=[dict(frame_index=1, seconds=elapsed[1])]), b'\xff\xd8')
        H = court.fit(self.flow.set_court('clip.mp4', [[30, 10], [90, 10], [110, 70], [10, 70]], elapsed[1], view)['corners'])
        self.flow.record_court_view(view)
        shots = [elapsed[k] for k in (2, 12, 22)]
        self.flow.set_rallies('clip.mp4', [dict(point=1, start_seconds=elapsed[0], end_seconds=elapsed[40], shots=shots,
                                                ending='the receiver misses the last ball')])
        views = {}
        for n, (a, b) in enumerate([(2, 12), (12, 22), (22, 40)]):
            frames = [dict(frame_index=k, seconds=elapsed[k]) for k in range(a, b + 1)]
            iid = self.register('workflow_flight_frames', dict(video_path='clip.mp4', coordinate_system='px', frames=frames), b'\xff\xd8')
            self.flow.record_flight_view(iid, f'P1F{n + 1}')
            views[f'P1F{n + 1}'] = (iid, frames)
        return H, views, elapsed

    def test_the_kth_bounce_from_the_end_is_computed_from_the_ledger(self):
        H, views, elapsed = self.prepared()
        far_back = court.to_image(H, (5.0, 2.0))
        near_right_box = court.to_image(H, (8.0, court.NET + 2))
        with self.assertRaises(ValueError):     # an inferred bounce needs a reason
            self.flow.set_bounces('clip.mp4', [dict(flight='P1F2', inspection_id=views['P1F2'][0], decision='bounce inferred',
                                                    side='far', zone='backcourt', note='ball hidden by the net post')])
        self.flow.set_bounces('clip.mp4', [
            dict(flight='P1F1', inspection_id=views['P1F1'][0], decision='bounce seen', seconds=views['P1F1'][1][5]['seconds'],
                 xy=list(near_right_box), note='the serve lands in the box'),
            dict(flight='P1F2', inspection_id=views['P1F2'][0], decision='bounce inferred', side='far', zone='backcourt',
                 reason='the receiver plays it from behind the baseline', note='ball not visible at the ground'),
            dict(flight='P1F3', inspection_id=views['P1F3'][0], decision='bounce seen', seconds=views['P1F3'][1][4]['seconds'],
                 xy=list(far_back), note='deep ball, not returned')])
        ledger = self.flow.bounce_list(self.flow.load())[1]
        self.assertEqual([b['zone'] for b in ledger], ['right service box', 'backcourt', 'backcourt'])
        self.assertEqual(self.flow.answer('clip.mp4', 'bounce_zone', labels=[1, 3, 'from_end'])['answer'], 'right service box')
        self.assertEqual(self.flow.answer('clip.mp4', 'most_frequent', labels=[1])['answer'], 'backcourt')
        with self.assertRaises(ValueError):     # the letter must be tied to the computed zone
            self.flow.answer('clip.mp4', 'option', labels=['bounce_zone', 1, 2, 'from_end'], value='B', derivation='looks deep')
        result = self.flow.answer('clip.mp4', 'option', labels=['bounce_zone', 1, 2, 'from_end'], value='B',
                                  derivation='the second-to-last bounce is in the backcourt, option B')
        self.assertEqual(result['answer'], 'B')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: B')['status'], 'accepted')


if __name__ == '__main__':
    unittest.main()
