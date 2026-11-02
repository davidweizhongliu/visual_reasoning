"""trace_back_v1: an object followed backward to its source - target, follow, identity checks, origin, answer."""
import unittest

import test_workflow as base  # puts this folder and video_mcp_v2 on the path (its tests run from their own module)
import evidence_repair  # noqa: E402


class TraceBackTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview

    def prepared(self):
        self.flow.start('clip.mp4', 'trace_back', 'the cup the ball comes from')
        self.overview()
        elapsed = self.inspector._load('clip.mp4')['elapsed']
        seed = len(elapsed) - 1
        view = self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px',
                                                  frames=[dict(frame_index=seed, seconds=elapsed[seed])]), b'\xff\xd8')
        self.flow.subject('clip.mp4', 'the ball', 'small orange ball, no stripes', elapsed[seed], [50, 60], view)
        # a backward follow: tiles every 5 frames, one low-confidence tile at frame 20
        frames = [dict(frame_index=k, seconds=elapsed[k], roi=[40, 40, 60, 60], match=0.3 if k == 20 else 0.9)
                  for k in range(0, seed + 1, 5)]
        follow = self.register('video_follow_sheet', dict(video_path='clip.mp4', coordinate_system='px', frames=frames),
                               b'\xff\xd8')
        self.flow.record_follow(follow, dict(sheet_id='s1', page=0, pages=1, interval_seconds=[0.0, elapsed[seed]],
                                             crossings=[], forks=[]))
        sheet_id, chosen = self.flow.origin_frames(follow, elapsed[10])
        origin_view = self.register('workflow_origin_view', dict(video_path='clip.mp4', coordinate_system='px', frames=[
            dict(frame_index=k, seconds=t) for k, t, _ in chosen]), b'\xff\xd8')
        self.flow.record_origin_view(origin_view, sheet_id)
        return follow, origin_view, elapsed

    def test_the_origin_needs_identity_checks_at_uncertain_tiles(self):
        follow, origin_view, elapsed = self.prepared()
        with self.assertRaisesRegex(ValueError, 'low-confidence tile'):
            self.flow.origin('clip.mp4', elapsed[10], 'the cup on the far right',
                             'the ball leaves the far-right cup as it is lifted', origin_view, [follow])
        check = self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px',
                                                   frames=[dict(frame_index=20, seconds=elapsed[20])]), b'\xff\xd8')
        self.flow.identity_check('clip.mp4', follow, elapsed[20], 'same', 'small orange ball, no stripes', check)
        self.flow.origin('clip.mp4', elapsed[10], 'the cup on the far right',
                         'the ball leaves the far-right cup as it is lifted', origin_view, [follow])
        with self.assertRaises(ValueError):   # the option must be tied to the recorded source
            self.flow.answer('clip.mp4', 'option', value='B', derivation='it looks like B')
        result = self.flow.answer('clip.mp4', 'option', value='B',
                                  derivation='the recorded source, the cup on the far right, is option B')
        self.assertEqual(result['answer'], 'B')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: B')['status'], 'accepted')

    def test_a_lost_follow_must_be_followed_again(self):
        follow, origin_view, elapsed = self.prepared()
        check = self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px',
                                                   frames=[dict(frame_index=20, seconds=elapsed[20])]), b'\xff\xd8')
        self.flow.identity_check('clip.mp4', follow, elapsed[20], 'different', 'a white ball instead', check)
        with self.assertRaisesRegex(ValueError, 're-seed'):
            self.flow.origin('clip.mp4', elapsed[10], 'the cup on the far right',
                             'the ball leaves the far-right cup as it is lifted', origin_view, [follow])


if __name__ == '__main__':
    unittest.main()
