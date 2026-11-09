"""tilt_box_v1: the box pose from a mask, the corner a loose object rolls to, and the tilt ledger's checks."""
import unittest

import numpy as np

import test_workflow as base  # noqa: F401  (puts this folder and video_mcp_v2 on the path)
import box
import evidence_repair  # noqa: E402


def outline(width=200, height=120, angle_deg=0.0, size=(360, 640)):
    import cv2
    mask = np.zeros(size, np.uint8)
    rect = ((320, 180), (width, height), angle_deg)
    cv2.fillPoly(mask, [cv2.boxPoints(rect).astype(np.int32)], 1)
    return mask.astype(bool)


class BoxTests(unittest.TestCase):
    def test_roll_sign_follows_the_lower_side(self):
        self.assertAlmostEqual(box.measure(outline())['roll_deg'], 0.0, places=1)
        self.assertGreater(box.measure(outline(angle_deg=10))['roll_deg'], 5)    # clockwise in the image: right lower
        self.assertLess(box.measure(outline(angle_deg=-10))['roll_deg'], -5)

    def test_a_shortened_outline_reads_as_the_far_edge_lower(self):
        rest = {i: box.measure(outline(height=120 + (i % 2))) for i in range(6)}
        ref = box.rest_reference(rest, list(rest))
        dev = box.deviations(box.measure(outline(height=40)), ref)
        self.assertTrue(any(r.startswith('far lower') for r in box.reading(dev)), box.reading(dev))

    def test_the_object_rolls_to_the_lower_side_on_each_axis(self):
        self.assertEqual(box.final_corner('far-left', [['far'], ['right'], ['near'], ['left'], ['right']]), 'near-right')
        self.assertEqual(box.final_corner('far-left', []), 'far-left')
        self.assertEqual(box.final_corner('near-left', [['far', 'right']]), 'far-right')
        self.assertEqual(box.image_terms('near-right'), 'bottom-right')


class LedgerTests(unittest.TestCase):
    W = base.WorkflowTests
    setUp, tearDown, register, overview = W.setUp, W.tearDown, W.register, W.overview

    def prepared(self):
        self.flow.start('clip.mp4', 'tilt_ledger', 'the corner where the ball rests at the end of the video')
        self.overview()
        elapsed = self.inspector._load('clip.mp4')['elapsed']
        view = self.register('video_frames', dict(video_path='clip.mp4', coordinate_system='px',
                                                  frames=[dict(frame_index=1, seconds=elapsed[1])]), b'\xff\xd8')
        self.flow.object_start('clip.mp4', 'far-left', elapsed[1], [20, 15], view, 'the ball sits in the open box')
        cands = [dict(candidate='T1', start_seconds=elapsed[5], end_seconds=elapsed[8], peak_seconds=elapsed[6],
                      peak_frame=6, measured_reading=['right lower']),
                 dict(candidate='T2', start_seconds=elapsed[20], end_seconds=elapsed[22], peak_seconds=elapsed[21],
                      peak_frame=21, measured_reading=[])]
        self.flow.set_pose(dict(candidates=cands, rest=[0, elapsed[3]]))
        views = {}
        for c, (a, b) in (('T1', (4, 9)), ('T2', (19, 23))):
            iid = self.register('workflow_tilt_frames', dict(video_path='clip.mp4', coordinate_system='px',
                                                             frames=[dict(frame_index=a, seconds=elapsed[a])]), b'\xff\xd8')
            self.flow.record_tilt_view(iid, [c], [elapsed[a], elapsed[b]])
            views[c] = iid
        return elapsed, views

    def test_every_candidate_is_a_tilt_or_dismissed_and_the_corner_is_computed(self):
        elapsed, views = self.prepared()
        tilt = dict(start_seconds=elapsed[5], end_seconds=elapsed[8], inspection_id=views['T1'],
                    seen='the outline rotates clockwise, its right end drops below the rest line')
        with self.assertRaises(ValueError):     # the measurement says right lower; "left" needs a measurement note
            self.flow.set_tilts('clip.mp4', [dict(tilt, lower=['left'])])
        out = self.flow.set_tilts('clip.mp4', [dict(tilt, lower=['right'])])
        self.assertEqual(out['unsettled_candidates'], ['T2'])
        self.assertIsNone(self.flow.answer('clip.mp4', 'final_corner')['answer'])
        self.flow.set_tilts('clip.mp4', [dict(tilt, lower=['near', 'right'])],
                            dismissed=[dict(candidate='T2', inspection_id=views['T2'],
                                            reason='the box is lifted level and set down; no edge goes lower')],
                            revision_reason='T2 checked; the first tilt also lowers the near edge')
        self.assertEqual(self.flow.answer('clip.mp4', 'final_corner')['answer'], 'near-right (bottom-right in the image)')
        with self.assertRaises(ValueError):     # the letter must be tied to the computed corner
            self.flow.answer('clip.mp4', 'option', value='A', derivation='looks like corner 3')
        result = self.flow.answer('clip.mp4', 'option', value='A',
                                  derivation='the ball ends bottom-right, which the question numbers 3: option A')
        self.assertEqual(result['answer'], 'A')
        self.assertEqual(evidence_repair.check_evidence(self.root, '', 'ANSWER: A')['status'], 'accepted')


if __name__ == '__main__':
    unittest.main()
