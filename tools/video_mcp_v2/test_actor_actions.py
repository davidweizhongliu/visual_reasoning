"""Actor actions: skeletons bound to a SAM3 track, reach peaks and gaps as candidates, ledger verdicts."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import actor_actions as aa
from events import EventLedger
from test_change_events import write_sam3, write_video
from video import VideoInspector

FRAMES = 90           # 3 s at 30 fps
STRIKES = (20, 50)    # the tracked person's wrist reaches out at these frames
HIDDEN = range(70, 80)  # the person is tracked but the pose model finds no wrist


def skeleton(cx, reach=0.0, wrists=True, facing=-1):
    """COCO-17 points for a person centred at cx; reach moves the near wrist toward the other person."""
    points = [None] * 17
    points[0] = [cx, 40]
    points[5], points[6] = [cx - 8, 60], [cx + 8, 60]
    points[11], points[12] = [cx - 6, 100], [cx + 6, 100]
    points[7], points[8] = [cx - 10, 75], [cx + 10, 75]
    if wrists:
        points[9] = [cx - 8 + facing * reach * 40, 62]
        points[10] = [cx + 8, 80]
    return points


class ActorActionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_video(self.root / 'clip.mp4', [np.full((180, 240, 3), 200, np.uint8)] * FRAMES)
        # SAM3 track of the right-hand person (x 150..200); the other person stands at x~60.
        write_sam3(self.root / 'sam3_person', [(140, 20, 210, 120)] * FRAMES)
        self.skeletons = {}
        for f in range(FRAMES):
            reach = max(0.0, 1.0 - abs(f - min(STRIKES, key=lambda s: abs(f - s))) / 4)
            self.skeletons[f] = [skeleton(175, reach, wrists=f not in HIDDEN), skeleton(60, facing=1)]
        self.inspector = VideoInspector(self.root, timeout=60)
        self.events = EventLedger(self.inspector)

    def tearDown(self):
        self.tmp.cleanup()

    def series(self):
        return aa.series(self.inspector, 'clip.mp4', 'Mpose', self.skeletons, 'sam3_person', 'object:0')

    def test_peaks_and_gaps_become_candidates(self):
        summary, metadata, png = self.series()
        self.assertTrue(png.startswith(b'\x89PNG'))
        peaks = [c for c in summary['candidates'] if c['kind'] == 'peak']
        found = sorted(f for c in peaks for f in c['peak_frames'])
        self.assertEqual(found, list(STRIKES))
        gaps = [c for c in summary['candidates'] if c['kind'] == 'gap']
        self.assertTrue(gaps and gaps[0]['start_frame'] <= HIDDEN[0] and gaps[-1]['end_frame'] >= HIDDEN[-1])
        self.assertEqual(summary['frame_status']['untracked'], 0)
        self.assertEqual({f['frame_index'] for f in metadata['frames']}, set(STRIKES) | {gaps[0]['start_frame']})

    def test_the_other_person_is_never_bound(self):
        # Moving the other person's wrist must not create peaks: only the tracked skeleton counts.
        for f in range(FRAMES):
            self.skeletons[f][1] = skeleton(60, reach=1.0 if f % 10 == 0 else 0.0, facing=1)
        summary, _, _ = self.series()
        self.assertEqual(sorted(f for c in summary['candidates'] for f in c['peak_frames']), list(STRIKES))

    def test_a_partial_body_track_still_binds_its_own_person(self):
        # A point-seeded SAM3 track often covers only part of the body (here a patch of the shirt),
        # which holds no keypoints; it still lies inside its own person's outline.
        write_sam3(self.root / 'sam3_patch', [(170, 64, 180, 72)] * FRAMES)
        summary, _, _ = aa.series(self.inspector, 'clip.mp4', 'Mpose', self.skeletons, 'sam3_patch', 'object:0')
        self.assertEqual(sorted(f for c in summary['candidates'] for f in c['peak_frames']), list(STRIKES))
        self.assertGreater(summary['frame_status']['bound'], FRAMES // 2)
        # A part that sits between the two people is ambiguous and binds nobody.
        self.assertEqual(aa._bind([skeleton(175), skeleton(60)], self.mask_between())[0], None)

    @staticmethod
    def mask_between():
        mask = np.zeros((180, 240), bool)
        mask[60:80, 95:140] = True
        return mask

    def test_sheet_and_review_count_through_the_ledger(self):
        summary, _, _ = self.series()
        first = summary['candidates'][0]
        info, metadata, jpeg = aa.sheet(self.inspector, 'clip.mp4', summary['analysis_id'], first['candidate_id'],
                                        self.skeletons)
        self.assertTrue(jpeg.startswith(b'\xff\xd8') and info['tiles'] >= 10)
        sheet = self.events.evidence.register('clip.mp4', 'external_model_actor_sheet', metadata, jpeg)
        self.events.contract('clip.mp4', 'count', 'strikes by the tracked person', 0, FRAMES - 1,
                             'each strike', 'whole clip', 'strikes')
        review = lambda verdicts, **kw: aa.review(self.events, 'clip.mp4', summary['analysis_id'],
                                                  sheet['inspection_id'], verdicts, 'person', 'strike', **kw)
        out = review([dict(candidate_id=first['candidate_id'], verdict='actions', count=2, note='two quick strikes'),
                      dict(candidate_id='A999', verdict='none', note='x')])
        self.assertEqual(out['counted_actions'], 2)
        self.assertEqual([e['candidate_id'] for e in out['errors']], ['A999'])
        self.assertTrue(review([dict(candidate_id=first['candidate_id'], verdict='actions', count=1, note='one')])['errors'])
        out = review([dict(candidate_id=first['candidate_id'], verdict='actions', count=1, note='one strike')],
                     revision_reason='second look')
        self.assertEqual(out['counted_actions'], 1)
        with self.assertRaisesRegex(ValueError, 'external_model_actor_sheet'):
            aa.review(self.events, 'clip.mp4', summary['analysis_id'], 'Inothing',
                      [dict(candidate_id=first['candidate_id'], verdict='none', note='x')], 'person', 'strike')


    def test_identity_view_tints_each_track_and_draws_all_skeletons(self):
        write_sam3(self.root / 'sam3_other', [(30, 20, 100, 120)] * FRAMES)
        tracks = [dict(results_path='sam3_person', track_id='object:0', label='A'),
                  dict(results_path='sam3_other', track_id='object:0', label='B')]
        info, metadata, jpeg = aa.identity_view(self.inspector, 'clip.mp4', tracks, self.skeletons, 10, 40, fps=10)
        self.assertTrue(jpeg.startswith(b'\xff\xd8'))
        self.assertEqual(info['colours'], dict(A='orange', B='blue'))
        self.assertEqual(len(metadata['frames']), info['tiles'])
        with self.assertRaisesRegex(ValueError, '1..4'):
            aa.identity_view(self.inspector, 'clip.mp4', [], self.skeletons, 10, 40)
        summary, _, _ = self.series()
        info, _, _ = aa.sheet(self.inspector, 'clip.mp4', summary['analysis_id'], summary['candidates'][0]['candidate_id'],
                              self.skeletons, other_tracks=[tracks[1]])
        self.assertIn('orange', info['note'])

    def test_unreviewed_candidates_are_listed_until_each_has_a_verdict(self):
        summary, _, _ = self.series()
        ids = [c['candidate_id'] for c in summary['candidates']]
        self.assertEqual(aa.unreviewed(self.root), {summary['analysis_id']: ids})
        self.events.contract('clip.mp4', 'count', 'strikes', 0, FRAMES - 1, 'each strike', 'whole clip', 'strikes')
        for cid in ids:
            info, metadata, jpeg = aa.sheet(self.inspector, 'clip.mp4', summary['analysis_id'], cid, self.skeletons)
            sheet = self.events.evidence.register('clip.mp4', 'external_model_actor_sheet', metadata, jpeg)
            aa.review(self.events, 'clip.mp4', summary['analysis_id'], sheet['inspection_id'],
                      [dict(candidate_id=cid, verdict='none', note='checked')], 'person', 'strike')
        self.assertEqual(aa.unreviewed(self.root), {})

    def test_other_session_tracks_are_tinted_but_not_a_duplicate_of_the_person(self):
        write_sam3(self.root / 'sam3_results' / 'other', [(30, 20, 100, 120)] * FRAMES)
        write_sam3(self.root / 'sam3_results' / 'same', [(145, 25, 205, 115)] * FRAMES)   # the person again
        for name, prompt in (('other', 'object'), ('same', 'object')):
            path = self.root / 'sam3_results' / name / 'manifest.json'
            path.write_text(path.read_text()[:-1] + ', "tracks": [{"track_id": "object:0"}]}')
        summary, _, _ = self.series()
        info, _, _ = aa.sheet(self.inspector, 'clip.mp4', summary['analysis_id'], summary['candidates'][0]['candidate_id'],
                              self.skeletons)
        self.assertEqual(len(info['tinted']), 2)   # the person plus the other track; the duplicate is skipped

if __name__ == '__main__':
    unittest.main()
