"""Evidence provenance, persistence, revisions, and trace export without GPU inference."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from PIL import Image
from video_evidence import EvidenceLedger, preserve_evidence


class Inspector:
    def __init__(self, workspace):
        self.workspace = workspace

    def _load(self, path):
        path = (self.workspace / path).resolve(strict=True)
        if not path.is_relative_to(self.workspace):
            raise ValueError('outside workspace')
        return dict(path=str(path), frame_count=6, width=20, height=20,
                    elapsed=[0, .04, .12, .16, .3, .4])


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / 'work'
        self.work.mkdir()
        (self.work / 'clip.mp4').write_bytes(b'source')
        (self.work / 'other.mp4').write_bytes(b'other source')
        self.inspector = Inspector(self.work)
        self.ledger = EvidenceLedger(self.inspector)
        output = io.BytesIO()
        Image.new('RGB', (20, 20), 'blue').save(output, 'JPEG')
        self.jpeg = output.getvalue()

    def inspect(self, indices=(1, 2, 3), video='clip.mp4', ledger=None):
        frames = [dict(frame_index=i, seconds=self.inspector._load(video)['elapsed'][i],
                       roi=[0, 0, 20, 20], sheet_image_box=[0, 0, 20, 20]) for i in indices]
        return (ledger or self.ledger).register(video, 'video_frames', dict(frames=frames), self.jpeg)['inspection_id']

    def record(self, refs, **kwargs):
        fields = dict(action='record', start_frame=1, end_frame=3,
                      observation='Object A moves left past actor B.', interpretation='Possible interaction.',
                      actors=['object A', 'actor B'], inspection_ids=refs,
                      assessment='supported')
        fields.update(kwargs)
        return self.ledger.record('clip.mp4', **fields)

    def test_vfr_timestamps_real_inspections_and_restart(self):
        ref = self.inspect()
        response = self.record([ref])
        entry = response['entries'][0]
        self.assertEqual((entry['start_seconds'], entry['end_seconds']), (.04, .16))
        self.assertEqual(entry['inspected_frame_ranges'], [[1, 3]])
        self.assertEqual(entry['uninspected_frame_ranges'], [])
        restored = EvidenceLedger(self.inspector).record('clip.mp4')
        self.assertEqual(restored['entries'], response['entries'])
        data = json.loads((self.work/'video_evidence.json').read_text())
        inspection = data['inspections'][ref]
        self.assertEqual(inspection['video_path'], 'clip.mp4')
        self.assertEqual((self.work/inspection['image_path']).read_bytes(), self.jpeg)
        self.assertNotIn(str(self.work), json.dumps(data))
        self.assertEqual(response['assessment_author'], 'model')

    def test_sparse_frames_cannot_certify_full_interval(self):
        ref = self.inspect((1, 3))
        with self.assertRaisesRegex(ValueError, 'throughout'):
            self.record([ref])
        result = self.record([ref], assessment='uncertain', uncertainty='Middle frame unseen.')
        self.assertEqual(result['entries'][0]['uninspected_frame_ranges'], [[2, 2]])
        output = io.BytesIO()
        Image.new('RGB', (20, 20), 'green').save(output, 'JPEG')
        self.jpeg = output.getvalue()
        missing = self.inspect((2,))
        updated = self.record([ref, missing], entry_id=result['entry_id'],
                              resolution_note='The newly inspected middle frame resolves the gap.')
        self.assertFalse(updated['unresolved_entry_ids'])
        self.assertEqual(len(updated['entries']), 1)

    def test_unknown_wrong_source_nonintersecting_and_changed_source(self):
        for ref in ['invented', self.inspect(video='other.mp4')]:
            with self.assertRaisesRegex(ValueError, 'inspection'):
                self.record([ref])
        with self.assertRaisesRegex(ValueError, 'intersect'):
            self.record([self.inspect((5,))])
        ref = self.inspect()
        (self.work/'clip.mp4').write_bytes(b'replaced source')
        with self.assertRaisesRegex(ValueError, 'source video'):
            self.record([ref])

    def test_revisions_overlap_idempotence_and_review(self):
        refs = [self.inspect((0, 1, 2, 3, 4))]
        first = self.record(refs)
        retry = self.record(refs)
        self.assertEqual(first['entry_id'], retry['entry_id'])
        second = self.record(refs, start_frame=2, end_frame=4, observation='Actor B moves right.')
        self.assertEqual(len(second['entries']), 2)
        self.assertEqual(second['possible_overlaps'][0]['frame_interval'], [2, 3])
        review = self.ledger.record('clip.mp4', action='review', conclusion='The objects separate.',
                                    evidence_ids=[first['entry_id'], second['entry_id']])
        self.assertTrue(review['review_matches_current_entries'])
        revised = self.record(refs, entry_id=second['entry_id'], start_frame=2, end_frame=4,
                              observation='Actor B moves right.', assessment='rejected',
                              uncertainty='This does not support the proposed interaction.')
        self.assertFalse(revised['review_matches_current_entries'])
        self.assertFalse(revised['possible_overlaps'])
        with self.assertRaisesRegex(ValueError, 'supported'):
            self.ledger.record('clip.mp4', action='review', conclusion='Wrong reference.',
                               evidence_ids=[second['entry_id']])
        with self.assertRaisesRegex(ValueError, 'cite'):
            self.ledger.record('clip.mp4', action='review', conclusion='Unsupported.')
        data = json.loads((self.work/'video_evidence.json').read_text())
        self.assertEqual(len(data['history']), 3)
        self.assertEqual(data['history'][1]['entry']['assessment'], 'supported')

    def test_validation_uncertainty_bounds_and_unknown_update(self):
        ref = self.inspect()
        for fields in [dict(start_frame=-1), dict(end_frame=6), dict(start_frame=True),
                       dict(observation=' '), dict(assessment='verified'), dict(inspection_ids=[]),
                       dict(assessment='uncertain'), dict(entry_id='unknown')]:
            with self.assertRaises(ValueError):
                self.record([ref], **fields)
        with self.assertRaises(ValueError):
            self.ledger.record('clip.mp4', action='delete')

    def test_artifact_tampering_and_symlinks_are_rejected(self):
        ref = self.inspect()
        data = json.loads((self.work/'video_evidence.json').read_text())
        artifact = self.work/data['inspections'][ref]['image_path']
        artifact.write_bytes(b'changed image')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.record([ref])
        artifact.unlink()
        outside = self.root/'outside.jpg'
        outside.write_bytes(self.jpeg)
        artifact.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'escapes'):
            self.record([ref])
        (self.work/'video_evidence.json').unlink()
        (self.work/'video_evidence.json').symlink_to(self.root/'outside.json')
        with self.assertRaisesRegex(ValueError, 'escapes'):
            self.ledger.record('clip.mp4')

    def test_concurrent_instances_do_not_lose_inspections(self):
        def register(_):
            return self.inspect(ledger=EvidenceLedger(self.inspector))
        with ThreadPoolExecutor(max_workers=4) as pool:
            refs = list(pool.map(register, range(8)))
        data = json.loads((self.work/'video_evidence.json').read_text())
        self.assertEqual(set(data['inspections']), set(refs))

    def test_export_survives_workspace_cleanup(self):
        result = self.record([self.inspect()])
        self.ledger.record('clip.mp4', action='review', conclusion='A passes B.',
                           evidence_ids=[result['entry_id']])
        trace = self.root/'trace'
        trace.mkdir()
        summary = preserve_evidence(self.work, trace)
        self.assertEqual(summary['entry_count'], 1)
        self.assertEqual(summary['last_review_revision'], summary['revision'])
        shutil.rmtree(self.work)
        data = json.loads((trace/'video_evidence.json').read_text())
        for inspection in data['inspections'].values():
            self.assertEqual((trace/inspection['image_path']).read_bytes(), self.jpeg)


if __name__ == '__main__':
    unittest.main()
