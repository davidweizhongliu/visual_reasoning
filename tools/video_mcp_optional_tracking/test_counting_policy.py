"""Offline count declaration/packet tests; no model calls or reference answers."""
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from counting_policy import validate_count_summary
from video_evidence import EvidenceLedger
from sam3_stage import file_sha256
from evidence_repair import check_evidence


def summary(included=1, total=2):
    return dict(included_count=included, estimated_total=total,
        counting_rule='Count distinct completed actions within the clip, not pickups.',
        omission_review='The end of the second action is occluded; surrounding states support completion.',
        exclusion_review='An occluded completion remains unresolved rather than excluded as absent.',
        duplication_review='Before/after states distinguish the two candidate actions.',
        estimate_reason='The hidden transition probably completed; preserve uncertainty in its contribution.')


class Inspector:
    def __init__(self, workspace): self.workspace = workspace
    def _load(self, path):
        return dict(path=str(self.workspace/path), frame_count=6, width=20, height=20,
                    elapsed=[0, .04, .08, .12, .16, .20])


class CountPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name); (self.work/'clip.mp4').write_bytes(b'source')
        self.ledger = EvidenceLedger(Inspector(self.work)); self.digest = file_sha256(self.work/'clip.mp4')
        output = io.BytesIO(); Image.new('RGB', (20, 20), 'blue').save(output, 'JPEG')
        meta = dict(frames=[dict(frame_index=i, seconds=i*.04, roi=None) for i in range(3)])
        ref = self.ledger.register('clip.mp4', 'video_frames', meta, output.getvalue())['inspection_id']
        self.eid = self.ledger.record('clip.mp4', action='record', start_frame=0, end_frame=2,
            observation='One completed action and a second candidate beginning before occlusion.',
            inspection_ids=[ref], assessment='supported')['entry_id']

    def review(self, count=None, answer='2', kind='estimate'):
        support = dict(kind=kind, derivation='Infer the requested total from the observed transitions.',
                       unresolved_entry_ids=[self.eid])
        if count is not None: support['count_summary'] = count
        self.ledger.record('clip.mp4', action='review', evidence_ids=[self.eid], answer=answer,
            conclusion='The total is estimated; the second completion remains unresolved.',
            answer_support=support, decision_entry_ids=[])

    def test_estimate_roundtrip_preserves_subtotal_and_uncertainty(self):
        self.review(summary())
        data=json.loads((self.work/'video_evidence.json').read_text())
        support=data['reviews'][-1]['answer_support']
        self.assertEqual(support['count_summary'], summary())
        self.assertEqual(support['unresolved_entry_ids'], [self.eid])
        self.assertEqual(support['kind'], 'estimate')

    def test_total_equal_to_subtotal_is_allowed_with_explanation(self):
        s=summary(1,1); s['estimate_reason']='The ambiguous second motion most likely did not complete.'
        self.review(s, answer='1')

    def test_missing_candidates_do_not_create_artificial_upper_bound(self):
        self.review(summary(1,4), answer='4')

    def test_inconsistent_answer_rejected_without_mutating_review(self):
        with self.assertRaisesRegex(ValueError, 'must match the answer'):
            self.review(summary(), answer='1')
        self.assertEqual(json.loads((self.work/'video_evidence.json').read_text())['reviews'], [])

    def test_estimate_cannot_be_relabelled_as_verified_inference(self):
        with self.assertRaisesRegex(ValueError, 'kind=estimate'):
            self.review(summary(), kind='inference')

    def test_invalid_summaries(self):
        bad=[]
        for key,value in [('included_count',True),('estimated_total',1.5),('estimated_total',-1),
                          ('omission_review',''),('exclusion_review',None),('estimated_total',0)]:
            s=summary();s[key]=value;bad.append(s)
        s=summary();s.pop('duplication_review');bad.append(s)
        s=summary();s['gold']='must not pass through';bad.append(s)
        for s in bad:
            with self.subTest(s=s), self.assertRaises(ValueError):validate_count_summary(s)

    def test_legacy_review_is_compatible(self):
        self.review()
        self.assertNotIn('count_summary', json.loads((self.work/'video_evidence.json').read_text())['reviews'][-1]['answer_support'])

    def test_critic_receives_summary_and_can_quote_omission_claim(self):
        if Path(__file__).parent.name == 'video_mcp_v2':
            from review_base import build_packet, candidate_text
        else:
            from logic_review import build_packet, candidate_text
        self.review(summary())
        packet=build_packet(self.work,self.digest,'How many completed actions?',
            dict(answer='2',evidence_rating='unsupported',support_errors=[]))
        self.assertEqual(packet['answer_support']['count_summary'],summary())
        self.assertIn(summary()['omission_review'],candidate_text(packet))

    def test_estimate_label_alone_does_not_request_a_repair(self):
        self.review(summary(1,1), answer='1')
        data=json.loads((self.work/'video_evidence.json').read_text())
        data['reviews'][-1]['answer_support']['unresolved_entry_ids']=[]
        (self.work/'video_evidence.json').write_text(json.dumps(data))
        check=check_evidence(self.work,self.digest,'ANSWER: 1')
        self.assertEqual(check['status'],'accepted_with_uncertainty')
        self.assertEqual(check['evidence_rating'],'unsupported')
        self.assertFalse(check['recovery_requested'])
        self.assertFalse(check['support_errors'])

    def test_audited_estimate_does_not_waive_unresolved_premise(self):
        self.review(summary())
        check=check_evidence(self.work,self.digest,'ANSWER: 2')
        self.assertTrue(check['recovery_requested'])
        self.assertTrue(any('Necessary premises remain unresolved' in e for e in check['support_errors']))

    def test_count_summary_tampering_detected_by_provenance_check(self):
        self.review(summary())
        data=json.loads((self.work/'video_evidence.json').read_text())
        data['reviews'][-1]['answer_support']['count_summary']['estimated_total']=3
        (self.work/'video_evidence.json').write_text(json.dumps(data))
        check=check_evidence(self.work,self.digest,'ANSWER: 2')
        self.assertEqual(check['evidence_rating'],'invalid')


if __name__ == '__main__': unittest.main()
