"""Offline regression tests. Mock API responses test protocol, not model accuracy."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from evidence_repair import run_repair_loop
from logic_review import (SYSTEM, apply_review, build_packet, candidate_text, focused_feedback,
                          make_request, question_from_prompt, review_candidate, risk_flags, validate_review)
from sam3_stage import file_sha256

BAD = ('The object is already rising at frame 3 and is not detected at frames 1–2, '
       'so the strike that launched the first arc lies before the clip and is not counted.')
QUOTE = 'the strike that launched the first arc lies before the clip and is not counted'


def finding():
    return dict(category='boundary_timing', premise_quote=QUOTE, entry_ids=['E1'], inspection_ids=[],
                counterexample='The initiating contact could occur during frames 0–2, followed by rising at frame 3.',
                answer_impact='Excluding that possible in-clip contact changes the total count by one.',
                needed_check='Inspect frames 0–3 for the contact; if occluded, its timing remains unresolved.')


def verdict(status='unsupported'):
    return dict(verdict=status, rationale='Frame 3 does not establish timing relative to frame 0.' if status=='unsupported'
                else 'The supplied observations support this inference.', findings=[finding()] if status=='unsupported' else [])


def gate(answer='3'):
    return dict(status='accepted_with_uncertainty', answer=answer, support_errors=[], hard_errors=[],
                issues=[], recovery_requested=False, evidence_rating='partial')


def result(status='unsupported', mode='enforce'):
    return dict(status='complete', mode=mode, review=verdict(status), usage={'input_tokens': 20, 'output_tokens': 10})


class LogicReviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name) / 'work'; self.work.mkdir()
        self.trace = Path(self.tmp.name) / 'trace'; self.trace.mkdir()
        (self.work/'clip.mp4').write_bytes(b'source')
        self.digest = file_sha256(self.work/'clip.mp4')
        image = self.work/'evidence.png'
        Image.new('RGB', (20, 20), 'blue').save(image)
        self.data = dict(entries={'E1': dict(source_sha256=self.digest, video_path='clip.mp4',
            observation='An object rises at frame 3; earlier detections are missing.', interpretation=BAD,
            start_frame=0, end_frame=3, assessment='uncertain', uncertainty='Opening contact not observed.',
            inspection_ids=['I1'], uninspected_frame_ranges=[[0,2]], gold='NEVER_SEND_GOLD')},
            inspections={'I1': dict(source_sha256=self.digest, tool='video_frames',
            image_path='evidence.png', image_sha256=file_sha256(image),
            frames=[dict(frame_index=3, seconds=.12, roi=None)])},
            reviews=[dict(source_sha256=self.digest, evidence_ids=['E1'], conclusion=BAD,
            answer='3', answer_support=dict(kind='inference', derivation=BAD, unresolved_entry_ids=[],
            gold='NEVER_SEND_GOLD'), claim_reviews=[], gold='NEVER_SEND_GOLD')], gold='NEVER_SEND_GOLD')
        self.save()

    def save(self):
        (self.work/'video_evidence.json').write_text(json.dumps(self.data))

    def packet(self, **kwargs):
        return build_packet(self.work, self.digest, 'How many contacts?', gate(), **kwargs)

    def test_exact_boundary_flaw_gets_specific_counterexample_not_preferred_answer(self):
        packet = self.packet()
        self.assertIn('boundary_timing', packet['rule_flags'])
        self.assertIn('missing_detection', packet['rule_flags'])
        validate_review(verdict(), packet)
        rejected = apply_review(gate(), result())
        self.assertEqual(rejected['status'], 'accepted_with_uncertainty')
        self.assertEqual(rejected['evidence_rating'], 'unsupported')
        feedback = focused_feedback(rejected, 90)
        self.assertIn('frames 0–2', feedback)
        self.assertIn('Keep your answer', feedback)
        self.assertNotIn('ANSWER: 4', feedback)
        self.assertNotIn('Compare the plausible answers', feedback)

    def test_valid_inferences_can_pass_despite_rule_flags(self):
        examples = [
            'A hit is visible at frame 1; the object is already rising at frame 3. '
            'The hit is not before the clip and is counted.',
            'Although the object is occluded between frames, its identity at both endpoints is established '
            'and its final source position is left of its initial position. The net displacement is leftward.',
            'Separate completed actions are visible. Trajectory reversals alone would not establish '
            'another action; the count uses the observed completed actions.'
        ]
        for text in examples:
            with self.subTest(text=text):
                packet = self.packet(); packet['conclusion'] = text; packet['answer_support']['derivation'] = text
                packet['entries'][0]['interpretation'] = text
                self.assertTrue(risk_flags(text))
                validate_review(verdict('no_issue_found'), packet)
                self.assertEqual(apply_review(gate(), result('no_issue_found'))['status'], 'accepted_with_uncertainty')
        self.assertIn('visible boundary event', SYSTEM)
        self.assertIn('Unseen intermediate', SYSTEM)

    def test_rules_cover_missing_detection_motion_features_and_correlated_tracks(self):
        self.assertIn('missing_detection', risk_flags('No detections, therefore no contact.'))
        for claim in ('Trajectory turns imply completed assembly actions.',
                      'Each velocity reversal proves a transfer event.',
                      'Region crossings determine the action count.'):
            self.assertIn('event_count', risk_flags(claim))
        self.assertIn('boundary_timing', risk_flags('The first observation is outside the clip.'))
        self.assertNotIn('event_count', risk_flags('Velocity reversal is visible.'))
        self.assertNotIn('four arcs', SYSTEM.lower())
        self.assertNotIn('player contacts', SYSTEM.lower())
        self.assertIn('identity', risk_flags('Independent trackers agree on the same object.'))

    def test_no_gold_or_previous_answers_and_question_extraction(self):
        packet = self.packet()
        self.assertNotIn('NEVER_SEND_GOLD', json.dumps(packet))
        self.assertNotIn('previous_answer', packet)
        prompt = ('Video clip.mp4\n\nWatch it and answer this question:\n\nWhich?\n\n(A) left\n(B) right'
                  '\n\nAnswer with the letter of the correct option.\n\nINSTRUCTIONS')
        self.assertEqual(question_from_prompt(prompt), 'Which?\n\n(A) left\n(B) right')
        request = make_request(packet, self.work, 'deepseek-flash')
        self.assertNotIn('tools', request)
        images = [b for b in request['messages'][0]['content'] if b['type']=='image']
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0]['source']['media_type'], 'image/png')

    def test_image_hash_mismatch_or_foreign_source_is_rejected(self):
        self.data['inspections']['I1']['source_sha256'] = 'wrong'; self.save()
        with self.assertRaisesRegex(ValueError, 'source mismatch'): self.packet()
        self.data['inspections']['I1']['source_sha256'] = self.digest; self.save()
        (self.work/'evidence.png').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'image changed'): self.packet()

    def test_image_budget_retains_ends_and_reports_omissions(self):
        for n in range(2,21):
            item = copy.deepcopy(self.data['inspections']['I1'])
            item['frames'][0]['frame_index'] = n
            self.data['inspections'][f'I{n}'] = item
            self.data['entries']['E1']['inspection_ids'].append(f'I{n}')
        self.save()
        packet = self.packet(max_images=4)
        self.assertEqual(len(packet['inspections']), 4)
        self.assertEqual(packet['omitted_inspection_count'], 16)
        self.assertEqual(packet['inspections'][-1]['frames'][0]['frame_index'], 20)

    def test_invalid_reviews_cannot_silently_pass(self):
        for change in (dict(verdict='unsupported', findings=[]), dict(verdict='no_issue_found', findings=[finding()]),
                       dict(verdict='unknown'), dict(rationale='')):
            bad = dict(verdict(), **change)
            with self.subTest(change=change), self.assertRaises(ValueError): validate_review(bad, self.packet())
        for key, value in [('premise_quote','fabricated quote'), ('entry_ids',['unknown']),
                           ('inspection_ids',['unattached']), ('counterexample','')]:
            bad = verdict(); bad['findings'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): validate_review(bad,self.packet())

    def call(self, env=None, **kwargs):
        return review_candidate(self.work,self.digest,'How many contacts?',gate(),self.trace,0,
            env or dict(VR_LOGIC_REVIEW='enforce',DEEPSEEK_API_KEY='test-placeholder'),
            kwargs.get('deadline',time.monotonic()+30))

    def test_mock_api_result_records_usage_and_bounded_timeout(self):
        response = dict(stop_reason='end_turn',model='deepseek-flash',usage={'input_tokens':123},
                        content=[dict(type='text',text=json.dumps(verdict()))])
        with patch('subprocess.run', return_value=Mock(returncode=0,stdout=json.dumps(response))) as run:
            reviewed = self.call()
        self.assertEqual(reviewed['status'],'complete')
        self.assertEqual(reviewed['usage']['input_tokens'],123)
        self.assertLessEqual(run.call_args.kwargs['timeout'],30)
        self.assertIn('--api-worker',run.call_args.args[0])
        self.assertNotIn('test-placeholder',(self.trace/'logic_review_00.request.json').read_text())
        self.assertTrue((self.trace/'logic_review_00.response.json').is_file())

    def test_disabled_and_structural_failures_never_call_api(self):
        with patch('subprocess.run',side_effect=AssertionError('No API call')):
            self.assertEqual(self.call(env={'VR_LOGIC_REVIEW':'off'})['status'],'disabled')
            check=gate();check['status']='needs_repair';check['hard_errors']=['Image changed']
            r=review_candidate(self.work,self.digest,'Q',check,self.trace,0,{'VR_LOGIC_REVIEW':'enforce'},time.monotonic()+30)
            self.assertEqual(r['status'],'skipped')

    def test_changed_review_artifact_is_blocking(self):
        (self.work/'evidence.png').write_bytes(b'tampered')
        with patch('subprocess.run', side_effect=AssertionError('No API call')):
            reviewed = self.call()
        self.assertEqual(reviewed['error_kind'], 'invalid_evidence')
        applied = apply_review(gate(), reviewed)
        self.assertEqual(applied['status'], 'needs_repair')
        self.assertEqual(applied['evidence_rating'], 'invalid')
        self.assertTrue(applied['hard_errors'])
        shadow = apply_review(gate(), dict(reviewed, mode='shadow'))
        self.assertEqual(shadow['status'], 'needs_repair')

    def test_no_derivation_is_skipped_without_calling_api(self):
        check = dict(gate(), review_ready=False)
        with patch('subprocess.run', side_effect=AssertionError('No API call')):
            reviewed = review_candidate(self.work, self.digest, 'Q', check, self.trace, 0,
                {'VR_LOGIC_REVIEW': 'enforce'}, time.monotonic()+30)
        self.assertEqual(reviewed['reason'], 'no_candidate_derivation')

    def test_missing_key_deadline_malformed_and_truncated_responses_are_errors(self):
        self.assertEqual(self.call(env={'VR_LOGIC_REVIEW':'enforce'})['status'],'error')
        self.assertEqual(self.call(deadline=time.monotonic()-1)['status'],'error')
        for output in ('not json',json.dumps(dict(stop_reason='max_tokens',content=[])),
                       json.dumps(dict(stop_reason='end_turn',content=[dict(type='text',text='{}')]))):
            with patch('subprocess.run',return_value=Mock(returncode=0,stdout=output)):
                self.assertEqual(self.call()['status'],'error')
        with patch('subprocess.run',side_effect=subprocess.TimeoutExpired('worker',1)):
            self.assertEqual(self.call()['status'],'error')

    def test_shadow_does_not_change_gate_and_inconclusive_is_not_certified(self):
        self.assertEqual(apply_review(gate(),result(mode='shadow'))['status'],'accepted_with_uncertainty')
        self.assertEqual(apply_review(gate(),result('inconclusive'))['status'],'accepted_with_uncertainty')

    def loop(self, reviews, answers=('3',), limit=1):
        calls=[]
        def factory(command, **kwargs):
            calls.append(command)
            answer=answers[min(len(calls)-1,len(answers)-1)]
            return Mock(returncode=0,communicate=lambda: ('ANSWER: '+answer,None))
        def structural(work,digest,raw,context):
            return gate(raw.split(': ')[-1])
        with patch('evidence_repair.subprocess.Popen',side_effect=factory), patch('evidence_repair.threading.Timer'), \
             patch('evidence_repair.check_evidence',side_effect=structural), \
             patch('logic_review.review_candidate',side_effect=reviews):
            raw, meta=run_repair_loop(['dsh'],'Question',self.work,self.trace,{'VR_LOGIC_REVIEW':'enforce'},
                                     30,'clip.mp4',lambda _: '/cache/root/session.json',Mock(),limit)
        return calls,raw,meta

    def test_specific_feedback_can_retain_same_answer_with_new_support(self):
        calls,raw,meta=self.loop([result(),result('no_issue_found')])
        self.assertIn('frames 0–2',calls[1][-1])
        self.assertEqual(calls[1][-3:-1],['--session-id','root'])
        self.assertEqual(meta['initial_prediction'],'3')
        self.assertEqual(meta['reviewed_prediction'],'3')
        self.assertFalse(meta['answer_changed_during_review'])
        self.assertEqual(meta['evidence_gate']['status'],'accepted_with_uncertainty')

    def test_rejected_revision_preserves_both_candidates_without_restoring_first(self):
        _,raw,meta=self.loop([result(),result()],answers=('4','3'))
        self.assertEqual(raw,'ANSWER: 3')
        self.assertEqual(meta['initial_prediction'],'4')
        self.assertEqual(meta['reviewed_prediction'],'3')
        self.assertTrue(meta['answer_changed_during_review'])
        self.assertEqual(meta['evidence_gate']['status'],'accepted_with_uncertainty')
        self.assertEqual(meta['evidence_gate']['evidence_rating'],'unsupported')
        self.assertEqual(meta['logic_review_usage']['input_tokens'],40)

    def test_inconclusive_reviewer_does_not_force_reconsideration(self):
        calls,_,meta=self.loop([result('inconclusive')])
        self.assertEqual(len(calls),1)
        self.assertEqual(meta['evidence_gate']['reason'],'logic_review_inconclusive')
        self.assertEqual(meta['evidence_gate']['status'],'accepted_with_uncertainty')
        self.assertEqual(meta['initial_prediction'],'3')

    def test_api_error_stops_without_pointless_agent_repair(self):
        calls,_,meta=self.loop([dict(status='error',mode='enforce',error='timeout')])
        self.assertEqual(len(calls),1)
        self.assertEqual(meta['evidence_gate']['reason'],'logic_review_unavailable')
        self.assertEqual(meta['evidence_gate']['status'],'accepted_with_uncertainty')
        self.assertEqual(meta['initial_prediction'],'3')


if __name__ == '__main__':
    unittest.main()
