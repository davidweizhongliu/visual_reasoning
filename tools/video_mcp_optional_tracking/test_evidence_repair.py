"""Mechanical final-answer gates and same-session repair without API/GPU calls."""
import io
import ast
import os
import shutil
import threading
import time
import uuid
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import test_video_evidence as fixtures
from evidence_repair import ANSWER_LINE, check_evidence, repair_prompt, run_repair_loop
from sam3_stage import file_sha256


class RepairTest(unittest.TestCase):
    inspect = fixtures.EvidenceTest.inspect
    record = fixtures.EvidenceTest.record

    def setUp(self):
        fixtures.EvidenceTest.setUp(self)
        self.digest = file_sha256(self.work/'clip.mp4')
        self.trace = self.root/'trace'
        self.trace.mkdir()

    def answer_basis(self):
        return dict(kind='inference', derivation='Before/after source positions establish leftward motion; '
                    'the unobserved intermediate path is not needed to determine direction.',
                    unresolved_entry_ids=[])

    def premise_reviews(self):
        data = json.loads((self.work/'video_evidence.json').read_text())
        return [dict(entry_id=key, alternative='The intermediate path may differ.',
                     check='Compare the cited source positions before and after.',
                     inspection_ids=e['inspection_ids'],
                     finding='The path is uncertain but the before/after direction is established.')
                for key, e in data['entries'].items() if e['source_sha256'] == self.digest]

    def fresh_inspect(self):
        self.image_number = getattr(self, 'image_number', 0) + 1
        output = io.BytesIO()
        Image.new('RGB', (20, 20), (self.image_number * 10, 50, 100)).save(output, 'PNG')
        self.jpeg = output.getvalue()
        return self.inspect()

    def claim_checks(self, ref):
        data = json.loads((self.work/'video_evidence.json').read_text())
        return [dict(entry_id=key, alternative='Apparent movement could be tracker drift.',
                     check='Compare clean consecutive frames with scene context.',
                     inspection_ids=[ref], finding='The source observations support the recorded assessment.')
                for key, e in data['entries'].items() if e['source_sha256'] == self.digest]

    def supported(self):
        ref = self.fresh_inspect()
        result = self.record([ref], entry_id=getattr(self, 'claim_id', None),
                             resolution_note='Fresh source context establishes the movement.')
        self.claim_id = result['entry_id']
        self.ledger.record('clip.mp4', action='review', conclusion='The observed object moves left.',
                           evidence_ids=[result['entry_id']], answer='left', claim_reviews=self.claim_checks(ref),
                           conclusion_update='Source context now establishes leftward movement despite the earlier ambiguity.', answer_support=self.answer_basis())
        return result['entry_id']

    def test_gate_missing_review_uncertainty_answer_mismatch_and_stale_revision(self):
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: left')['status'], 'accepted_with_uncertainty')
        entry_id = self.supported()
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: left')['status'], 'accepted')
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: right')['status'], 'needs_repair')
        other = self.record([self.inspect()], observation='An ambiguous second object is visible.',
                            assessment='uncertain', uncertainty='Identity unclear.',
                            next_check='Inspect nearby frames with more context.')
        self.ledger.record('clip.mp4', action='review', conclusion='Moves left.', answer='left',
                           evidence_ids=[entry_id], answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['status'], 'accepted_with_uncertainty')
        self.assertEqual(check['targets'][0]['entry_id'], other['entry_id'])
        self.record(other['entries'][-1]['inspection_ids'], entry_id=other['entry_id'],
                    observation='An ambiguous second object is visible.', assessment='uncertain',
                    uncertainty='Identity unclear.', affects_answer=False,
                    relevance_explanation='This separate object is outside the subject of the question.')
        self.assertIn('stale', ' '.join(check_evidence(self.work,self.digest,'ANSWER: left')['support_errors']))
        self.ledger.record('clip.mp4', action='review', conclusion='Moves left.', answer='left',
                           evidence_ids=[entry_id], answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: left')['status'], 'accepted')

    def test_reinterpretation_can_reuse_images_but_requires_explanation(self):
        ref = self.inspect()
        uncertain = self.record([ref], assessment='uncertain', uncertainty='Identity not established.')
        with self.assertRaisesRegex(ValueError, 'resolution_note'):
            self.record([ref], entry_id=uncertain['entry_id'])
        revised = self.record([ref], entry_id=uncertain['entry_id'],
                              resolution_note='Re-examination of actor context supports this interpretation.')
        self.assertEqual(revised['entries'][0]['assessment'], 'supported')

    def test_insufficient_outcome_is_explicit_and_not_numeric(self):
        self.ledger.record('clip.mp4', action='review', outcome='insufficient_evidence',
                           conclusion='The necessary object is occluded.', answer_support=self.answer_basis())
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: 6')['status'], 'needs_repair')
        self.assertEqual(check_evidence(self.work,self.digest,'ANSWER: INSUFFICIENT_EVIDENCE')['status'],
                         'insufficient_evidence')

    def abstain(self):
        ref = self.fresh_inspect()
        result = self.record([ref], entry_id=getattr(self, 'claim_id', None),
                             assessment='uncertain', uncertainty='Identity remains unresolved.')
        self.claim_id = result['entry_id']
        claims = self.claim_checks(ref)
        for claim in claims:
            claim['finding'] = 'The fresh context still does not distinguish the alternatives.'
        self.ledger.record('clip.mp4', action='review', outcome='insufficient_evidence',
                           conclusion='Identity is unresolved in the inspected crop.', claim_reviews=claims, answer_support=self.answer_basis())
        return 'ANSWER: INSUFFICIENT_EVIDENCE'

    def test_abstention_recovers_in_same_session_with_remaining_deadline(self):
        calls, delays, now = [], [], [0.]
        def factory(cmd, **kwargs):
            calls.append(cmd)
            def communicate():
                now[0] += 3
                if len(calls) == 1:
                    return self.abstain(), None
                self.supported()
                return 'ANSWER: left', None
            return Mock(returncode=0, communicate=communicate)
        def timer(delay, *args, **kwargs):
            delays.append(delay)
            return Mock()
        with patch('evidence_repair.time.monotonic', side_effect=lambda: now[0]), patch(
                'evidence_repair.threading.Timer', side_effect=timer):
            raw, meta = self.run_loop(factory)
        self.assertEqual(raw, 'ANSWER: left')
        self.assertEqual(meta['evidence_gate']['status'], 'accepted')
        self.assertEqual(meta['evidence_repair_count'], 1)
        self.assertEqual(calls[1][-3:-1], ['--session-id', 'session-root'])
        self.assertEqual(delays, [10., 7.])
        feedback = calls[1][-1]
        for phrase in ['focused evidence review', 'Identity is unresolved',
                       'full-frame', 'previously excluded', 'source-frame coordinates']:
            self.assertIn(phrase, feedback)
        self.assertNotIn('volleyball', feedback)
        self.assertEqual((self.trace/'attempt_00.stdout.txt').read_text(),
                         'ANSWER: INSUFFICIENT_EVIDENCE')
        audit = json.loads((self.trace/'evidence_repairs.json').read_text())
        self.assertEqual(len(audit['attempts']), 2)
        self.assertEqual(audit['attempts'][0]['check']['status'], 'insufficient_evidence')
        self.assertEqual(audit['outcome']['status'], 'accepted')

    def test_repeated_abstention_exhausts_shared_followup_limit(self):
        for limit in [0, 3]:
            with self.subTest(limit=limit):
                factory = Mock(side_effect=lambda *a, **k: Mock(
                    returncode=0, communicate=lambda: (self.abstain(), None)))
                with patch('evidence_repair.threading.Timer'):
                    raw, meta = self.run_loop(factory, max_repairs=limit)
                self.assertEqual(factory.call_count, limit+1)
                self.assertEqual(meta['evidence_repair_count'], limit)
                self.assertEqual(meta['evidence_gate']['status'], 'insufficient_evidence')
                self.assertEqual(meta['evidence_gate']['reason'], 'repair_limit_reached')
                self.assertEqual(raw, 'ANSWER: INSUFFICIENT_EVIDENCE')

    def test_abstention_cannot_extend_deadline_or_start_fresh_session(self):
        now = [0.]
        def communicate():
            now[0] = 11.
            return self.abstain(), None
        factory = Mock(return_value=Mock(returncode=0, communicate=communicate))
        with patch('evidence_repair.time.monotonic', side_effect=lambda: now[0]), patch(
                'evidence_repair.threading.Timer'):
            _, meta = self.run_loop(factory)
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(meta['evidence_gate']['reason'], 'shared_deadline_exhausted')
        factory = Mock(side_effect=lambda *a, **k: Mock(
            returncode=0, communicate=lambda: (self.abstain(), None)))
        with patch('evidence_repair.threading.Timer'):
            _, meta = self.run_loop(factory, finder=lambda _: None)
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(meta['evidence_gate']['reason'], 'session_resume_unavailable')

    def test_pending_jobs_prevent_formally_valid_abstention(self):
        raw = self.abstain()
        (self.work/'sam3_requests.json').write_text(json.dumps(dict(requests=[dict(
            request_id='pending', status='queued', parameters=dict(prompts=['object']))])))
        check = check_evidence(self.work, self.digest, raw)
        self.assertEqual(check['status'], 'needs_repair')
        factory = Mock(return_value=Mock(returncode=0, communicate=lambda: (raw, None)))
        with patch('evidence_repair.threading.Timer'):
            _, meta = self.run_loop(factory, max_repairs=0)
        self.assertEqual(meta['evidence_gate']['status'], 'unresolved')

    def test_supported_answer_stops_without_recovery(self):
        self.supported()
        factory = Mock(return_value=Mock(returncode=0, communicate=lambda: ('ANSWER: left', None)))
        with patch('evidence_repair.threading.Timer'):
            _, meta = self.run_loop(factory)
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(meta['evidence_gate']['status'], 'accepted')

    def test_recovery_focus_is_decisive_and_background_reviews_are_optional(self):
        supported = self.supported()
        rejected = self.record([self.inspect()], observation='A background candidate is rejected.',
                               assessment='rejected')['entry_id']
        uncertain = self.record([self.inspect()], observation='A decisive movement is partly occluded.',
                                assessment='uncertain', uncertainty='Two possible trajectories.')['entry_id']
        self.ledger.record('clip.mp4', action='review', conclusion='Left fits the before/after observations.',
                           answer='left', evidence_ids=[supported, uncertain], decision_entry_ids=[uncertain], answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        first = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual([c['entry_id'] for c in first['claims']], [uncertain])
        self.assertEqual(first['status'], 'accepted_with_uncertainty')
        self.assertTrue(first['recovery_requested'])
        self.assertNotIn(rejected, str(first['claims']))
        # No mandatory review of the opening/background claims or new-image quota.
        self.ledger.record('clip.mp4', action='review', conclusion='Same evidence favors left; limitation remains.',
                           answer='left', evidence_ids=[supported, uncertain], decision_entry_ids=[], answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        final = check_evidence(self.work, self.digest, 'ANSWER: left', first['claim_review_snapshot'])
        self.assertEqual(final['status'], 'accepted_with_uncertainty')
        self.assertEqual(final['evidence_rating'], 'partial')
        self.assertFalse(final['recovery_requested'])
        self.assertFalse(final['hard_errors'])
        with self.assertRaises(ValueError):
            self.ledger.record('clip.mp4', action='review', decision_entry_ids=['unknown'], answer_support=self.answer_basis())

    def test_claim_review_rejects_invalid_references_and_missing_fields(self):
        self.supported()
        ref = self.fresh_inspect()
        good = self.claim_checks(ref)[0]
        invalid = [dict(good, alternative=''), dict(good, check=''), dict(good, finding=''),
                   dict(good, entry_id='unknown'), dict(good, inspection_ids=[]),
                   dict(good, inspection_ids=[self.inspect(video='other.mp4')]),
                   dict(good, inspection_ids=[self.inspect((5,))])]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.ledger.record('clip.mp4', action='review', outcome='insufficient_evidence',
                                   conclusion='Still unknown.', claim_reviews=[item], answer_support=self.answer_basis())
        with self.assertRaises(ValueError):
            self.ledger.record('clip.mp4', action='review', outcome='insufficient_evidence',
                               conclusion='Still unknown.', claim_reviews=[good, good], answer_support=self.answer_basis())

    def test_optional_claim_reviews_still_require_intact_provenance(self):
        self.supported()
        data = json.loads((self.work/'video_evidence.json').read_text())
        iid = data['reviews'][-1]['claim_reviews'][0]['inspection_ids'][0]
        (self.work/data['inspections'][iid]['image_path']).write_bytes(b'tampered')
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['status'], 'needs_repair')
        self.assertEqual(check['evidence_rating'], 'invalid')
        self.assertIn('image changed', ' '.join(check['hard_errors']))

    def test_pending_jobs_and_changed_images_block_acceptance(self):
        self.supported()
        path = self.work/'sam3_requests.json'
        path.write_text(json.dumps(dict(requests=[dict(request_id='job', status='queued',
                                                       parameters=dict(prompts=['object'],point_xy=None))])))
        check = check_evidence(self.work,self.digest,'ANSWER: left')
        self.assertEqual(check['tracking_attempts']['point'], 0)
        self.assertEqual(check['status'], 'needs_repair')
        path.unlink()
        data = json.loads((self.work/'video_evidence.json').read_text())
        next(iter(data['inspections'].values()))
        image_path = next(iter(data['inspections'].values()))['image_path']
        (self.work/image_path).write_bytes(b'changed')
        self.assertEqual(check_evidence(self.work,self.digest,'ANSWER: left')['status'], 'needs_repair')

    def test_feedback_contains_source_gaps_and_no_reference_answer(self):
        self.record([self.inspect((1,3))], assessment='uncertain', uncertainty='Missing middle frame.')
        check = check_evidence(self.work,self.digest,'ANSWER: guess')
        text = repair_prompt(check, 25)
        self.assertIn('Missing middle frame.', text)
        self.assertIn('resolution_note', text)
        self.assertIn('25 seconds', text)
        self.assertNotIn('gold', text)
        self.assertNotIn('(293', text)

    def run_loop(self, factory, max_repairs=3, timeout=10, finder=None):
        with patch('evidence_repair.subprocess.Popen', side_effect=factory):
            return run_repair_loop(['dsh','--profile','headless'], 'Original question', self.work,
                                   self.trace, {}, timeout, 'clip.mp4',
                                   finder or (lambda _: '/cache/session-root/session.v4.jsonl.zstd'),
                                   Mock(), max_repairs)

    def test_repairs_same_session_and_keeps_one_deadline(self):
        calls, delays = [], []
        now = [0.]
        def factory(cmd, **kwargs):
            calls.append((cmd,kwargs))
            def communicate():
                now[0] += 3
                if len(calls) == 2:
                    self.supported()
                    return ('ANSWER: left', None)
                return ('No final answer yet', None)
            return Mock(returncode=0, communicate=communicate)
        def timer(delay, *args, **kwargs):
            delays.append(delay)
            return Mock()
        with patch('evidence_repair.time.monotonic', side_effect=lambda: now[0]), patch(
                'evidence_repair.threading.Timer', side_effect=timer):
            raw,meta = self.run_loop(factory)
        self.assertEqual(raw, 'ANSWER: left')
        self.assertEqual(meta['evidence_gate']['status'], 'accepted')
        self.assertEqual(meta['evidence_repair_count'], 1)
        self.assertNotIn('--session-id', calls[0][0])
        self.assertIn('--session-id', calls[1][0])
        self.assertIn('session-root', calls[1][0])
        self.assertTrue(all(kw['start_new_session'] for _,kw in calls))
        self.assertEqual(delays, [10., 7.])
        self.assertTrue((self.trace/'repair_01.prompt.txt').exists())
        self.assertEqual((self.trace/'attempt_00.stdout.txt').read_text(), 'No final answer yet')
        audit = json.loads((self.trace/'evidence_repairs.json').read_text())
        self.assertEqual(len(audit['attempts']), 2)

    def test_default_keeps_uncertain_initial_answer_without_followup(self):
        entry = self.record([self.inspect()], assessment='uncertain',
                            uncertainty='The decisive frame is blurred.')['entry_id']
        self.ledger.record('clip.mp4', action='review', answer='left',
                           conclusion='Left is the best-supported direction.',
                           evidence_ids=[entry], decision_entry_ids=[entry],
                           answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        process = Mock(returncode=0, communicate=lambda: ('ANSWER: left', None))
        with patch('evidence_repair.subprocess.Popen', return_value=process) as popen, \
             patch('evidence_repair.threading.Timer'):
            raw, meta = run_repair_loop(
                ['dsh'], 'Original question', self.work, self.trace, {}, 10, 'clip.mp4',
                lambda _: '/cache/session-root/session.v4.jsonl.zstd', Mock())
        self.assertEqual(popen.call_count, 1)
        self.assertEqual(raw, 'ANSWER: left')
        self.assertEqual(meta['evidence_repair_count'], 0)
        self.assertEqual(meta['evidence_gate']['status'], 'accepted_with_uncertainty')
        self.assertEqual(meta['evidence_gate']['answer'], 'left')

    def test_exhaustion_resume_failure_and_process_failure_remain_unresolved(self):
        proc = lambda *a,**k: Mock(returncode=0,communicate=lambda: ('No final answer yet',None))
        raw,meta = self.run_loop(proc,max_repairs=0)
        self.assertEqual(raw,'No final answer yet')
        self.assertEqual(meta['evidence_gate']['reason'],'repair_limit_reached')
        _,meta = self.run_loop(proc,finder=lambda _:None)
        self.assertEqual(meta['evidence_gate']['reason'],'session_resume_unavailable')
        failed = lambda *a,**k: Mock(returncode=1,communicate=lambda: ('',None))
        _,meta = self.run_loop(failed)
        self.assertEqual(meta['evidence_gate']['reason'],'harness_process_error')
        _,meta = self.run_loop(proc,timeout=0)
        self.assertEqual(meta['evidence_gate']['reason'],'shared_deadline_exhausted')

    def test_evaluator_and_judge_do_not_resurrect_rejected_raw_answers(self):
        evaluation = Path(__file__).resolve().parents[2]/'scripts/evaluation'
        path = evaluation/'inference/agent_evaluation.py'
        fn = next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
        question = dict(video_path='clip.mp4', video_id='clip', video_source='test', source_task='test',
                        question='Which way does the object move?', answer_type='text', answer='reference')
        temporary = self.root/'sessions'
        temporary.mkdir()
        for status in ['accepted', 'accepted_with_uncertainty', 'unresolved', 'insufficient_evidence']:
            output = io.StringIO()
            runner = Mock(return_value=([], 'ANSWER: guess', dict(evidence_gate=dict(status=status))))
            namespace = dict(os=os, time=time, uuid=uuid, shutil=shutil, json=json, Path=Path,
                             AGENT='deepseek', MODEL='test', VIDEO_TOOLS=True, SAM3_WAIT_SECONDS=0,
                             DATASET=str(self.work), TMP_DIR=str(temporary), TRACE_DIR=str(self.trace),
                             SAM3_INDEX=None, WASB_INPUTS=None, trace_stem=lambda _: 'case', build_prompt=lambda *a: 'Original question',
                             add_video_tools_prompt=lambda p:p, add_staged_results_prompt=lambda p,s:p,
                             run_deepseek=runner, render_trace=lambda e,h:h, ANSWER_LINE=ANSWER_LINE,
                             INDEX={'key':0}, key=lambda _:'key', write_lock=threading.RLock(),
                             out_file=output, counter={'n':0}, pending=[question])
            exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
            with redirect_stdout(io.StringIO()):
                namespace['evaluate'](question)
            row = json.loads(output.getvalue())
            self.assertEqual(row['prediction'], 'guess' if status in {'accepted', 'accepted_with_uncertainty'} else '')
            self.assertEqual(row['raw_response'], 'ANSWER: guess')
            self.assertEqual(row['answer_uncertain'], status == 'accepted_with_uncertainty')
            self.assertEqual(runner.call_args.args[0], 'Original question')
        path = evaluation/'grading/judge.py'
        fn = next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='normalise')
        judge = Mock(side_effect=AssertionError('Must not call answer extractor'))
        namespace = dict(ask_judge=judge, lock=threading.RLock(), counter={'n':0})
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
        result = namespace['normalise'](row)
        self.assertEqual(result['prediction'], '')
        self.assertEqual(result['judge_skipped'], 'unresolved_tool_evidence')
        partial = dict(prediction='left', raw_response='Uncertainty remains. ANSWER: left',
                       evidence_rating='partial', evidence_gate=dict(status='accepted_with_uncertainty', answer='left'))
        kept = namespace['normalise'](partial)
        self.assertEqual(kept['prediction'], 'left')
        self.assertEqual(kept['judge_skipped'], 'explicit_answer_with_uncertainty')
        self.assertEqual(kept['evidence_rating'], 'partial')
        judge.assert_not_called()

    def test_changed_premise_forces_soft_reconsideration_even_with_empty_focus(self):
        ref = self.inspect()
        entry = self.record([ref], interpretation='This is the target moving left.')['entry_id']
        def review(note=''):
            self.ledger.record('clip.mp4', action='review', answer='left',
                               conclusion='Left remains my preferred answer.', evidence_ids=[entry],
                               decision_entry_ids=[], conclusion_update=note, answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        review()
        first = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.record([ref], entry_id=entry, interpretation='This may be a distractor rather than the target.',
                    assessment='uncertain', uncertainty='Identity no longer established.')
        review()
        revised = check_evidence(self.work, self.digest, 'ANSWER: left', first['claim_review_snapshot'])
        self.assertEqual(revised['status'], 'accepted_with_uncertainty')
        self.assertTrue(revised['recovery_requested'])
        detail = revised['conclusion_consistency']
        self.assertEqual(detail['status'], 'needs_reconsideration')
        self.assertFalse(detail['answer_changed'])
        self.assertEqual(detail['dependency_changes'][0]['entry_id'], entry)
        self.assertEqual(detail['dependency_changes'][0]['change'], 'revised')
        self.assertEqual(detail['dependency_changes'][0]['before']['interpretation'],
                         'This is the target moving left.')
        # Neither a new review write nor another supervisor turn hides the change.
        review()
        repeated = check_evidence(self.work, self.digest, 'ANSWER: left', revised['claim_review_snapshot'])
        self.assertEqual(repeated['conclusion_consistency']['status'], 'needs_reconsideration')
        review('The before/after source positions still favor left; the questionable identity weakens confidence.')
        explained = check_evidence(self.work, self.digest, 'ANSWER: left', repeated['claim_review_snapshot'])
        self.assertEqual(explained['conclusion_consistency']['status'], 'explained')
        self.assertFalse(explained['recovery_requested'])
        self.assertEqual(explained['evidence_rating'], 'partial')
        self.assertIn('typical pace', repair_prompt(revised, 30))
        self.assertNotIn('volleyball', repair_prompt(revised, 30))

    def test_removing_cited_premise_lowers_quality_at_retry_limit(self):
        first = self.record([self.inspect()], interpretation='Actor A establishes the direction.')['entry_id']
        second = self.record([self.inspect()], observation='Actor B moves left.',
                             interpretation='Independent support.')['entry_id']
        self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Both actors move left.',
                           evidence_ids=[first, second], decision_entry_ids=[], answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        self.record([self.inspect()], entry_id=first, assessment='rejected',
                    interpretation='Actor A was a distractor.')
        self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Left.',
                           evidence_ids=[second], decision_entry_ids=[], answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['conclusion_consistency']['dependency_changes'][0]['change'], 'removed')
        factory = Mock(return_value=Mock(returncode=0, communicate=lambda: ('ANSWER: left', None)))
        with patch('evidence_repair.threading.Timer'):
            raw, meta = self.run_loop(factory, max_repairs=1)
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(raw, 'ANSWER: left')
        self.assertEqual(meta['evidence_gate']['status'], 'accepted_with_uncertainty')
        self.assertEqual(meta['evidence_gate']['reason'], 'repair_limit_reached')
        self.assertEqual(meta['evidence_gate']['conclusion_consistency']['status'], 'needs_reconsideration')

    def test_first_review_cannot_hide_later_premise_revision(self):
        entry = self.supported()
        self.record([self.inspect()], entry_id=entry, assessment='uncertain',
                    interpretation='This may be a camera artifact.', uncertainty='Direction unclear.')
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['conclusion_consistency']['status'], 'needs_reconsideration')
        self.assertEqual(check['conclusion_consistency']['dependency_changes'][0]['entry_id'], entry)
        self.assertTrue(check['recovery_requested'])

    def test_changed_answer_without_changed_evidence_needs_rederivation(self):
        entry = self.supported()
        self.ledger.record('clip.mp4', action='review', answer='right', conclusion='Right instead.',
                           evidence_ids=[entry], decision_entry_ids=[], answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        check = check_evidence(self.work, self.digest, 'ANSWER: right')
        self.assertTrue(check['conclusion_consistency']['answer_changed'])
        self.assertFalse(check['conclusion_consistency']['dependency_changes'])
        self.assertTrue(check['recovery_requested'])

    def test_historical_review_basis_is_reconstructed_and_background_changes_do_not_trigger(self):
        entry = self.supported()
        data = json.loads((self.work/'video_evidence.json').read_text())
        for review in data['reviews']:
            review.pop('evidence_snapshot', None)
            review.pop('review_id', None)
        (self.work/'video_evidence.json').write_text(json.dumps(data))
        background = self.record([self.inspect()], observation='An unrelated background actor stands still.')['entry_id']
        self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Left.',
                           evidence_ids=[entry], decision_entry_ids=[], answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        self.assertFalse(check_evidence(self.work, self.digest, 'ANSWER: left')['recovery_requested'])
        self.record([self.inspect()], entry_id=entry, interpretation='Direction may be a camera artifact.',
                    assessment='uncertain', uncertainty='Relative motion unclear.')
        self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Left.',
                           evidence_ids=[entry], decision_entry_ids=[], answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual([c['entry_id'] for c in check['conclusion_consistency']['dependency_changes']], [entry])
        self.assertNotIn(background, str(check['conclusion_consistency']))

    def test_partial_answer_survives_retry_limit_with_quality_metadata(self):
        for limit in [0, 1]:
            with self.subTest(limit=limit):
                ref = self.inspect((1, 3))
                entry = self.record([ref], assessment='uncertain', uncertainty='Partly occluded.')['entry_id']
                self.ledger.record('clip.mp4', action='review', conclusion='Before/after positions favor left.',
                                   answer='left', evidence_ids=[entry], decision_entry_ids=[entry],
                                   conclusion_update='This independent before/after observation supports the same direction.', answer_support=self.answer_basis(), claim_reviews=self.premise_reviews())
                proc = Mock(return_value=Mock(returncode=0, communicate=lambda: ('ANSWER: left', None)))
                with patch('evidence_repair.threading.Timer'):
                    raw, meta = self.run_loop(proc, max_repairs=limit)
                self.assertEqual(proc.call_count, limit+1)
                self.assertEqual(raw, 'ANSWER: left')
                self.assertEqual(meta['evidence_gate']['status'], 'accepted_with_uncertainty')
                self.assertEqual(meta['evidence_gate']['evidence_rating'], 'partial')

    def test_estimates_remain_scoreable_but_unsupported_at_retry_limit(self):
        entry = self.record([self.inspect()])['entry_id']
        self.ledger.record('clip.mp4', action='review', answer='left',
                           conclusion='Typical activity would suggest left.', evidence_ids=[entry],
                           decision_entry_ids=[], answer_support=dict(kind='estimate',
                           derivation='This is a plausible guess based on expected activity.', unresolved_entry_ids=[]))
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['status'], 'accepted_with_uncertainty')
        self.assertTrue(check['recovery_requested'])
        self.assertFalse(check['hard_errors'])
        proc = Mock(return_value=Mock(returncode=0, communicate=lambda: ('ANSWER: left', None)))
        with patch('evidence_repair.threading.Timer'):
            raw, meta = self.run_loop(proc, max_repairs=1)
        self.assertEqual(proc.call_count, 2)
        self.assertEqual(raw, 'ANSWER: left')  # Preserve the best answer for scoring, with its limitations.
        self.assertEqual(meta['evidence_gate']['status'], 'accepted_with_uncertainty')
        self.assertIn('estimate', ' '.join(meta['evidence_gate']['support_errors']))
        self.assertEqual(meta['evidence_gate']['evidence_rating'], 'unsupported')

    def test_legacy_review_requires_explicit_answer_support(self):
        entry = self.record([self.inspect()])['entry_id']
        self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Left.', evidence_ids=[entry])
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['status'], 'accepted_with_uncertainty')
        self.assertIn('answer_support', ' '.join(check['support_errors']))
        self.assertFalse(check['hard_errors'])

    def test_empty_focus_cannot_waive_unresolved_necessary_premise(self):
        entry = self.record([self.inspect()], assessment='uncertain', uncertainty='Target identity unresolved.')['entry_id']
        basis = self.answer_basis()
        basis['unresolved_entry_ids'] = [entry]
        self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Left if this is the target.',
                           evidence_ids=[entry], decision_entry_ids=[], answer_support=basis,
                           claim_reviews=self.premise_reviews())
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['status'], 'accepted_with_uncertainty')
        self.assertTrue(check['recovery_requested'])
        self.assertIn(entry, ' '.join(check['support_errors']))

    def test_uncertainty_requires_premise_review_even_if_assessed_supported(self):
        entry = self.record([self.inspect()], uncertainty='Interpretation needs actor context.')['entry_id']
        self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Moves left.',
                           evidence_ids=[entry], decision_entry_ids=[], answer_support=self.answer_basis())
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['status'], 'accepted_with_uncertainty')
        self.assertIn('claim_reviews', ' '.join(check['support_errors']))
        self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Source context establishes left.',
                           evidence_ids=[entry], decision_entry_ids=[], answer_support=self.answer_basis(),
                           claim_reviews=self.premise_reviews())
        self.assertIn(check_evidence(self.work, self.digest, 'ANSWER: left')['status'],
                      {'accepted', 'accepted_with_uncertainty'})

    def test_answer_support_schema_and_source_are_validated(self):
        entry = self.record([self.inspect()])['entry_id']
        for support in [dict(kind='guess'), dict(kind='inference', derivation='', unresolved_entry_ids=[]),
                        dict(kind='inference', derivation='Left.', unresolved_entry_ids=['unknown'])]:
            with self.subTest(support=support), self.assertRaises(ValueError):
                self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Left.',
                                   evidence_ids=[entry], answer_support=support)
        other_ref = self.inspect(video='other.mp4')
        other = self.ledger.record('other.mp4', action='record', start_frame=1, end_frame=3,
                                   observation='Another source object.', inspection_ids=[other_ref], assessment='supported')['entry_id']
        with self.assertRaises(ValueError):
            self.ledger.record('clip.mp4', action='review', answer='left', conclusion='Left.',
                               evidence_ids=[entry], answer_support=dict(kind='inference', derivation='Left.',
                               unresolved_entry_ids=[other]))

    def test_unreviewed_and_missing_answers_require_repair(self):
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['status'], 'accepted_with_uncertainty')
        self.assertEqual(check['evidence_rating'], 'unsupported')
        self.assertTrue(check['recovery_requested'])
        self.assertEqual(check_evidence(self.work, self.digest, 'Still working')['status'], 'needs_repair')

    def test_unresolved_count_is_reviewed_and_scored_with_findings_after_repair_limit(self):
        # A best count with two unresolved gaps must reach the critic and grading.
        entries = [self.record([self.inspect()], observation=f'Observed sequence segment {i}.',
                   assessment='uncertain', uncertainty='An extra event may be hidden.')['entry_id']
                   for i in range(2)]
        conclusion = 'Four events best fit the observed sequence.'
        self.ledger.record('clip.mp4', action='review', answer='4', conclusion=conclusion,
            evidence_ids=entries, decision_entry_ids=[], claim_reviews=self.premise_reviews(),
            answer_support=dict(kind='inference', derivation=conclusion, unresolved_entry_ids=entries))
        check = check_evidence(self.work, self.digest, 'ANSWER: 4')
        self.assertEqual(check['status'], 'accepted_with_uncertainty')
        self.assertEqual(check['evidence_rating'], 'partial')
        self.assertFalse(check['hard_errors'])
        review = dict(verdict='unsupported', rationale='The total is not fully established.', findings=[dict(
            category='event_count', premise_quote=conclusion, entry_ids=entries, inspection_ids=[],
            counterexample='An additional event could occur in the unobserved interval.',
            answer_impact='The extra event would increase the count.',
            needed_check='Inspect the gap if visible; otherwise retain the uncertainty.')])
        response = json.dumps(dict(stop_reason='end_turn', content=[dict(type='text', text=json.dumps(review))]))
        proc = Mock(return_value=Mock(returncode=0, communicate=lambda: ('ANSWER: 4', None)))
        with patch('evidence_repair.subprocess.Popen', proc), patch('evidence_repair.threading.Timer'), \
             patch('subprocess.run', return_value=Mock(returncode=0, stdout=response)) as api:
            raw, meta = run_repair_loop(['dsh'], 'How many events?', self.work, self.trace,
                dict(VR_LOGIC_REVIEW='enforce', DEEPSEEK_API_KEY='test-placeholder'),
                30, 'clip.mp4', lambda _: '/cache/session/session.json', Mock(), max_repairs=1)
        self.assertEqual(api.call_count, 2)
        packet = json.loads((self.trace/'logic_review_00.request.json').read_text())['packet']
        self.assertEqual(packet['answer_support']['unresolved_entry_ids'], entries)
        self.assertTrue(packet['support_gaps'])
        gate = meta['evidence_gate']
        self.assertEqual(gate['status'], 'accepted_with_uncertainty')
        self.assertEqual(gate['evidence_rating'], 'unsupported')
        self.assertEqual(gate['reason'], 'repair_limit_reached')
        self.assertEqual(gate['logic_review']['review'], review)
        self.assertEqual(raw, 'ANSWER: 4')
        self.assertEqual(meta['reviewed_prediction'], '4')

        evaluation = Path(__file__).resolve().parents[2]/'scripts/evaluation'
        path = evaluation/'inference/agent_evaluation.py'
        fn = next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
        temporary = self.root/'sessions'; temporary.mkdir()
        question = dict(video_path='clip.mp4', video_id='clip', video_source='test', source_task='test',
                        question='How many events?', answer_type='numeric', answer=999)
        output = io.StringIO()
        namespace = dict(os=os, time=time, uuid=uuid, shutil=shutil, json=json, Path=Path,
            AGENT='deepseek', MODEL='test', VIDEO_TOOLS=True, SAM3_WAIT_SECONDS=0,
            DATASET=str(self.work), TMP_DIR=str(temporary), TRACE_DIR=str(self.trace),
            SAM3_INDEX=None, WASB_INPUTS=None, trace_stem=lambda _: 'case', build_prompt=lambda *a: 'Question',
            add_video_tools_prompt=lambda p:p, add_staged_results_prompt=lambda p,s:p,
            run_deepseek=lambda *a:([], raw, meta), render_trace=lambda e,h:h, ANSWER_LINE=ANSWER_LINE,
            INDEX={'key':0}, key=lambda _:'key', write_lock=threading.RLock(),
            out_file=output, counter={'n':0}, pending=[question])
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
        with redirect_stdout(io.StringIO()):
            namespace['evaluate'](question)
        row = json.loads(output.getvalue())
        self.assertEqual(row['prediction'], '4')  # Never replace with the reference answer.
        self.assertEqual(row['evidence_rating'], 'unsupported')
        self.assertTrue(row['answer_uncertain'])
        self.assertIsNone(row['error'])
        path = evaluation/'grading/judge.py'
        fn = next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='normalise')
        namespace = dict(ask_judge=Mock(side_effect=AssertionError('Do not re-extract the answer')),
                         lock=threading.RLock(), counter={'n':0})
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
        graded = namespace['normalise'](row)
        self.assertEqual(graded['prediction'], '4')
        self.assertEqual(graded['evidence_rating'], 'unsupported')

    def test_completed_candidate_survives_deadline_without_further_repair(self):
        now = [0.]
        def communicate():
            now[0] = 11.
            return 'ANSWER: left', None
        proc = Mock(return_value=Mock(returncode=0, communicate=communicate))
        with patch('evidence_repair.time.monotonic', side_effect=lambda: now[0]), \
             patch('evidence_repair.threading.Timer'):
            raw, meta = self.run_loop(proc)
        self.assertEqual(proc.call_count, 1)
        self.assertEqual(raw, 'ANSWER: left')
        self.assertEqual(meta['evidence_gate']['status'], 'accepted_with_uncertainty')
        self.assertEqual(meta['evidence_gate']['reason'], 'shared_deadline_exhausted')
        self.assertEqual(meta['evidence_gate']['evidence_rating'], 'unsupported')

    def test_execution_error_blocks_even_a_supported_answer(self):
        self.supported()
        proc = Mock(return_value=Mock(returncode=1, communicate=lambda: ('ANSWER: left', None)))
        with patch('logic_review.review_candidate') as reviewer:
            raw, meta = self.run_loop(proc)
        reviewer.assert_not_called()
        self.assertEqual(raw, 'ANSWER: left')
        self.assertEqual(meta['evidence_gate']['status'], 'unresolved')
        self.assertEqual(meta['evidence_gate']['reason'], 'harness_process_error')

    def test_killed_process_cannot_resume_with_an_unreviewed_guess(self):
        proc = lambda *a,**k: Mock(returncode=-9,communicate=lambda: ('ANSWER: guess',None))
        _,meta = self.run_loop(proc)
        self.assertTrue(meta['timed_out'])
        self.assertEqual(meta['evidence_gate']['reason'],'shared_deadline_exhausted')
        self.assertEqual(meta['evidence_repair_count'],0)


if __name__ == '__main__':
    unittest.main()
