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

    def supported(self):
        result = self.record([self.inspect()])
        self.ledger.record('clip.mp4', action='review', conclusion='The observed object moves left.',
                           evidence_ids=[result['entry_id']], answer='left')
        return result['entry_id']

    def test_gate_missing_review_uncertainty_answer_mismatch_and_stale_revision(self):
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: left')['status'], 'needs_repair')
        entry_id = self.supported()
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: left')['status'], 'accepted')
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: right')['status'], 'needs_repair')
        other = self.record([self.inspect()], observation='An ambiguous second object is visible.',
                            assessment='uncertain', uncertainty='Identity unclear.',
                            next_check='Inspect nearby frames with more context.')
        self.ledger.record('clip.mp4', action='review', conclusion='Moves left.', answer='left',
                           evidence_ids=[entry_id])
        check = check_evidence(self.work, self.digest, 'ANSWER: left')
        self.assertEqual(check['status'], 'needs_repair')
        self.assertEqual(check['targets'][0]['entry_id'], other['entry_id'])
        self.record(other['entries'][-1]['inspection_ids'], entry_id=other['entry_id'],
                    observation='An ambiguous second object is visible.', assessment='uncertain',
                    uncertainty='Identity unclear.', affects_answer=False,
                    relevance_explanation='This separate object is outside the subject of the question.')
        self.assertIn('stale', ' '.join(check_evidence(self.work,self.digest,'ANSWER: left')['issues']))
        self.ledger.record('clip.mp4', action='review', conclusion='Moves left.', answer='left',
                           evidence_ids=[entry_id])
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: left')['status'], 'accepted')

    def test_uncertain_promotion_requires_fresh_content_and_explanation(self):
        ref = self.inspect()
        uncertain = self.record([ref], assessment='uncertain', uncertainty='Identity not established.')
        with self.assertRaisesRegex(ValueError, 'new inspection'):
            self.record([ref], entry_id=uncertain['entry_id'], resolution_note='More confident now.')
        repeated = self.inspect()
        with self.assertRaisesRegex(ValueError, 'new inspection'):
            self.record([repeated], entry_id=uncertain['entry_id'], resolution_note='Same image again.')
        output = io.BytesIO()
        Image.new('RGB', (20,20), 'red').save(output,'JPEG')
        self.jpeg = output.getvalue()
        fresh = self.inspect()
        with self.assertRaisesRegex(ValueError, 'resolution_note'):
            self.record([fresh], entry_id=uncertain['entry_id'])
        revised = self.record([fresh], entry_id=uncertain['entry_id'],
                              resolution_note='A wider view establishes which object moved.')
        self.assertEqual(revised['entries'][0]['assessment'], 'supported')

    def test_insufficient_outcome_is_explicit_and_not_numeric(self):
        self.ledger.record('clip.mp4', action='review', outcome='insufficient_evidence',
                           conclusion='The necessary object is occluded.')
        self.assertEqual(check_evidence(self.work, self.digest, 'ANSWER: 6')['status'], 'needs_repair')
        self.assertEqual(check_evidence(self.work,self.digest,'ANSWER: INSUFFICIENT_EVIDENCE')['status'],
                         'insufficient_evidence')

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
                return ('ANSWER: guess', None)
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
        self.assertEqual((self.trace/'attempt_00.stdout.txt').read_text(), 'ANSWER: guess')
        audit = json.loads((self.trace/'evidence_repairs.json').read_text())
        self.assertEqual(len(audit['attempts']), 2)

    def test_exhaustion_resume_failure_and_process_failure_remain_unresolved(self):
        proc = lambda *a,**k: Mock(returncode=0,communicate=lambda: ('ANSWER: guess',None))
        raw,meta = self.run_loop(proc,max_repairs=0)
        self.assertEqual(raw,'ANSWER: guess')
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
        for status in ['accepted', 'unresolved', 'insufficient_evidence']:
            output = io.StringIO()
            runner = Mock(return_value=([], 'ANSWER: guess', dict(evidence_gate=dict(status=status))))
            namespace = dict(os=os, time=time, uuid=uuid, shutil=shutil, json=json, Path=Path,
                             AGENT='deepseek', MODEL='test', VIDEO_TOOLS=True, SAM3_WAIT_SECONDS=0,
                             DATASET=str(self.work), TMP_DIR=str(temporary), TRACE_DIR=str(self.trace),
                             SAM3_INDEX=None, trace_stem=lambda _: 'case', build_prompt=lambda *a: 'Original question',
                             add_video_tools_prompt=lambda p:p, add_staged_results_prompt=lambda p,s:p,
                             run_deepseek=runner, render_trace=lambda e,h:h, ANSWER_LINE=ANSWER_LINE,
                             INDEX={'key':0}, key=lambda _:'key', write_lock=threading.RLock(),
                             out_file=output, counter={'n':0}, pending=[question])
            exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
            with redirect_stdout(io.StringIO()):
                namespace['evaluate'](question)
            row = json.loads(output.getvalue())
            self.assertEqual(row['prediction'], 'guess' if status=='accepted' else '')
            self.assertEqual(row['raw_response'], 'ANSWER: guess')
            self.assertEqual(runner.call_args.args[0], 'Original question')
        path = evaluation/'grading/judge.py'
        fn = next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='normalise')
        judge = Mock(side_effect=AssertionError('Must not call answer extractor'))
        namespace = dict(ask_judge=judge, lock=threading.RLock(), counter={'n':0})
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
        result = namespace['normalise'](row)
        self.assertEqual(result['prediction'], '')
        self.assertEqual(result['judge_skipped'], 'unresolved_tool_evidence')
        judge.assert_not_called()

    def test_killed_process_cannot_resume_with_an_unreviewed_guess(self):
        proc = lambda *a,**k: Mock(returncode=-9,communicate=lambda: ('ANSWER: guess',None))
        _,meta = self.run_loop(proc)
        self.assertTrue(meta['timed_out'])
        self.assertEqual(meta['evidence_gate']['reason'],'shared_deadline_exhausted')
        self.assertEqual(meta['evidence_repair_count'],0)


if __name__ == '__main__':
    unittest.main()
