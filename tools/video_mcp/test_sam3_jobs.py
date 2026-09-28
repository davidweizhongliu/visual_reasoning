"""Exercise job submission, exact-request reuse, isolation, and Slurm failures without GPUs."""

import ast
import concurrent.futures
import json
import glob
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from sam3_jobs import Sam3Jobs
from sam3_stage import file_sha256


class Inspector:
    max_duration = 600

    def __init__(self, workspace):
        self.workspace = workspace

    def _load(self, path):
        source = (self.workspace / path).resolve(strict=True)
        if not source.is_relative_to(self.workspace):
            raise ValueError("outside workspace")
        return dict(path=str(source), frame_count=20, width=100, height=80)


class Sam3JobsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / 'work'
        self.work.mkdir()
        self.video = self.work / 'clip.mp4'
        self.video.write_bytes(b'video bytes')
        self.checkpoint = self.root / 'model.pt'
        self.checkpoint.write_bytes(b'model')
        env = patch.dict(os.environ, SAM3_CHECKPOINT=str(self.checkpoint), SAM3_PYTHON=sys.executable)
        env.start()
        self.addCleanup(env.stop)
        self.cache = self.root / 'cache'
        self.jobs = Sam3Jobs(self.work, Inspector(self.work), self.cache)
        self.commands = []
        self.state = 'PENDING'
        self.submissions = 0
        self.reject = False
        self.mock = patch.object(self.jobs, '_command', side_effect=self.slurm)
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def slurm(self, args, **kwargs):
        self.commands.append((args, kwargs))
        if args[0] == 'sbatch':
            self.submissions += 1
            return subprocess.CompletedProcess(args, int(self.reject), '12345\n' if not self.reject else '', 'denied' if self.reject else '')
        if args[0] == 'squeue':
            return subprocess.CompletedProcess(args, 0, self.state+'\n' if self.state in ['PENDING', 'RUNNING'] else '', '')
        if args[0] == 'sacct':
            return subprocess.CompletedProcess(args, 0, '12345|'+self.state+'|1:0\n', '')
        raise AssertionError(args)

    def complete(self, key, digest=None):
        out = self.cache / key / 'results'
        out.mkdir()
        (out / 'frames').mkdir()
        (out / 'frames/000000.json').write_text('{}')
        (out / 'manifest.json').write_text(json.dumps(dict(status='complete',
            source_sha256=digest or file_sha256(self.video), source_video='/private/dataset/clip.mp4',
            checkpoint='/private/model.pt')))
        return out

    def test_model_prompts_durable_input_and_duplicate_submission(self):
        result = self.jobs.submit('clip.mp4', prompts=['person', 'ball'])
        self.assertEqual(result['status'], 'queued')
        args, kw = self.commands[0]
        self.assertEqual(args[-3:], ['--prompts', 'person', 'ball'])
        self.assertEqual(kw['env']['SAM3_TOOL_DIR'], str(self.jobs.tool_dir))
        durable = Path(args[args.index('--video')+1])
        self.assertFalse(durable.is_relative_to(self.work))
        self.assertEqual(durable.read_bytes(), self.video.read_bytes())
        again = self.jobs.submit('clip.mp4', prompts=['person', 'ball'])
        self.assertEqual(again['request_id'], result['request_id'])
        self.assertEqual(self.submissions, 1)
        self.assertEqual(len(json.loads((self.work/'sam3_requests.json').read_text())['requests']), 1)
        self.video.unlink()
        self.assertEqual(self.jobs.status(result['request_id'])['status'], 'queued')
        self.assertTrue(durable.exists())

    def test_concurrent_sessions_share_one_submission(self):
        other_work = self.root / 'other'
        other_work.mkdir()
        (other_work / 'clip.mp4').write_bytes(self.video.read_bytes())
        other = Sam3Jobs(other_work, Inspector(other_work), self.cache)
        with patch.object(other, '_command', side_effect=self.slurm):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(j.submit, 'clip.mp4', prompts=['ball']) for j in [self.jobs, other]]
                results = [f.result(timeout=10) for f in futures]
        self.assertEqual(results[0]['request_id'], results[1]['request_id'])
        self.assertEqual(self.submissions, 1)

    def test_geometry_cache_key_and_validation(self):
        result = self.jobs.submit('clip.mp4', point_xy=[12, 34], prompt_frame=6,
                                  label='chosen target', negative_points_xy=[[1, 2]])
        args, _ = self.commands[0]
        self.assertEqual(args[args.index('--point')+1:args.index('--point')+3], ['12.0', '34.0'])
        self.assertNotIn('--prompts', args)
        self.assertIn('--negative-point', args)
        second = self.jobs.submit('clip.mp4', point_xy=[13, 34], prompt_frame=6)
        self.assertNotEqual(result['request_id'], second['request_id'])
        for params in [dict(prompts=['ball'], point_xy=[1,2]), dict(point_xy=[float('nan'),2]),
                       dict(point_xy=[100,2]), dict(point_xy=[1,2], prompt_frame=20),
                       dict(prompts=[]), dict(prompts=['--output']), dict(prompts=['ball','ball']),
                       dict(prompts=['ball'], negative_points_xy=[[1,2]])]:
            with self.assertRaises(ValueError):
                self.jobs.submit('clip.mp4', **params)
        self.assertEqual(self.submissions, 2)

    def test_cache_reuse_is_on_request_and_staging_is_sanitized_and_isolated(self):
        result = self.jobs.submit('clip.mp4', prompts=['ball'])
        key = result['request_id']
        source = self.complete(key)
        done = self.jobs.status(key)
        self.assertEqual(done['status'], 'complete')
        copied = self.work / done['results_path']
        manifest = json.loads((copied / 'manifest.json').read_text())
        self.assertEqual(manifest['source_video'], 'clip.mp4')
        self.assertNotIn('checkpoint', manifest)
        (copied / 'frames/000000.json').write_text('changed')
        self.assertEqual((source / 'frames/000000.json').read_text(), '{}')
        self.assertEqual(self.jobs.status(key)['status'], 'complete')
        other_work = self.root / 'other'
        other_work.mkdir()
        (other_work / 'clip.mp4').write_bytes(self.video.read_bytes())
        other = Sam3Jobs(other_work, Inspector(other_work), self.cache)
        with patch.object(other, '_command', side_effect=AssertionError('must reuse complete cache')):
            self.assertFalse((other_work / 'sam3_results').exists())
            with self.assertRaises(ValueError):
                other.status(key)
            cached = other.submit('clip.mp4', prompts=['ball'])
        self.assertEqual(cached['status'], 'complete')
        self.assertTrue(cached['reused_request'])
        self.assertEqual(self.submissions, 1)

    def test_completed_point_request_provides_seed_local_inspection_arguments(self):
        result=self.jobs.submit('clip.mp4',point_xy=[12,34],prompt_frame=6)
        source=self.complete(result['request_id'])
        path=source/'manifest.json'
        manifest=json.loads(path.read_text())
        manifest.update(frame_count=20,tracks=[dict(track_id='object:0')])
        path.write_text(json.dumps(manifest))
        done=self.jobs.status(result['request_id'])
        self.assertEqual(done['inspection_request']['frame_indices'],[4,5,6,7,8])
        self.assertEqual(done['inspection_request']['track_id'],'object:0')
        self.assertEqual(done['verification_status'],'unverified')

    def test_terminal_slurm_states_without_manifest_are_failures(self):
        result = self.jobs.submit('clip.mp4', prompts=['ball'])
        for state in ['FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'COMPLETED']:
            self.state = state
            status = self.jobs.status(result['request_id'])
            self.assertEqual(status['status'], 'failed')
            self.assertNotIn('results_path', status)
        self.assertEqual(self.submissions, 1)

    def test_failed_submission_never_retries_implicitly(self):
        self.reject = True
        result = self.jobs.submit('clip.mp4', prompts=['ball'])
        self.assertEqual(result['status'], 'submission_failed')
        self.jobs.submit('clip.mp4', prompts=['ball'])
        self.assertEqual(self.submissions, 1)

    def test_uncertain_submission_does_not_duplicate_jobs(self):
        with patch.object(self.jobs, '_command', side_effect=subprocess.TimeoutExpired('sbatch', 20)):
            result = self.jobs.submit('clip.mp4', prompts=['ball'])
        self.assertEqual(result['status'], 'submission_unknown')
        with patch.object(self.jobs, '_command', side_effect=AssertionError('do not retry')):
            self.jobs.submit('clip.mp4', prompts=['ball'])

    def test_request_budget_unknown_ids_and_source_hash_mismatch(self):
        self.jobs.max_requests = 1
        result = self.jobs.submit('clip.mp4', prompts=['ball'])
        with self.assertRaises(ValueError):
            self.jobs.submit('clip.mp4', prompts=['person'])
        with self.assertRaises(ValueError):
            self.jobs.status('../escape')
        with self.assertRaises(ValueError):
            self.jobs.status(result['request_id'], wait_seconds=31)
        self.complete(result['request_id'], '0'*64)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.jobs.status(result['request_id'])


class EvaluatorPromptTest(unittest.TestCase):
    def test_export_selects_parent_when_children_share_workspace(self):
        source = Path(__file__).resolve().parents[2] / 'scripts/evaluation/inference/agent_evaluation.py'
        tree = ast.parse(source.read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='find_dsh_session')
        with tempfile.TemporaryDirectory() as tmp:
            workdir = '/example/question'
            home = Path(tmp)
            for name, parent in [('a-child', 'z-parent'), ('b-child', 'z-parent'), ('z-parent', None)]:
                path = home / 'sessions/--example-question--' / name / 'session.v3.jsonl.zstd'
                path.parent.mkdir(parents=True)
                header = dict(type='session', id=name)
                if parent:
                    header['parentSession'] = parent
                compressed = subprocess.run(['zstd', '-q', '-c'],
                    input=(json.dumps(header)+'\n').encode(), capture_output=True, check=True).stdout
                path.write_bytes(compressed)
            namespace = dict(DSH_HOME=str(home), os=os, glob=glob, json=json, subprocess=subprocess)
            exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), namespace)
            selected = namespace[fn.name](workdir)
            self.assertEqual(Path(selected).parent.name, 'z-parent')
            self.assertIsNone(namespace[fn.name]('/other/question'))

    def test_autonomous_prompt_does_not_choose_targets_and_keeps_answer_contract(self):
        source = Path(__file__).resolve().parents[2] / 'scripts/evaluation/inference/agent_evaluation.py'
        tree = ast.parse(source.read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='add_video_tools_prompt')
        namespace = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), namespace)
        marker = 'End your reply with a final line in exactly this form, nothing after it:'
        prompt = 'Question\n'+marker+'\nANSWER: <your answer>'
        result = namespace[fn.name](prompt)
        self.assertTrue(result.endswith(marker+'\nANSWER: <your answer>'))
        self.assertIn('mcp__video__sam3_submit', result)
        self.assertIn('mcp__video__sam3_status', result)
        self.assertNotIn('ball', result)
        self.assertNotIn('person', result)
        self.assertNotIn('sam3_results/', result)


if __name__ == '__main__':
    unittest.main()
