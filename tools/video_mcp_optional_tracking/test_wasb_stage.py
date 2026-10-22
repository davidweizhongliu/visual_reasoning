"""Supplemental inputs must match the source and survive workspace cleanup."""
import ast
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import uuid
from unittest.mock import patch

from wasb_stage import WasbInputs, add_wasb_prompt, ENV_NAMES


class WasbStageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'clip.mp4'
        self.source.write_bytes(b'source video')
        self.annotated = self.root / 'predicted.mp4'
        self.annotated.write_bytes(b'annotated video')
        self.csv = self.root / 'ball.csv'
        self.csv.write_text('frame,time_seconds,visible,x,y,blob_area\n0,0.0,1,10,20,3\n1,0.04,0,,,0\n')
        self.metadata = dict(width=64, height=48, fps=25.0, frame_count=2)
        self.metadata_patch = patch('wasb_stage.video_metadata', return_value=self.metadata)
        self.metadata_patch.start()
        self.addCleanup(self.metadata_patch.stop)
        self.work = self.root / 'work'
        self.work.mkdir()
        self.trace = self.root / 'trace'
        self.trace.mkdir()

    def inputs(self):
        return WasbInputs(self.source, self.csv, self.annotated)

    def test_stage_copies_exact_inputs_and_sanitized_provenance(self):
        inputs = self.inputs()
        manifest = inputs.stage(self.source, self.work, self.trace)
        self.assertNotIn(str(self.root), json.dumps(manifest))
        for name, source in inputs.files.items():
            self.assertEqual((self.work / 'wasb_results' / name).read_bytes(), source.read_bytes())
            self.assertFalse((self.work / 'wasb_results' / name).is_symlink())
        shutil.rmtree(self.work)
        self.assertEqual((self.trace / 'wasb_results/ball.csv').read_bytes(), self.csv.read_bytes())
        self.assertEqual(json.loads((self.trace / 'wasb_results/manifest.json').read_text()), manifest)

    def test_rejects_same_filename_different_source_and_changed_inputs(self):
        inputs = self.inputs()
        wrong = self.work / 'clip.mp4'
        wrong.write_bytes(b'other video')
        with self.assertRaisesRegex(ValueError, 'do not match'):
            inputs.stage(wrong, self.work, self.trace)
        self.csv.write_text(self.csv.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'changed'):
            inputs.stage(self.source, self.work, self.trace)

    def test_rejects_bad_csv_numbering_timestamps_and_missing_rows(self):
        valid = self.csv.read_text()
        for content in (valid.replace('1,0.04', '3,0.04'),
                        valid.replace('1,0.04', '1,4.0'),
                        valid.replace('1,0.04,0,,,0\n', ''),
                        valid.replace('10,20,3', 'nan,20,3')):
            with self.subTest(content=content):
                self.csv.write_text(content)
                with self.assertRaises(ValueError):
                    self.inputs()

    def test_rejects_annotated_timeline_mismatch(self):
        with patch('wasb_stage.video_metadata', side_effect=[self.metadata,
                                                           dict(self.metadata, frame_count=1)]):
            with self.assertRaisesRegex(ValueError, 'match source'):
                self.inputs()

    def test_optional_environment_and_prompt_contract(self):
        self.assertIsNone(WasbInputs.from_environment({}))
        with self.assertRaisesRegex(ValueError, 'Set all'):
            WasbInputs.from_environment({ENV_NAMES[0]: str(self.source)})
        marker = 'End your reply with a final line in exactly this form, nothing after it:'
        prompt = 'Question\n' + marker + '\nANSWER: <your answer>'
        self.assertEqual(add_wasb_prompt(prompt, None), prompt)
        augmented = add_wasb_prompt(prompt, {})
        self.assertTrue(augmented.endswith(marker + '\nANSWER: <your answer>'))
        self.assertIn('wasb_results/ball.csv', augmented)
        self.assertIn('wasb_results/annotated.mp4', augmented)
        self.assertIn('clean frames', augmented)
        self.assertEqual(augmented.count(marker), 1)

    def test_launcher_selects_all_video_questions_and_supplied_files(self):
        repo = Path(__file__).resolve().parents[2]
        capture = self.root / 'capture_python'
        capture.write_text('#!' + sys.executable + '\nimport os, json\nprint(json.dumps({k: os.environ.get(k) for k in ' +
                           repr([*ENV_NAMES, 'VIDEO', 'LIMIT', 'WORKERS', 'RESULTS_SUBDIR', 'DEEPSEEK_VIDEO_TOOL_DIR']) + '}))\n')
        capture.chmod(0o700)
        npx = self.root / 'npx'
        npx.write_text('#!/bin/sh\nexit 99\n')
        npx.chmod(0o700)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('VR_', 'DEEPSEEK_', 'DSH_'))
               and k not in {'VIDEO', 'TASKS', 'LIMIT', 'WORKERS', 'RESULTS_SUBDIR', 'DATASET', 'WASB_PREDICTIONS_DIR'}}
        env.update(PYTHON_BIN=str(capture), DSH_BIN_DIR=str(self.root), DEEPSEEK_API_KEY='test-placeholder')
        env.update(dict(zip(ENV_NAMES, map(str, [self.source, self.csv, self.annotated]))))
        result = subprocess.run(['bash', str(repo / 'scripts/evaluation/run_deepseek_wasb_optional_tracking.sh')],
                                env=env, cwd=self.root, capture_output=True, text=True, check=True)
        values = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(values['VIDEO'], 'volleyball-0002-pt10.mp4')
        self.assertEqual(values['LIMIT'], '0')
        self.assertEqual(values['WORKERS'], '1')
        self.assertEqual(values['RESULTS_SUBDIR'], 'wasb_optional_tracking')
        self.assertEqual(values['DEEPSEEK_VIDEO_TOOL_DIR'], str(repo / 'tools/video_mcp_optional_tracking'))
        self.assertEqual(values[ENV_NAMES[1]], str(self.csv))

    def test_evaluator_exposes_and_preserves_inputs(self):
        """Exercise the actual evaluator function with a model-call stub."""
        evaluator = Path(__file__).resolve().parents[2] / 'scripts/evaluation/inference/agent_evaluation.py'
        function = next(n for n in ast.parse(evaluator.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'evaluate')
        question = {'video_path': 'clip.mp4', 'question': 'How many?', 'answer': '7',
                    'video_id': 'clip', 'video_source': 'test', 'source_task': 'test',
                    'answer_type': 'numeric'}
        output = io.StringIO()
        calls = []

        def model(prompt, workdir, trace_path, video_name):
            workdir = Path(workdir)
            self.assertEqual(sorted(p.name for p in workdir.iterdir()), ['clip.mp4', 'wasb_results'])
            self.assertEqual((workdir / 'wasb_results/ball.csv').read_bytes(), self.csv.read_bytes())
            self.assertIn('wasb_results/annotated.mp4', prompt)
            self.assertNotIn(str(self.root), prompt)
            calls.append(prompt)
            return [], 'ANSWER: 7', {'evidence_gate': {'status': 'accepted'}}

        namespace = dict(os=os, Path=Path, shutil=shutil, time=time, uuid=uuid, json=json,
                         TRACE_DIR=str(self.trace), TMP_DIR=str(self.work), AGENT='deepseek', MODEL='stub',
                         DATASET=str(self.root), SAM3_INDEX=None, VIDEO_TOOLS=True,
                         WASB_INPUTS=self.inputs(), add_wasb_prompt=add_wasb_prompt,
                         build_prompt=lambda q, name: name + '\nEnd your reply with a final line in exactly this form, nothing after it:\nANSWER: <your answer>',
                         add_staged_results_prompt=lambda prompt, staged: prompt,
                         add_video_tools_prompt=lambda prompt: prompt, run_deepseek=model,
                         trace_stem=lambda q: 'question', SAM3_WAIT_SECONDS=0,
                         render_trace=lambda events, header: header,
                         ANSWER_LINE=__import__('re').compile(r'^ANSWER: (.+)$', __import__('re').M),
                         key=lambda q: 'key', INDEX={'key': 1}, write_lock=threading.Lock(),
                         out_file=output, counter={'n': 0}, pending=[question])
        fake_evidence = types.ModuleType('video_evidence')
        fake_evidence.preserve_evidence = lambda workdir, trace_dir: None
        with patch.dict('sys.modules', video_evidence=fake_evidence):
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(evaluator), 'exec'), namespace)
            namespace['evaluate'](question)
        record = json.loads(output.getvalue())
        self.assertEqual(record['prediction'], '7')
        self.assertIsNone(record['error'])
        self.assertEqual(record['wasb_inputs']['source_sha256'], self.inputs().source_sha256)
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(self.work.iterdir()), [])
        self.assertTrue((self.trace / 'question/wasb_results/annotated.mp4').is_file())
        self.assertIn('wasb_results/ball.csv', (self.trace / 'question/initial_prompt.txt').read_text())


if __name__ == '__main__':
    unittest.main()
