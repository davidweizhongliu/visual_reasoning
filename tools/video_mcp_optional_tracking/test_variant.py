"""Check variant selection without launching a model or scheduler."""
import ast
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


class VariantTest(unittest.TestCase):
    root = Path(__file__).resolve().parents[2]

    def test_prompt_intro_override_preserves_original_default(self):
        path = self.root / 'scripts/evaluation/inference/agent_evaluation.py'
        function = next(n for n in ast.parse(path.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'add_video_tools_prompt')
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
        marker = 'End your reply with a final line in exactly this form, nothing after it:'
        prompt = 'Question from source video.\n' + marker + '\nANSWER: value'
        for directory in ('video_mcp_d4rt', 'video_mcp_optional_tracking'):
            guidance = runpy.run_path(str(self.root / 'tools' / directory / 'tracking_workflow.py'))
            module = types.ModuleType('tracking_workflow')
            module.__dict__.update(guidance)
            with patch.dict(sys.modules, tracking_workflow=module):
                result = namespace['add_video_tools_prompt'](prompt)
            self.assertTrue(result.endswith(marker + '\nANSWER: value'))
            self.assertEqual(result.count(marker), 1)
            if directory == 'video_mcp_d4rt':
                # Reconstruct the pre-hook expression directly from its unchanged literal.
                intro = next(n.value.value for n in function.body if isinstance(n, ast.Assign)
                             and any(isinstance(t, ast.Name) and t.id == 'evidence' for t in n.targets)
                             and isinstance(n.value, ast.Constant))
                self.assertEqual(result, prompt.replace(marker, intro + guidance['TRACKING_GUIDANCE'] + '\n\n' + marker))
            else:
                self.assertIn(guidance['VIDEO_TOOLS_INTRO'], result)
                self.assertNotIn('Decide which objects need tracking', result)

    def test_provenance_and_dependency_checks_are_unchanged(self):
        def functions(directory, filename):
            tree = ast.parse((self.root / 'tools' / directory / filename).read_text())
            return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
        original = functions('video_mcp_d4rt', 'evidence_repair.py')
        replica = functions('video_mcp_optional_tracking', 'evidence_repair.py')
        for name in ('assess_conclusion_consistency',):
            self.assertEqual(replica[name], original[name], name)
        # Codec artifact registration/export extends storage; provenance validation stays identical.
        original = functions('video_mcp_d4rt', 'video_evidence.py')
        replica = functions('video_mcp_optional_tracking', 'video_evidence.py')
        for name in ('validate_claim_reviews', 'claim_basis', 'review_basis'):
            self.assertEqual(replica[name], original[name], name)
        # Count summaries add declaration validation to validate_answer_support/record.
        # Source, image and reference behavior is exercised by test_video_evidence;
        # declaration compatibility and tampering by test_counting_policy.


    def test_launchers_select_replica_and_separate_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            python = folder / 'capture_python'
            python.write_text('#!' + sys.executable + '\n' + '''import json, os, sys
if sys.argv[1] == '-':
    sys.argv = sys.argv[1:]
    exec(sys.stdin.read())
else:
    print('CAPTURED ' + json.dumps({k: os.environ.get(k) for k in
        ('DEEPSEEK_VIDEO_TOOL_DIR', 'VR_VIDEO_PYTHON', 'RESULTS_SUBDIR', 'VIDEO',
         'TASKS', 'LIMIT', 'WORKERS', 'DEEPSEEK_STAGE_SAM3', 'VR_LOGIC_REVIEW',
         'VR_EVIDENCE_MAX_REPAIRS',
         'VR_SAM3_QUEUE_MODE', 'VR_D4RT_QUEUE_MODE', 'DEEPSEEK_WASB_SOURCE_VIDEO',
         'DEEPSEEK_WASB_CSV', 'DEEPSEEK_WASB_VIDEO')}))
''')
            python.chmod(0o700)
            npx = folder / 'npx'
            npx.write_text('#!/bin/sh\nexit 99\n')
            npx.chmod(0o700)
            env = {k: v for k, v in os.environ.items() if not k.startswith(('VR_', 'DEEPSEEK_', 'DSH_'))
                   and k not in {'VIDEO', 'TASKS', 'LIMIT', 'WORKERS', 'RESULTS_SUBDIR', 'DRY_RUN', 'DATASET', 'TIMEOUT'}}
            env.update(PYTHON_BIN=str(python), DSH_BIN_DIR=str(folder), DEEPSEEK_API_KEY='test-placeholder',
                       TAG='test_variant', VIDEO='basketball-0001-pt1.mp4')
            for script, result_folder in [('run_deepseek_optional_tracking.sh', 'optional_tracking'),
                                          ('run_deepseek_sports_optional_tracking.sh', 'sports_optional_tracking'),
                                          ('run_deepseek_fable_all_optional_tracking.sh',
                                           'fable_all_optional_tracking')]:
                result = subprocess.run(['bash', str(self.root / 'scripts/evaluation' / script)],
                                        env=env, cwd=folder, capture_output=True, text=True, check=True)
                captured = next(line.removeprefix('CAPTURED ') for line in result.stdout.splitlines()
                                if line.startswith('CAPTURED '))
                values = json.loads(captured)
                self.assertEqual(values['DEEPSEEK_VIDEO_TOOL_DIR'], str(self.root / 'tools/video_mcp_optional_tracking'))
                self.assertTrue(Path(values['VR_VIDEO_PYTHON']).is_file())
                self.assertEqual(values['RESULTS_SUBDIR'], result_folder)
                self.assertEqual(values['WORKERS'], '3')
                self.assertEqual(values['DEEPSEEK_STAGE_SAM3'], '0')
                self.assertEqual(values['VR_LOGIC_REVIEW'],
                                 'shadow' if result_folder == 'fable_all_optional_tracking' else 'off')
                self.assertEqual(values['VR_EVIDENCE_MAX_REPAIRS'], '0')
                self.assertEqual(values['VR_SAM3_QUEUE_MODE'], 'triple')
                self.assertEqual(values['VR_D4RT_QUEUE_MODE'], 'triple')
                if result_folder == 'sports_optional_tracking':
                    self.assertEqual(values['VIDEO'], '')
                    self.assertEqual(values['LIMIT'], '0')
                    self.assertEqual(len(values['TASKS'].split(',')), 8)
                elif result_folder == 'fable_all_optional_tracking':
                    self.assertEqual(values['VIDEO'], '')
                    self.assertEqual(len(values['TASKS'].split(',')), 41)
                    self.assertEqual(values['LIMIT'], '0')
                    self.assertIsNone(values['DEEPSEEK_WASB_SOURCE_VIDEO'])
                    self.assertIsNone(values['DEEPSEEK_WASB_CSV'])
                    self.assertIsNone(values['DEEPSEEK_WASB_VIDEO'])
                else:
                    self.assertEqual(values['VIDEO'], 'basketball-0001-pt1.mp4')
                    self.assertEqual(values['LIMIT'], '1')


if __name__ == '__main__':
    unittest.main()
