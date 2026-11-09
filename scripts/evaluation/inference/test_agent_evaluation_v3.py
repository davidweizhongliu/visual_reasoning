"""agent_evaluation_v3 prompt assembly and tool-dir check, offline.

agent_evaluation_v3.py runs its evaluation at import time, so the functions under test are taken from its
source text (ast) and executed in an isolated namespace. Uses a real staged external_models.json (read only,
copied into a temporary workspace with its predictions). No agent, API, GPU or network.
Run: tools/video_mcp_v2/.venv/bin/python scripts/evaluation/inference/test_agent_evaluation_v3.py -v"""
import ast
import glob
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL_DIR = str(HERE.parent)
SOURCE = HERE / 'agent_evaluation_v3.py'
TOOL = ROOT / 'tools/video_mcp_expanded_v2'
sys.path.insert(0, str(TOOL))
import shared  # noqa: F401,E402  (adds tools/video_mcp_v2)
from external_results import GUIDANCE, model_tool_names, prepared_models_prompt, usable_models  # noqa: E402

EXAMPLE = sorted(glob.glob(str(ROOT / 'scripts/evaluation/results/expanded/agent_traces/'
                                     'vidx_rest_expanding_whisper_01_h1/q1/answer/*/external_models.json')))
VIDEO = ROOT / 'datasets/video_index_v1_1/videos/dcc3546a5d0875b6b6f2c5f54730f728247b7685a5b6dad8955d66942a6f7bc3.mp4'
OLD_PARAGRAPH = 'External-model use is optional'
FUNCTIONS = ('check_expanded_tool_dir', 'build_prompt', 'add_staged_results_prompt', 'add_video_tools_prompt',
             'prepared_block', 'add_before_contract')


def load_functions(minimal=False):
    tree = ast.parse(SOURCE.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS]
    nodes += [n for n in tree.body if isinstance(n, ast.Assign)
              and any(getattr(t, 'id', None) == 'EXPANDED_TOOL_DIR' for t in n.targets)]
    with open(os.path.join(EVAL_DIR, 'config_v2.yaml')) as f:
        config = yaml.safe_load(f)
    namespace = dict(os=os, sys=sys, Path=Path, EVAL_DIR=EVAL_DIR, MINIMAL_GUIDANCE=minimal,
                     PROMPT_SUFFIX=(config['agents']['deepseek'].get('prompt_suffix') or '').strip(),
                     prepared_models_prompt=prepared_models_prompt)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    missing = set(FUNCTIONS) - set(namespace)
    if missing:
        raise AssertionError(f'functions missing from {SOURCE.name}: {sorted(missing)}')
    return namespace


@unittest.skipUnless(EXAMPLE, 'example external_models.json not available')
class PromptAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.workspace = Path(self.tmp.name)
        trace = Path(EXAMPLE[0]).parent
        shutil.copy2(EXAMPLE[0], self.workspace / 'external_models.json')
        import json
        self.manifest = json.loads((self.workspace / 'external_models.json').read_text())
        for folder in (trace / 'external_models').iterdir():
            model_id = folder.name.rsplit('__', 1)[1]
            model = next(m for m in self.manifest['models'] if m['model_id'] == model_id)
            destination = self.workspace / model['results_path']; destination.mkdir(parents=True)
            for name in model['files_sha256']:
                shutil.copy2(folder / 'raw' / name, destination / name)
        self.video = 'clip.mp4'
        if VIDEO.is_file():
            shutil.copy2(VIDEO, self.workspace / self.video)
        # A synthetic question: prompt assembly does not depend on the real question or its answer.
        self.question = dict(question='What happens in the video?', answer_type='numeric', choices=[])

    def tearDown(self):
        self.tmp.cleanup()

    def assemble(self, minimal=False):
        f = load_functions(minimal)
        prepared = f['prepared_block'](self.workspace, self.video)
        prompt = f['add_staged_results_prompt'](f['build_prompt'](self.question, self.video), [])
        return f['add_video_tools_prompt'](prompt, prepared), prepared

    def test_prompt_has_prepared_models_block_not_old_paragraph(self):
        prompt, prepared = self.assemble()
        self.assertTrue(prepared.startswith('PREPARED MODELS'))
        self.assertIn(prepared, prompt)
        self.assertEqual(prompt.count('PREPARED MODELS ('), 1)
        self.assertNotIn(OLD_PARAGRAPH, prompt)
        self.assertIn('support or contradict', prompt)
        names = model_tool_names(usable_models(self.manifest))
        for model in usable_models(self.manifest):
            self.assertIn(model['model'], prompt)
            self.assertIn(names[model['model_id']] + '_query', prompt)
        if VIDEO.is_file():
            self.assertRegex(prepared, r' of \d+ \(')  # frame count from the staged video
        print(f'\n--- assembled prompt ({len(prompt)} chars) ---\n{prompt}')

    def test_block_sits_where_the_external_guidance_was(self):
        import tracking_workflow
        self.assertEqual(Path(tracking_workflow.__file__).resolve().parent, TOOL)
        prompt, prepared = self.assemble()
        guidance_end = prompt.index(GUIDANCE.strip()) + len(GUIDANCE.strip())
        block = prompt.index(prepared)
        tracking = prompt.index(tracking_workflow.TRACKING_GUIDANCE.strip()[:80])
        contract = prompt.index('End your reply with a final line in exactly this form')
        self.assertLess(guidance_end, block)
        self.assertLess(block + len(prepared), tracking)
        self.assertLess(tracking, contract)
        self.assertTrue(prompt.rstrip().endswith('ANSWER: <your answer>'))
        # Without the block, the v3 assembly is the v2 assembly with the v2 tool dir's text.
        f = load_functions()
        base = f['add_staged_results_prompt'](f['build_prompt'](self.question, self.video), [])
        self.assertEqual(f['add_video_tools_prompt'](base, ''),
                         base.replace('End your reply', tracking_workflow.VIDEO_TOOLS_INTRO
                                      + tracking_workflow.TRACKING_GUIDANCE + '\n\nEnd your reply', 1))

    def test_minimal_guidance_gets_no_block(self):
        prompt, prepared = self.assemble(minimal=True)
        self.assertEqual(prepared, '')
        self.assertNotIn('PREPARED MODELS', prompt)

    def test_no_manifest_no_block(self):
        f = load_functions()
        self.assertEqual(f['prepared_block'](self.workspace / 'missing', self.video), '')

    def test_tool_dir_check(self):
        f = load_functions()
        self.assertEqual(f['check_expanded_tool_dir'](str(TOOL)), str(TOOL))
        self.assertEqual(f['check_expanded_tool_dir'](str(TOOL) + '/'), str(TOOL))
        for wrong in (ROOT / 'tools/video_mcp_expanded', ROOT / 'tools/video_mcp_v2', ''):
            with self.assertRaises(SystemExit):
                f['check_expanded_tool_dir'](str(wrong))
        with self.assertRaises(SystemExit):
            f['check_expanded_tool_dir'](str(TOOL), video_tools=False)


class WiringTests(unittest.TestCase):
    def test_evaluate_passes_block_and_cli_is_sandbox(self):
        text = SOURCE.read_text()
        self.assertIn('prompt = add_video_tools_prompt(prompt, prepared)', text)
        self.assertIn('prepared = prepared_block(Path(workdir), video_name)', text)
        with open(os.path.join(EVAL_DIR, 'config.yaml')) as f:
            cmd = yaml.safe_load(f)['agents']['deepseek']['cmd']
        self.assertEqual(Path(cmd).name, 'sandboxed_npx')
        self.assertIn('yaml.safe_load(f)["agents"]["deepseek"]["cmd"]', text)

    def test_launcher_uses_v2_answer_tools(self):
        text = (HERE / 'expanded_evaluation_v3.py').read_text()
        self.assertIn("TOOL = ROOT / 'tools/video_mcp_expanded_v2'\n", text)
        self.assertIn("DEEPSEEK_VIDEO_TOOL_DIR=str(TOOL)", text)
        self.assertIn("VR_VIDEO_TOOL_DIR=str(TOOL)", text)
        self.assertIn("VR_EXTERNAL_REPORT=str(external.path)", text)
        self.assertIn("agent_evaluation_v3.py", text)
        self.assertTrue((TOOL / 'server.py').is_file())


if __name__ == '__main__':
    unittest.main()
