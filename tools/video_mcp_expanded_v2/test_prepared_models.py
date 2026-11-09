"""v2: prepared models listed in the answering prompt and exposed as per-model MCP tools.

Uses a real completed answer trace (read only) copied into a temporary workspace."""
import asyncio
import glob
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import shared  # noqa: F401  (v2 tool paths)
from external_results import GUIDANCE, model_tool_names, prepared_models_prompt, usable_models, PROMPT_LIMIT
from server import create_server

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = sorted(glob.glob(str(ROOT / 'scripts/evaluation/results/expanded/agent_traces/'
                                     'vidx_rest_expanding_whisper_01_h1/q1/answer/0001__*/external_models.json')))
VIDEO = ROOT / 'datasets/video_index_v1_1/videos/dcc3546a5d0875b6b6f2c5f54730f728247b7685a5b6dad8955d66942a6f7bc3.mp4'


@unittest.skipUnless(EXAMPLE, 'example external_models.json not available')
class PreparedModelsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.workspace = Path(self.tmp.name)
        trace = Path(EXAMPLE[0]).parent
        shutil.copy2(EXAMPLE[0], self.workspace / 'external_models.json')
        self.manifest = json.loads((self.workspace / 'external_models.json').read_text())
        for folder in (trace / 'external_models').iterdir():
            model_id = folder.name.rsplit('__', 1)[1]
            model = next(m for m in self.manifest['models'] if m['model_id'] == model_id)
            destination = self.workspace / model['results_path']; destination.mkdir(parents=True)
            for name in model['files_sha256']:
                shutil.copy2(folder / 'raw' / name, destination / name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_prompt_block_lists_every_usable_model_bounded(self):
        text = prepared_models_prompt(self.workspace, frame_count=384)
        self.assertLessEqual(len(text), PROMPT_LIMIT)
        names = model_tool_names(usable_models(self.manifest))
        for model in usable_models(self.manifest):
            self.assertIn(model['model'], text)
            self.assertIn(names[model['model_id']] + '_query', text)
            self.assertIn('validation: ' + model['validation']['verdict'], text)
        self.assertIn('support or contradict', text)
        self.assertIn('measured outputs', text)
        self.assertNotIn('optional', GUIDANCE.lower())
        self.assertEqual(text, prepared_models_prompt(self.workspace, frame_count=384))  # deterministic
        print('\n--- prompt block (%d chars) ---\n%s' % (len(text), text))

    def test_tight_limit_keeps_obligation(self):
        text = prepared_models_prompt(self.workspace, limit=1500)
        self.assertLessEqual(len(text), 1500)
        self.assertIn('support or contradict', text)

    def test_no_models_no_requirement(self):
        manifest = dict(self.manifest, models=[])
        (self.workspace / 'external_models.json').write_text(json.dumps(manifest))
        text = prepared_models_prompt(self.workspace)
        self.assertIn('No prepared external model is usable', text)
        self.assertNotIn('Before answering', text)
        self.assertEqual(prepared_models_prompt(self.workspace / 'missing'), '')

    def test_per_model_tools_registered(self):
        server = create_server(self.workspace)
        tools = {t.name: t for t in asyncio.run(server.list_tools())}
        names = model_tool_names(usable_models(self.manifest))
        self.assertTrue(names)
        for model in usable_models(self.manifest):
            for suffix in ('_query', '_inspect'):
                tool = tools[names[model['model_id']] + suffix]
                self.assertIn(model['model'], tool.description)
                self.assertLessEqual(len(tool.name), 64)
        for generic in ('external_model_catalog', 'external_model_query', 'external_model_inspect', 'prepared_models'):
            self.assertIn(generic, tools)
        listed = asyncio.run(server.call_tool('prepared_models', {}))
        self.assertIn(next(iter(names.values())) + '_inspect', json.dumps(listed, default=str))

    @unittest.skipUnless(VIDEO.is_file(), 'example source video not available')
    def test_dedicated_query_reads_bound_model_without_video_path(self):
        shutil.copy2(VIDEO, self.workspace / 'clip.mp4')
        server = create_server(self.workspace)
        model = usable_models(self.manifest)[0]
        stem = model_tool_names(usable_models(self.manifest))[model['model_id']]
        result = asyncio.run(server.call_tool(stem + '_query', {'limit': 2}))
        text = json.dumps(result, default=str)
        self.assertIn(model['model_id'], text)
        self.assertIn('matching_records', text)


if __name__ == '__main__':
    unittest.main()
