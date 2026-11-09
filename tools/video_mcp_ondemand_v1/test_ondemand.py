"""ondemand_v1: request protocol, leakage rule, answering tools, broker research/options and live merge staging."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'scripts/evaluation/inference'))
import capabilities as cap  # noqa: E402

QUESTIONS = [dict(question='How many times does the climber touch the lit holds with hands or feet?',
                  choices=[]),
             dict(question='Which direction does the camera pan after the red car stops?',
                  choices=['Pans to the left', 'Pans to the right', 'No camera movement'])]


class LeakRuleTests(unittest.TestCase):
    def test_question_wording_and_options_are_refused(self):
        self.assertIsNotNone(cap.leak_reason('Count how many times does the climber touch the lit holds', QUESTIONS))
        self.assertIsNotNone(cap.leak_reason('Tell me whether the camera pans to the left between 3 and 9 s', QUESTIONS))

    def test_a_measurement_need_passes(self):
        for need in ('Track both wrists and ankles of the person on the wall with a pose model, every frame, 0-30 s',
                     'Estimate camera rotation (yaw) per frame between 3 s and 9 s with a visual odometry model',
                     'Detect contact between a limb end and each illuminated hold, per frame'):
            self.assertIsNone(cap.leak_reason(need, QUESTIONS), need)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.queue = Path(self.tmp.name) / 'q'

    def tearDown(self):
        self.tmp.cleanup()

    def test_submit_status_and_terminal_states(self):
        with patch.dict(os.environ, VR_CAPABILITY_QUEUE=str(self.queue)):
            rid = cap.submit(cap.queue_dir(), 'research', dict(need='x' * 30))
        self.assertEqual(cap.status(self.queue, rid)['status'], 'queued')
        cap.set_status(self.queue, rid, status='options', options=[])
        self.assertEqual(cap.status(self.queue, rid, wait_seconds=5)['status'], 'options')
        with self.assertRaises(ValueError):
            cap.submit(self.queue, 'research', {}, request_id=rid)
        with self.assertRaises(ValueError):
            cap.status(self.queue, '../etc')


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); base = Path(self.tmp.name)
        self.workspace = base / 'ws'; self.workspace.mkdir()
        (self.workspace / 'clip.mp4').write_bytes(b'not a real video')
        self.queue = base / 'queue'
        self.env = patch.dict(os.environ, VR_CAPABILITY_QUEUE=str(self.queue)); self.env.start()
        import server
        self.server = server.create_server(self.workspace)

    def tearDown(self):
        self.env.stop(); self.tmp.cleanup()

    def call(self, name, **args):
        result = asyncio.run(self.server.call_tool(name, args))
        content = result[0] if isinstance(result, tuple) else result
        return json.loads(content[0].text)

    def test_tools_registered_alongside_v5_tools(self):
        names = {t.name for t in asyncio.run(self.server.list_tools())}
        self.assertTrue({'capability_request', 'capability_status', 'capability_acquire', 'capability_run',
                         'external_model_query', 'built_tool_run', 'sam3_submit'} <= names)
        doc = next(t.description for t in asyncio.run(self.server.list_tools()) if t.name == 'capability_request')
        self.assertIn('Do NOT include the question', doc)

    def test_request_acquire_flow(self):
        out = self.call('capability_request', video_path='clip.mp4',
                        need='Track every person on the court with a multi-object tracker, 0-20 s', start_seconds=0,
                        end_seconds=20)
        request = cap.read_json(self.queue / 'requests' / f"{out['request_id']}.json")
        self.assertEqual(request['workspace'], str(self.workspace.resolve()))
        self.assertNotIn('question', request)
        with self.assertRaises(Exception):   # no options yet
            self.call('capability_acquire', request_id=out['request_id'], option_id='M1')
        cap.set_status(self.queue, out['request_id'], status='options',
                       options=[dict(option_id='M1', kind='model', model='org/tracker'),
                                dict(option_id='A2', kind='advice')])
        with self.assertRaises(Exception):   # advice is not acquirable
            self.call('capability_acquire', request_id=out['request_id'], option_id='A2')
        acquired = self.call('capability_acquire', request_id=out['request_id'], option_id='M1')
        self.assertEqual(acquired['capability_id'], out['request_id'] + '-M1')
        self.assertEqual(cap.read_json(self.queue / 'requests' / f"{acquired['capability_id']}.json")['kind'], 'acquire')
        with self.assertRaises(Exception):   # not ready
            self.call('capability_run', capability_id=acquired['capability_id'], video_path='clip.mp4',
                      start_frame=0, end_frame=10)

    def test_request_needs_a_real_video_and_a_need(self):
        with self.assertRaises(Exception):
            self.call('capability_request', video_path='../outside.mp4', need='Track every person, 0-20 s, per frame')
        with self.assertRaises(Exception):
            self.call('capability_request', video_path='clip.mp4', need='short')


class BrokerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); base = Path(self.tmp.name)
        self.dataset = base / 'data'; self.dataset.mkdir()
        (self.dataset / 'v.mp4').write_bytes(b'video bytes')
        rows = [dict(video_path='v.mp4', question=q['question'], choices=q['choices'], answer='1', answer_type='mcq',
                     source_task='t') for q in QUESTIONS]
        (self.dataset / 'vstat_qa_clean.json').write_text(json.dumps(dict(data={'t': rows})))
        self.workspace = base / 'ws'; self.workspace.mkdir()
        (self.workspace / 'v.mp4').write_bytes(b'video bytes')
        self.queue = base / 'queue'
        import capability_broker_v1 as broker
        self.broker_module = broker
        with patch.object(broker.Broker, 'pipeline_settings', staticmethod(lambda: dict(download_config='d', inference_config='i'))):
            self.broker = broker.Broker(self.queue, self.dataset, 1)

    def tearDown(self):
        self.tmp.cleanup()

    def request(self, need):
        rid = cap.submit(self.queue, 'research', dict(workspace=str(self.workspace), video_path='v.mp4', need=need))
        return rid, self.queue / 'requests' / f'{rid}.json'

    def test_leaking_request_is_rejected_without_running_research(self):
        rid, path = self.request('Count how many times does the climber touch the lit holds')
        with patch.object(self.broker, 'stage') as stage:
            self.broker.handle(path)
        stage.assert_not_called()
        self.assertEqual(cap.status(self.queue, rid)['status'], 'rejected')

    def test_research_runs_on_the_need_and_returns_options(self):
        rid, path = self.request('Estimate camera yaw per frame with a visual odometry model, 3-9 s')
        report = dict(requirements=[dict(id='R1', fact_or_event_needed='yaw')], remaining_gaps=[],
                      requirement_plans=[dict(requirement_id='R1', status='build_custom_measurement',
                                              measurement_spec=dict(what='yaw')),
                                         dict(requirement_id='R2', status='use_current_tools', current_tools=['D4RT'])])

        def fake_stage(folder, name, argv, env):
            self.assertEqual(name, 'research')
            self.assertEqual(env['EXPANDED_INDICES'], '1')
            data = json.loads((Path(env['DATASET']) / 'vstat_qa_clean.json').read_text())
            text = data['data']['capability'][0]['question']
            self.assertIn('visual odometry', text)
            for q in QUESTIONS:
                self.assertNotIn(q['question'], text)
            self.assertFalse(Path(env['DATASET'], 'v.mp4').is_symlink())
            out = Path(env['VR_STAGE_OUT']); out.mkdir(parents=True)
            (out / 'reports.json').write_text(json.dumps([dict(status='complete', key='k', index=1, report=report)]))

        with patch.object(self.broker, 'stage', side_effect=fake_stage), \
             patch('model_downloads_v5.select', side_effect=ValueError('No selected shortlisted models.')), \
             patch.object(self.broker, 'cfg_download', return_value=False):
            self.broker.handle(path)
        state = cap.status(self.queue, rid)
        self.assertEqual(state['status'], 'options', state.get('reason'))
        self.assertEqual([o['kind'] for o in state['options']], ['build', 'advice'])

    def test_stage_failure_gives_a_terminal_failed_status(self):
        rid, path = self.request('Estimate camera yaw per frame with a visual odometry model, 3-9 s')
        with patch.object(self.broker, 'stage', side_effect=RuntimeError('research stage failed (exit 1)')):
            self.broker.handle(path)
        self.assertEqual(cap.status(self.queue, rid)['status'], 'failed')


class MergeStagingTests(unittest.TestCase):
    """A tool built mid-session joins the tools already in the workspace."""
    def test_built_tool_merges_into_existing_manifests(self):
        import stage_capability_v1 as staging
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            workspace = base / 'ws'; workspace.mkdir()
            video = workspace / 'v.mp4'; video.write_bytes(b'video bytes')
            source = hashlib.sha256(b'video bytes').hexdigest()
            question = dict(video_path='v.mp4', question='CAPABILITY NEEDED: yaw')
            key = hashlib.sha256(('v.mp4::' + question['question']).encode()).hexdigest()
            results = base / 'built'; results.mkdir()
            (results / 'script.py').write_text('print(1)\n')
            script_sha = hashlib.sha256(b'print(1)\n').hexdigest()
            tool = dict(status='validated', results_path=str(results), script_sha256=script_sha, spec_id='S1',
                        spec=dict(what='yaw'), verdict='useful', requirement_id='R1',
                        tool=dict(description='yaw', parameters={}, default_params={}, input_kinds=[]))
            handoff = base / 'handoff.json'
            handoff.write_text(json.dumps([dict(index=1, key=key, status='not_needed', models=[], source_sha256=source,
                                                trace_dir=None, requirements=[], remaining_gaps=[], built_tools=[tool])]))
            cap.write_json(workspace / 'external_models.json', dict(schema_version=1, question_key='real', models=[
                dict(model_id='Mold', model='org/old', status='available')], source_sha256=source, status='complete',
                requirements=[], remaining_gaps=[]))
            cap.write_json(workspace / 'built_tools.json', dict(schema_version=1, source_sha256=source, tools=[
                dict(tool_id='Bold', spec={}, script_path='built_tools/Bold/script.py')], not_built=[]))
            staged = staging.merge_stage(handoff, question, workspace, 'v.mp4')
            self.assertEqual(len(staged['tools']), 1)
            built = json.loads((workspace / 'built_tools.json').read_text())
            self.assertEqual({t['tool_id'] for t in built['tools']}, {'Bold', staged['tools'][0]['tool_id']})
            external = json.loads((workspace / 'external_models.json').read_text())
            self.assertEqual([m['model_id'] for m in external['models']], ['Mold'])
            self.assertEqual(external['question_key'], 'real')


if __name__ == '__main__':
    unittest.main()
