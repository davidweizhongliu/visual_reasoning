"""No paid calls, model downloads or GPU jobs. Transport/HF metadata are mocked."""
import asyncio
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from urllib.error import HTTPError
from email.message import Message

from acquisition import Artifact, Downloads
from storage import ModelStore, CapacityError, atomic_json, config, digest
from transport import ArtifactPolicy, Transport, drive_id
from server import create_server


@contextmanager
def body(raw=b'weights', declared=None, metadata=None):
    yield io.BytesIO(raw), declared, metadata or {'host': 'example.org'}


def competing_writer(settings, value, output):
    try:
        ModelStore(settings).acquire({'url': 'https://example.org/' + value}, value + '.pth',
                                    lambda: body(b'x'*25_000))
        output.put('complete')
    except CapacityError:
        output.put('capacity')


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = dict(directory=str(self.root/'models'), max_bytes=80_000)
        self.store = ModelStore(self.settings)

    def test_yaml_relative_path_and_decimal_capacity(self):
        path = self.root/'settings.yaml'
        path.write_text('storage:\n  directory: weights\n  max_gb: 500\n')
        value = config(path)
        self.assertEqual(value['max_bytes'], 500_000_000_000)
        self.assertEqual(value['directory'], str(self.root/'weights'))
        for bad in ('0', '-1', '.nan', 'true'):
            path.write_text(f'storage:\n  directory: weights\n  max_gb: {bad}\n')
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config(path)

    def test_reuse_checks_hash_and_never_fetches_again(self):
        first = self.store.acquire({'url': 'https://example.org/model.pth'}, 'model.pth', lambda: body())
        second = self.store.acquire(first['source'], 'model.pth', Mock(side_effect=AssertionError('network')))
        self.assertTrue(second['reused'])
        self.assertEqual(first['sha256'], second['sha256'])
        Path(first['local_path']).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'verification'):
            self.store.acquire(first['source'], 'model.pth', lambda: body())

    def test_declared_and_unknown_lengths_cannot_exceed_remaining_capacity(self):
        for declared in (100_000, None):
            with self.subTest(declared=declared), self.assertRaises(CapacityError):
                self.store.acquire({'url': 'https://example.org/large.pth'}, 'large.pth',
                                   lambda: body(b'x'*100_000, declared))
            self.assertFalse(list(self.store.root.rglob('.partial')))
            self.assertLessEqual(self.store.used(), self.store.maximum)

    def test_existing_files_and_interrupted_partials_count(self):
        self.store.root.mkdir()
        (self.store.root/'existing.pth').write_bytes(b'x'*55_000)
        (self.store.root/'.interrupted').write_bytes(b'x'*10_000)
        self.assertEqual(self.store.status()['used_bytes'], 65_000)
        with self.assertRaises(CapacityError):
            self.store.acquire({'url': 'https://example.org/new.pth'}, 'new.pth', lambda: body())
        self.assertEqual((self.store.root/'existing.pth').stat().st_size,55_000)

    def test_truncated_hash_mismatch_and_html_clean_up(self):
        for raw, declared, sha in [(b'x', 3, None), (b'x', None, '0'*64), (b'<html>login', None, None)]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.store.acquire({'url': 'https://example.org/a.pth'}, 'a.pth',
                                   lambda: body(raw,declared), expected_sha256=sha)
            self.assertFalse(list(self.store.root.rglob('a.pth')))
            self.assertFalse(list(self.store.root.rglob('.partial')))

    def test_symlinks_are_rejected(self):
        self.store.root.mkdir()
        (self.store.root/'escape').symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.store.status()

    def test_parallel_processes_share_one_capacity(self):
        # Two 25 KB payloads cannot both fit with their manifests in a 50 KB store.
        settings = dict(self.settings, max_bytes=50_000)
        ctx = multiprocessing.get_context('fork'); queue = ctx.Queue()
        processes = [ctx.Process(target=competing_writer,args=(settings,str(i),queue)) for i in range(2)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(10); self.assertEqual(process.exitcode,0)
        self.assertEqual(sorted([queue.get(timeout=2),queue.get(timeout=2)]), ['capacity','complete'])
        self.assertLessEqual(ModelStore(settings).used(),50_000)


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name)
        self.repo = dict(repository_id='Qtest',kind='github',repo_id='org/model',revision='a'*40,
                         capability='ball_tracking',url='https://github.com/org/model',metadata={})
        self.url = 'https://drive.google.com/file/d/1234567890abcdef/view'
        self.content = 'Use the indoor checkpoint model.pth. Download: ' + self.url
        self.doc = dict(document_id='Dtest', repository_id='Qtest', path='MODEL_ZOO.md',
                        url='https://github.com/org/model/blob/'+'a'*40+'/MODEL_ZOO.md',
                        content=self.content,links=[self.url],sha256=hashlib.sha256(self.content.encode()).hexdigest())
        atomic_json(self.workspace/'download_selection.json',dict(candidates=[dict(repository_id='Qtest',repository=self.repo)]))
        atomic_json(self.workspace/'model_repositories.json',dict(repositories={'Qtest':self.repo},documents={'Dtest':self.doc},history=[]))
        self.settings = dict(directory=str(self.workspace/'store'),max_bytes=100_000,network_timeout=3)
        self.service = Downloads(self.workspace,self.settings)
        self.artifact = dict(filename='model.pth',role='weights',document_id='Dtest',
            quote='Use the indoor checkpoint model.pth.',purpose='Indoor ball tracking',url=self.url)

    def test_documented_plan_download_report_round_trip(self):
        plan = self.service.plan('Qtest','indoor checkpoint','Matches the documented conditions',[self.artifact])
        with patch.object(self.service.transport,'open',side_effect=lambda url:body(b'actual weights',14)):
            self.service.start(plan['plan_id'])
            result = self.service.status(plan['plan_id'],20)
        self.assertEqual(result['status'],'complete')
        report = self.service.submit()
        self.assertEqual(report['models'][0]['model'],'org/model')
        self.assertFalse(report['inference_executed'])
        self.assertEqual(report['models'][0]['files'][0]['sha256'],hashlib.sha256(b'actual weights').hexdigest())

    def test_unselected_model_undocumented_url_false_quote_and_escape_are_rejected(self):
        for field,value in [('url','https://example.org/unseen.pth'),('quote','Fabricated documentation excerpt'),
                            ('filename','../../outside.pth'),('filename','manifest.json')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.service.plan('Qtest','checkpoint','fit',[dict(self.artifact,**{field:value})])
        with self.assertRaises(ValueError):
            self.service.plan('Qunknown','checkpoint','fit',[self.artifact])

    def test_failed_transfer_cannot_be_submitted_as_success(self):
        plan = self.service.plan('Qtest','checkpoint','fit',[self.artifact])
        with patch.object(self.service.transport,'open',side_effect=ValueError('not public')):
            self.service.start(plan['plan_id']); result = self.service.status(plan['plan_id'],20)
        self.assertEqual(result['status'],'failed')
        with self.assertRaises(ValueError):
            self.service.submit()
        self.service.blocked('Qtest','Access denied','Operator must arrange authorized access')
        self.assertEqual(self.service.submit()['status'],'blocked')

    def test_tampered_document_is_not_valid_download_provenance(self):
        data = self.service.research._read()
        data['documents']['Dtest']['content'] += '\nEdited after research'
        atomic_json(self.workspace/'model_repositories.json',data)
        with self.assertRaisesRegex(ValueError,'documentation changed'):
            self.service.plan('Qtest','checkpoint','fit',[self.artifact])

    def test_interrupted_worker_can_retry_saved_plan(self):
        plan = self.service.plan('Qtest','checkpoint','fit',[self.artifact])
        data = self.service._read();data['Qtest']['status']='running'
        atomic_json(self.service.path,data)
        self.assertEqual(self.service.status(plan['plan_id'])['status'],'interrupted')
        with patch.object(self.service.transport,'open',side_effect=lambda url:body()):
            self.service.start(plan['plan_id'])
            self.assertEqual(self.service.status(plan['plan_id'],20)['status'],'complete')

    def test_hf_metadata_pins_only_requested_files_and_verifies_lfs_hash(self):
        repo = dict(self.repo,kind='huggingface',url='https://huggingface.co/org/model')
        data = self.service.research._read(); data['repositories']['Qtest'] = repo
        atomic_json(self.workspace/'model_repositories.json',data)
        sha = hashlib.sha256(b'hf weights').hexdigest()
        file = Mock(rfilename='weights/model.safetensors',size=10,lfs={'sha256':sha})
        info = Mock(sha='a'*40,siblings=[file])
        artifact = dict(self.artifact,url=None,source_repository_id='Qtest',path=file.rfilename,
                        filename='model.safetensors')
        with patch('huggingface_hub.HfApi') as api:
            api.return_value.model_info.return_value=info
            plan = self.service.plan('Qtest','checkpoint','fit',[artifact])
        file = self.service._read()['Qtest']['artifacts'][0]
        self.assertIn('/resolve/'+'a'*40+'/',file['source']['url'])
        self.assertEqual(file['verified_sha256'],sha)
        self.assertEqual(file['expected_bytes'],10)

    def test_actual_mcp_schemas_expose_downloads_without_execution_tools(self):
        with patch('acquisition.config',return_value=self.settings):
            server = create_server(self.workspace)
        tools = asyncio.run(server.list_tools())
        names = {tool.name for tool in tools}
        self.assertIn('model_download_plan',names)
        self.assertIn('model_download_start',names)
        self.assertNotIn('web_search',names)
        self.assertFalse({'bash','specialist_submit','model_builder_submit','video_frames'} & names)
        schema = next(t.inputSchema for t in tools if t.name=='model_download_plan')
        self.assertIn('artifacts',schema['properties'])


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.transport = Transport(self.temp.name)

    def response(self, payload, kind='application/octet-stream'):
        response = io.BytesIO(payload); response.headers=Message()
        response.headers['Content-Type']=kind
        response.headers['Content-Length']=str(len(payload))
        return response

    def test_weight_urls_enabled_dataset_and_private_urls_still_blocked(self):
        policy = self.transport.policy
        policy.url('https://example.org/model.pth.tar')
        for url in ['https://example.org/datasets/model.pth','https://vision-x-nyu.github.io/vstat-site/',
                    'https://huggingface.co/datasets/team/data/resolve/main/model.bin',
                    'https://127.0.0.1/model.pth','https://example.org/clip.mp4']:
            with self.subTest(url=url), self.assertRaises(ValueError):
                policy.url(url)

    def test_google_drive_confirmation_preserves_file_identity(self):
        html = b'<form id="download-form" action="https://drive.usercontent.google.com/download"><input name="id" value="1234567890abcdef"><input name="confirm" value="t"></form>'
        opener=Mock(); opener.open.side_effect=[self.response(html,'text/html'),self.response(b'weights')]
        with patch('transport.build_opener',return_value=opener),patch.object(self.transport.policy,'public_address'):
            with self.transport.open('https://drive.google.com/file/d/1234567890abcdef/view') as (stream,size,meta):
                self.assertEqual(stream.read(),b'weights');self.assertEqual(size,7)
        url=opener.open.call_args_list[1].args[0].full_url
        self.assertIn('id=1234567890abcdef',url)
        self.assertIn('confirm=t',url)

    def test_redirect_drops_hf_credentials_and_blocks_private_targets(self):
        headers = Message();headers['Location']='https://cdn.example.org/model.bin'
        opener=Mock();opener.open.side_effect=[HTTPError('https://huggingface.co/a/b',302,'redirect',headers,None),self.response(b'weights')]
        with patch('transport.build_opener',return_value=opener),patch('huggingface_hub.get_token',return_value='fake-token'),\
             patch.object(self.transport.policy,'public_address'):
            with self.transport.open('https://huggingface.co/a/b/resolve/'+'a'*40+'/model.bin') as (stream,_,__):
                stream.read()
        self.assertIn('Authorization',opener.open.call_args_list[0].args[0].headers)
        self.assertNotIn('Authorization',opener.open.call_args_list[1].args[0].headers)
        headers.replace_header('Location','https://127.0.0.1/private.pth')
        opener.open.side_effect=[HTTPError('https://example.org/a',302,'redirect',headers,None)]
        with patch('transport.build_opener',return_value=opener),patch.object(self.transport.policy,'public_address'),self.assertRaises(ValueError):
            with self.transport.open('https://example.org/a.pth'):
                pass


class HandoffTests(unittest.TestCase):
    setUp = AcquisitionTests.setUp

    def runner(self):
        path=Path(__file__).resolve().parents[2]/'scripts/evaluation/inference/model_downloads.py'
        spec=importlib.util.spec_from_file_location('download_stage_runner',path)
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        return runner

    def test_probe_selection_rejects_legacy_and_excludes_conditional_by_default(self):
        runner=self.runner()
        trace=self.workspace/'probe_trace';(trace/'workspace').mkdir(parents=True)
        (trace/'workspace'/'model_repositories.json').write_text((self.workspace/'model_repositories.json').read_text())
        candidate=dict(repository_id='Qtest',repository=self.repo,decision='shortlist',requirement_ids=['R1'],
            rationale='Documented fit',weights_availability='available',inputs_and_outputs='frames to ball coordinates',
            training_domain_fit='supported',integration_or_retraining='none')
        # Conditional fit is tested by inference; it only needs documented weights and inference.
        runnable=dict(weights_status='available',weights_citations=['D1'],
                      inference_status='documented',inference_citations=['D1'])
        conditional=dict(candidate,repository_id='Qother',repository=dict(self.repo,repo_id='org/conditional'),
                         decision='conditional',quality=runnable)
        undocumented=dict(conditional,repository_id='Qnoweights',repository=dict(self.repo,repo_id='org/noweights'),
                          quality=dict(runnable,weights_status='unknown'))
        row=dict(key='question',index=74,status='complete',trace_dir=str(trace),schema_version=4,
            workflow_version=runner.WORKFLOW_VERSION,quality_policy_version=runner.QUALITY_POLICY_VERSION,
            research_policy_version=runner.RESEARCH_POLICY_VERSION,
            report=dict(requirements=[dict(id='R1',fact_or_event_needed='Ball trajectory')],
                        external_candidates=[candidate,conditional,undocumented]))
        path=self.workspace/'reports.json';atomic_json(path,[row])
        with patch.object(runner,'quality_for',return_value={'eligible':False}):
            # quality_for is not applied to conditional candidates.
            self.assertEqual([c['repository']['repo_id'] for c in
                              runner.select(path,include_conditional=True,models=['org/conditional'])[0]['candidates']],
                             ['org/conditional'])
        with patch.object(runner,'quality_for',return_value={'eligible':True}):
            selected=runner.select(path)
            self.assertEqual([c['repository']['repo_id'] for c in selected[0]['candidates']],['org/model'])
            self.assertEqual([c['repository']['repo_id'] for c in runner.select(path,include_conditional=True)[0]['candidates']],
                             ['org/model','org/conditional'])
            with self.assertRaises(ValueError):runner.select(path,models=['org/model','missing/model'])
            row['schema_version']=3;atomic_json(path,[row])
            with self.assertRaisesRegex(ValueError,'current quality'):runner.select(path)

    def test_handoff_copies_documents_but_no_video_or_answers(self):
        runner=self.runner()
        (self.workspace/'input.mp4').write_bytes(b'secret video')
        (self.workspace/'answers.json').write_text('{"answer": 99}')
        destination=self.workspace/'download_stage'
        row=dict(index=74,key='x',candidates=[dict(repository_id='Qtest',repository=self.repo)],
                 source_workspace=str(self.workspace))
        runner.stage(row,destination)
        self.assertEqual({p.name for p in destination.iterdir()},
                         {'model_repositories.json','download_selection.json'})


if __name__=='__main__':
    unittest.main()
