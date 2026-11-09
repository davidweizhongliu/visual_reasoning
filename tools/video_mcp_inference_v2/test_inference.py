"""Offline integration tests: no paid API, network downloads, or Slurm submissions."""
import asyncio
import base64
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

# Finished jobs would start a background env-store linker inside each test's temporary folder.
os.environ['VR_MODEL_BUILDER_ENV_STORE'] = 'off'
from unittest.mock import MagicMock, patch

import bootstrap
from handoff import select, stage, verify_files
from inference_stage import InferenceStage
from model_builder_worker import build, cached_mounts, validate_predictions
from research import ProbeResearch
from server import create_server
from settings import config
from storage import atomic_json, digest


ADAPTER = '''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('video','output','start-frame','end-frame','frame-step','model-root'):
    p.add_argument('--'+name)
a=p.parse_args()
Path(a.output).write_text(json.dumps({'schema_version':1,'output_description':'test data',
 'records':[{'frame_index':i,'status':'ok','data':{'value':i},'overlay':[]}
 for i in range(int(a.start_frame),int(a.end_frame)+1,int(a.frame_step))]}))
# Output contract: predictions.json
'''


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.settings = config()
        self.settings.update(job_root=str(self.root/'jobs'), dataset=str(self.root/'dataset'),
                             queue_mode='pli', start_frame=0, end_frame=4, frame_step=1)
        self.settings['download']['directory'] = str(self.root/'store')
        (self.root/'store').mkdir(); (self.root/'dataset').mkdir()
        video = self.root/'dataset/clip.mp4'
        subprocess.run(['ffmpeg','-v','error','-nostdin','-f','lavfi','-i','testsrc=size=64x48:rate=10:duration=2',
            '-c:v','libx264','-pix_fmt','yuv420p','-threads','1',str(video)],check=True,capture_output=True)
        self.source = self.root/'acquisition/workspace'; self.source.mkdir(parents=True)
        browser = ProbeResearch(self.source); data = browser._read()
        self.repo = browser._register(data,kind='github',repo_id='example/generic-model',revision='a'*40,
            capability='ball_tracking',url='https://github.com/example/generic-model')
        browser._save(data)
        with patch.object(browser,'_request_json',return_value={'encoding':'base64',
             'content':base64.b64encode(b'# Inference\nUse three RGB frames and source pixel output.').decode()}):
            self.doc = browser.read(self.repo['repository_id'],'README.md')
        checkpoint = self.root/'store/model.bin'; checkpoint.write_bytes(b'fixture checkpoint bytes')
        self.file = dict(filename='model.bin',local_path=str(checkpoint),bytes=checkpoint.stat().st_size,
                         sha256=digest(checkpoint),role='weights',source={'kind':'https','url':'https://example.org/model.bin'})
        self.model = dict(model=self.repo['repo_id'],repository_id=self.repo['repository_id'],repository=self.repo,
                          checkpoint='Generic checkpoint',status='complete',files=[self.file])
        atomic_json(self.source/'download_selection.json',dict(candidates=[dict(repository_id=self.repo['repository_id'],
            requirements=[dict(id='R1',description='track a target')])]))
        self.probe = self.root/'reports.json'
        atomic_json(self.probe,[dict(index=7,key='key7',status='complete',question='Inspect the motion',
            video_path='clip.mp4',source_sha256=digest(video),answer='GOLD_MUST_NOT_BE_COPIED')])
        self.downloads = self.root/'downloads.json'
        atomic_json(self.downloads,[dict(schema_version=1,index=7,key='key7',status='complete',
            models=[self.model],trace_dir=str(self.source.parent),probe_report=str(self.probe),probe_sha256=digest(self.probe))])
        self.row = select(self.downloads,self.settings)[0]
        self.workspace = self.root/'run/workspace'; stage(self.row,self.workspace)
        self.engine = InferenceStage(self.workspace)

    def tearDown(self): self.tmp.cleanup()

    smoke_status = 'complete'

    def submit(self):
        self.engine.frames([0,2,4])
        def fake(directory, record, args, env):
            record.update(job_id='123',status='submitted')
        def built(entry, record):
            (entry/'build').mkdir(); atomic_json(entry/'build/build_manifest.json',dict(status='complete'))
            (entry/'smoke/results').mkdir(parents=True)
            atomic_json(entry/'smoke/results/manifest.json',dict(status=self.smoke_status,stage='infer',error='smoke error'))
        with patch.object(self.engine.jobs,'_start_build',side_effect=built), \
             patch.object(self.engine.jobs,'_submit_one',side_effect=fake), \
             patch.object(self.engine.jobs,'_slurm_state',return_value=('PENDING',None)):
            return self.engine.submit(self.repo['repository_id'],ADAPTER,'Load documented checkpoint and keep frame indices',
                [dict(document_id=self.doc['document_id'],quote='Use three RGB frames and source pixel output.')])

    def complete(self):
        request = self.submit(); key = request['request_id']; self.key = key
        entry = self.engine.jobs.root/key; plan = json.loads((entry/'plan.json').read_text())
        output = entry/'results'; output.mkdir()
        value = dict(schema_version=1,output_description='fixture values in source frames',records=[
            dict(frame_index=i,status='ok',data={'value':i},
                 overlay=[dict(kind='point',xy=[10+i,20],track=1,score=0.9)]) for i in range(5)])
        atomic_json(output/'predictions.json',value)
        atomic_json(output/'manifest.json',dict(status='complete',source_sha256=self.row['source_sha256'],
            plan_sha256=plan['plan_sha256'],predictions_sha256=digest(output/'predictions.json'),repositories=[self.repo],note='fixture'))
        return key


class HandoffTests(Fixture):
    def test_validation_window_bounds_integration_runs(self):
        self.engine.settings.update(start_frame=0, end_frame=None, frame_step=1, validation_frames=0)
        self.assertEqual(self.engine.interval(), (0, 19, 1))  # whole 2 s clip at 10 fps
        with self.assertRaises(ValueError): self.engine.interval(start_frame=5)
        self.engine.settings['validation_frames'] = 4
        self.assertEqual(self.engine.interval(), (0, 3, 1))
        self.assertEqual(self.engine.interval(start_frame=10, frame_step=3), (10, 19, 3))
        self.assertEqual(self.engine.interval(start_frame=18), (18, 19, 1))  # clipped at the last frame
        for bad in (dict(start_frame=20), dict(start_frame=-1), dict(frame_step=0), dict(start_frame=1.5)):
            with self.assertRaises(ValueError): self.engine.interval(**bad)
        self.assertEqual(self.engine.catalog()['validation_frames'], 4)

    def test_defaults_and_no_gold_handoff(self):
        self.assertEqual(config()['workers'],3)
        self.assertEqual(config()['download']['max_bytes'],500_000_000_000)
        self.assertNotIn('GOLD_MUST_NOT_BE_COPIED',(self.workspace/'inference_selection.json').read_text())
        self.assertEqual(select(self.downloads,self.settings,index=7)[0]['models'][0]['model'],self.repo['repo_id'])
        with self.assertRaises(ValueError): select(self.downloads,self.settings,models=['other/model'])

    def test_changed_checkpoint_and_symlink_rejected(self):
        p=Path(self.file['local_path']); original=p.read_bytes(); p.write_bytes(b'changed')
        with self.assertRaises(ValueError): verify_files(self.model,self.settings)
        p.write_bytes(original); other=self.root/'outside.bin'; p.rename(other); p.symlink_to(other)
        with self.assertRaises(ValueError): verify_files(self.model,self.settings)

    def test_changed_video_and_report_rejected(self):
        video=Path(self.row['source_video']); original=video.read_bytes(); video.write_bytes(b'changed')
        with self.assertRaises(ValueError): select(self.downloads,self.settings)
        video.write_bytes(original); self.probe.write_text('[]')
        with self.assertRaises(ValueError): select(self.downloads,self.settings)

    def test_resume_preserves_workspace_and_rejects_changed_inputs(self):
        marker=self.workspace/'retained.txt'; marker.write_text('keep')
        stage(self.row,self.workspace); self.assertEqual(marker.read_text(),'keep')
        changed=deepcopy(self.row); changed['question']='changed'
        with self.assertRaises(ValueError): stage(changed,self.workspace)
        settings=deepcopy(self.settings); settings.update(workers=6,timeout=100000)
        stage(select(self.downloads,settings)[0],self.workspace)


class LifecycleTests(Fixture):
    def test_catalog_identifies_old_executor_for_failed_job_retry(self):
        request = self.submit()
        self.assertFalse(self.engine.catalog()['executor_versions']['requests'][0]['changed_since_submission'])
        path = self.engine.jobs.root / request['request_id'] / 'job.json'
        record = json.loads(path.read_text())
        record['identity']['sandbox_script_sha256'] = 'old-wrapper'
        atomic_json(path, record)
        versions = self.engine.catalog()['executor_versions']
        self.assertTrue(versions['requests'][0]['changed_since_submission'])
        self.assertNotEqual(versions['current']['sandbox_script_sha256'], 'old-wrapper')

    def test_submit_cache_plan_and_pending_resume_no_duplicate(self):
        result=self.submit(); key=result['request_id']
        plan=json.loads((self.engine.jobs.root/key/'plan.json').read_text())
        self.assertEqual(plan['cached_artifacts'][0]['sha256'],self.file['sha256'])
        self.assertEqual(plan['artifact_urls'],[]); self.assertTrue(plan['cached_only'])
        self.assertEqual(cached_mounts(plan),['--ro-bind',self.file['local_path'],'/cached/00000'])
        self.engine=InferenceStage(self.workspace)
        with patch.object(self.engine.jobs,'_slurm_state',return_value=('PENDING',None)), \
             patch.object(self.engine.jobs,'_submit_one') as submit:
            with self.assertRaisesRegex(ValueError,'still pending'):
                self.engine.submit(self.repo['repository_id'],ADAPTER,'Notes',[
                    dict(document_id=self.doc['document_id'],quote='Use three RGB frames and source pixel output.')])
            submit.assert_not_called()
            with self.assertRaisesRegex(ValueError,'pending'): self.engine.report()

    def test_completed_run_is_mounted_as_hash_checked_input(self):
        source = self.complete()
        citation = [dict(document_id=self.doc['document_id'],quote='Use three RGB frames and source pixel output.')]
        def built(entry, record):
            (entry/'build').mkdir(); atomic_json(entry/'build/build_manifest.json',dict(status='complete'))
            (entry/'smoke/results').mkdir(parents=True); atomic_json(entry/'smoke/results/manifest.json',dict(status='complete'))
        with patch.object(self.engine.jobs,'_start_build',side_effect=built), \
             patch.object(self.engine.jobs,'_submit_one',side_effect=lambda d,r,a,e:r.update(job_id='124',status='submitted')), \
             patch.object(self.engine.jobs,'_slurm_state',return_value=('PENDING',None)):
            with self.assertRaisesRegex(ValueError,'Unknown input request'):
                self.engine.submit(self.repo['repository_id'],ADAPTER+'# dependent\n','Notes',citation,input_requests=['f'*64])
            dependent = self.engine.submit(self.repo['repository_id'],ADAPTER+'# dependent\n','Notes',citation,
                                           input_requests=[source])
        plan = json.loads((self.engine.jobs.root/dependent['request_id']/'plan.json').read_text())
        [item] = plan['input_results']
        self.assertEqual((item['request_id'],item['output_description']),(source,'fixture values in source frames'))
        mounts = cached_mounts(plan)
        self.assertIn(f'/inputs/{source}/predictions.json', mounts)
        self.assertEqual(mounts[mounts.index(f'/inputs/{source}/predictions.json')-1], item['path'])
        Path(item['path']).write_text('{"tampered": true}')
        with self.assertRaisesRegex(ValueError,'Input predictions changed'): cached_mounts(plan)

    def test_smoke_failures_use_local_allowance_not_slurm_attempts(self):
        self.smoke_status = 'failed'; self.engine.frames([0,2,4])
        def built(entry, record):
            (entry/'build').mkdir(); atomic_json(entry/'build/build_manifest.json',dict(status='complete'))
            (entry/'smoke/results').mkdir(parents=True)
            atomic_json(entry/'smoke/results/manifest.json',dict(status='failed',stage='infer',error='smoke error'))
        def attempt(n):
            return self.engine.submit(self.repo['repository_id'],ADAPTER+f'# revision {n}\n','Notes',
                [dict(document_id=self.doc['document_id'],quote='Use three RGB frames and source pixel output.')])
        with patch.object(self.engine.jobs,'_start_build',side_effect=built), \
             patch.object(self.engine.jobs,'_submit_one') as submit:
            for n in range(self.settings['max_local_attempts']):  # More than the 3 Slurm attempts.
                result = attempt(n)
                self.assertEqual((result['status'],result['stage']),('failed','smoke'))
            with self.assertRaisesRegex(ValueError,'local build/smoke-test attempt limit'): attempt(99)
        submit.assert_not_called()

    def test_unseen_model_and_fabricated_document_rejected(self):
        with self.assertRaises(ValueError): self.engine.submit('Qunknown',ADAPTER,'Notes',[])
        with self.assertRaisesRegex(ValueError,'verbatim'):
            self.engine.submit(self.repo['repository_id'],ADAPTER,'Notes',[
                dict(document_id=self.doc['document_id'],quote='An invented inference instruction')])

    def test_results_inspection_validation_and_report(self):
        key=self.complete()
        result=self.engine.results(key,limit=2)
        self.assertEqual(result['next_offset'],2)
        with self.assertRaisesRegex(ValueError,'three'):
            self.engine.validation(key,'useful','looks correct','only samples',[])
        inspections=self.engine.inspect(key,[0,2,4]); refs=[m['inspection_id'] for m,_ in inspections]
        metadata=inspections[0][0]
        self.assertEqual(metadata['overlay_source'],['adapter'])
        self.assertEqual([f['items_drawn'] for f in metadata['frames']],[1,1,1])
        self.assertEqual(len(metadata['predictions']),3)
        self.engine.validation(key,'uncertain','Synthetic frames agree','Not a real model-quality test',refs)
        report=self.engine.report()
        self.assertEqual(report['status'],'complete')
        self.assertEqual(report['models'][0]['validation']['verdict'],'uncertain')
        self.assertEqual(report['models'][0]['record_count'],5)

    def test_json_configuration_is_readable_and_retained(self):
        with patch.object(self.engine.research,'_request_json',return_value={'encoding':'base64',
                'content':base64.b64encode(b'{"channels":3,"input_size":[288,512]}').decode()}):
            doc=self.engine.research.read(self.repo['repository_id'],'config.json')
        saved=self.engine.research._document(doc['document_id'])
        self.assertIn('channels',saved['content'])

    def test_tampered_output_rejected(self):
        key=self.complete(); (self.engine.jobs.root/key/'results/predictions.json').write_text('{}')
        with self.assertRaises(ValueError): self.engine.results(key)

    def test_blocker_is_not_inference_success(self):
        self.engine.blocked(self.repo['repository_id'],'Unsupported dependency','Document a compatible setup')
        self.assertEqual(self.engine.report()['status'],'blocked')

    def test_mcp_allowlist_and_schemas(self):
        async def check():
            server=create_server(self.workspace)
            tools={t.name:t for t in await server.list_tools()}
            names=set(tools)
            self.assertIn('model_inference_submit',names)
            self.assertIn('environment',tools['model_inference_submit'].inputSchema['properties'])
            self.assertIn('model_inference_inspect',names)
            self.assertFalse({'model_download_start','web_search','bash','submit_answer'} & names)
        asyncio.run(check())

    def test_environment_plan_reaches_executor_and_catalog(self):
        self.engine.frames([0,2,4])
        spec=dict(manager='conda',python='3.10',conda_packages=['numpy=1.26'],channels=['conda-forge'])
        def built(entry,record):
            (entry/'build').mkdir()
            atomic_json(entry/'build/build_manifest.json',dict(status='failed',error='fixture; no download'))
        with patch.object(self.engine.jobs,'_start_build',side_effect=built):
            response=self.engine.submit(self.repo['repository_id'],ADAPTER,'Use the documented Python environment',
                [dict(document_id=self.doc['document_id'],quote='Use three RGB frames and source pixel output.')],
                environment=spec)
        plan=json.loads((self.engine.jobs.root/response['request_id']/'plan.json').read_text())
        self.assertEqual(plan['environment']['manager'],'conda')
        self.assertEqual(plan['environment']['python'],'3.10')
        options=self.engine.catalog()['environment_options']
        self.assertFalse(options['inherits_base_packages'])
        self.assertIn('conda',options['managers'])


class WorkerTests(unittest.TestCase):
    def test_frame_coverage_and_finite_values(self):
        plan=dict(prediction_contract=1,start_frame=2,end_frame=6,frame_step=2)
        good=dict(schema_version=1,output_description='source pixels',records=[
            dict(frame_index=i,status='ok',data={}) for i in (2,4,6)])
        validate_predictions(good,plan)
        bad=deepcopy(good); bad['records'].pop()
        with self.assertRaises(ValueError): validate_predictions(bad,plan)
        bad=deepcopy(good); bad['records'][0]['data']['score']=float('nan')
        with self.assertRaises(ValueError): validate_predictions(bad,plan)
        bad=deepcopy(good); bad['records'][1].update(status='unavailable',reason='temporal edge')
        validate_predictions(bad,plan)

    def test_contract_two_requires_a_valid_overlay(self):
        plan=dict(prediction_contract=2,start_frame=0,end_frame=1,frame_step=1)
        value=dict(schema_version=1,output_description='source pixels',records=[
            dict(frame_index=0,status='ok',data={},overlay=[dict(kind='box',xyxy=[1,2,30,40],track='a'),
                dict(kind='keypoints',points=[[1,1],None,[3,3]],edges=[[0,2]]),dict(kind='line',points=[[0,0],[5,5]],closed=False)]),
            dict(frame_index=1,status='unavailable',reason='occluded',data={})])
        validate_predictions(value,plan)
        for broken in ([], [dict(kind='circle',xy=[1,1])], [dict(kind='box',xyxy=[5,5,1,1])],
                       [dict(kind='keypoints',points=[[1,1]],edges=[[0,3]])], [dict(kind='point',xy=[1,float('nan')])],
                       [dict(kind='point',xy=[1,1],colour='red')]):
            bad=deepcopy(value)
            if broken: bad['records'][0]['overlay']=broken
            else: del bad['records'][0]['overlay']
            with self.assertRaises(ValueError): validate_predictions(bad,plan)
        # Contract 1 results stay valid without an overlay.
        old=deepcopy(value); del old['records'][0]['overlay']
        validate_predictions(old,dict(plan,prediction_contract=1))

    def test_hf_source_snapshot_excludes_checkpoint_downloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); plan=root/'plan.json'
            atomic_json(plan,dict(repositories=[dict(kind='huggingface',repository_id='Q1',repo_id='example/model',revision='a'*40)],
                limits={'download_bytes':10000},cached_only=True,cached_artifacts=[],artifact_urls=[],
                requirement_files=[],packages=[],editable_repositories=[],adapter_code=ADAPTER))
            entries=[MagicMock(rfilename='config.json',size=10),MagicMock(rfilename='model.safetensors',size=99999999)]
            info=MagicMock(sha='a'*40,siblings=entries)
            with patch('huggingface_hub.HfApi') as api, patch('huggingface_hub.snapshot_download') as snapshot, \
                 patch('model_builder_worker.validate_torch_build',return_value={'status':'not_installed'}), \
                 patch('model_builder_worker.run',return_value=subprocess.CompletedProcess([],0,'','')):
                api.return_value.model_info.return_value=info
                build(plan,root/'build')
            self.assertEqual(snapshot.call_args.kwargs['allow_patterns'],['config.json'])


if __name__ == '__main__': unittest.main()
