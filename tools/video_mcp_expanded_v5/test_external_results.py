"""Offline tests for prediction handoff, answering evidence and pipeline coverage."""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import shared
from external_results import ExternalResultsIndex, ExternalModels, audit_external, preserve_external, question_key
from evidence_repair import check_evidence
from events import EventLedger
from sam3_jobs import write_json
from sam3_stage import file_sha256
from server import create_server

ROOT=Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT/'scripts/evaluation/inference'))
from expanded_pipeline import inference_inputs, make_handoff
from expanded_evaluation import archive_failed


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.workspace=self.root/'answer';self.workspace.mkdir()
        video=self.workspace/'clip.mp4'
        subprocess.run(['ffmpeg','-v','error','-nostdin','-f','lavfi','-i','testsrc=size=64x48:rate=10:duration=2',
            '-c:v','libx264','-pix_fmt','yuv420p','-threads','1',str(video)],check=True,capture_output=True)
        self.digest=file_sha256(video)
        self.question=dict(video_path='clip.mp4',question='Which pattern is visible?',answer_type='mcq',choices=['pattern','other'],
            answer='B',source_task='fixture',video_id='clip',video_source='synthetic')
        self.trace=self.root/'inference';source=self.trace/'workspace';source.mkdir(parents=True)
        self.results=source/'model_builder_results/request1';self.results.mkdir(parents=True)
        self.repo=dict(repository_id='Q1',repo_id='example/model',revision='a'*40,kind='github')
        self.params=dict(source_sha256=self.digest,plan_sha256='b'*64,selected_repository_id='Q1',
            checkpoint='Generic model',cached_artifacts=[],prediction_contract=1,start_frame=0,end_frame=4,frame_step=1)
        write_json(source/'model_builder_requests.json',dict(requests=[dict(request_id='request1',status='complete',
            parameters=self.params,adapter_sha256='c'*64)]))
        write_json(self.results/'predictions.json',dict(schema_version=1,output_description='value is a synthetic measurement',
            records=[dict(frame_index=i,status='ok',data={'value':i}) for i in range(5)]))
        write_json(self.results/'build_manifest.json',dict(status='complete',repositories=[self.repo],
            adapter_sha256='c'*64,cached_artifacts=[]))
        self.predhash=file_sha256(self.results/'predictions.json')
        write_json(self.results/'manifest.json',dict(status='complete',source_sha256=self.digest,plan_sha256='b'*64,
            predictions_sha256=self.predhash,build_manifest_sha256=file_sha256(self.results/'build_manifest.json'),
            repositories=[self.repo],cached_artifacts=[]))
        self.model=dict(model='example/model',repository_id='Q1',checkpoint='Generic model',status='inferred',
            source_sha256=self.digest,predictions_sha256=self.predhash,results_path=str(self.results),
            validation=dict(request_id='request1',verdict='uncertain',observations='Some useful samples',
                limitations='Synthetic fixture',predictions_sha256=self.predhash))
        self.row=dict(index=1,key=question_key(self.question),status='complete',source_sha256=self.digest,
            models=[self.model],trace_dir=str(self.trace))
        self.report=self.root/'inference.json';write_json(self.report,[self.row])
        self.index=ExternalResultsIndex(self.report)
        self.index.stage(self.question,video,self.workspace)
        self.external=ExternalModels(self.workspace)
        self.model_id=self.external.catalog('clip.mp4')['models'][0]['model_id']

    def tearDown(self):self.tmp.cleanup()


class BridgeTests(Fixture):
    def test_wrong_question_video_and_pending_reports_rejected(self):
        other=dict(self.question,question='Another question')
        with self.assertRaises(KeyError):self.index.stage(other,self.workspace/'clip.mp4',self.workspace)
        changed=self.root/'other.mp4';changed.write_bytes(b'other')
        with self.assertRaises(ValueError):self.index.validate(self.question,changed)
        write_json(self.report,[dict(self.row,status='failed')])
        with self.assertRaises(ValueError):ExternalResultsIndex(self.report)

    def test_tampered_predictions_build_and_request_rejected(self):
        for name in ('predictions.json','build_manifest.json'):
            path=self.results/name; original=path.read_bytes();path.write_text('{}')
            with self.assertRaises(ValueError):self.index.validate(self.question,self.workspace/'clip.mp4')
            path.write_bytes(original)
        path=self.trace/'workspace/model_builder_requests.json';data=json.loads(path.read_text())
        data['requests'][0]['parameters']['checkpoint']='Wrong checkpoint';write_json(path,data)
        with self.assertRaises(ValueError):self.index.validate(self.question,self.workspace/'clip.mp4')

    def test_query_is_paginated_and_does_not_create_evidence(self):
        result=self.external.query('clip.mp4',self.model_id,limit=2)
        self.assertEqual(result['next_offset'],2);self.assertEqual(len(result['records']),2)
        self.assertFalse((self.workspace/'video_evidence.json').exists())
        with self.assertRaises(ValueError):self.external.inspect('clip.mp4',self.model_id,[12])

    def test_inspection_supports_existing_event_answer_and_preserves_provenance(self):
        pages=self.external.inspect('clip.mp4',self.model_id,[0,1,2]);refs=[m['inspection_id'] for m,_ in pages]
        events=EventLedger(self.external.inspector,self.external.evidence)
        events.contract('clip.mp4','mcq','pattern',0,19,'Choose visible pattern','Whole clip','letter')
        observation=events.observe('clip.mp4',0,2,'The displayed pattern matches option A',inspection_ids=refs)
        events.submit('clip.mp4','Observed source pattern','First three frames inspected',answer='A',
            observation_ids=[observation['observation_id']])
        checked=check_evidence(self.workspace,self.digest,'ANSWER: A')
        self.assertIn(checked['status'],{'accepted','accepted_with_uncertainty'})
        self.assertEqual(checked['external_models']['inspections'],len(refs))
        trace=self.root/'saved';trace.mkdir();saved=preserve_external(self.workspace,trace)
        folder=next((trace/'external_models').glob('*__'+self.model_id))
        self.assertTrue((folder/'raw/predictions.json').is_file())
        self.assertEqual(json.loads((folder/'raw/model.json').read_text())['model_id'],self.model_id)
        self.assertEqual(saved['saved'][0]['overlays'],'complete')
        self.assertTrue((folder/'overlays/overlay.mp4').stat().st_size>0)
        self.assertTrue(list((folder/'overlays').glob('sheet_*.jpg')))
        staged=self.workspace/'external_model_results'/self.model_id/'predictions.json';staged.write_text('{}')
        self.assertEqual(check_evidence(self.workspace,self.digest,'ANSWER: A')['status'],'needs_repair')

    def test_unusable_model_is_visible_but_disabled(self):
        row=deepcopy(self.row);row['models'][0]['validation']['verdict']='unusable';write_json(self.report,[row])
        ExternalResultsIndex(self.report).stage(self.question,self.workspace/'clip.mp4',self.workspace)
        self.assertEqual(self.external.catalog('clip.mp4')['models'][0]['status'],'unusable')
        with self.assertRaisesRegex(ValueError,'unusable'):self.external.query('clip.mp4',self.model_id)

    def test_server_retains_normal_tools_and_restricts_acquisition(self):
        async def check():
            names={t.name for t in await create_server(self.workspace).list_tools()}
            self.assertTrue({'external_model_catalog','external_model_query','external_model_inspect',
                'external_model_submit','external_model_status','external_model_logs','external_model_actor_series','external_model_actor_sheet','external_model_actor_review',
                'sam3_submit','d4rt_submit','record_observation','submit_evidence_answer','entity_ledger'}.issubset(names))
            self.assertFalse({'model_builder_submit','specialist_download','model_repository_search'} & names)
        asyncio.run(check())

    def test_answer_evaluator_handoff_without_api(self):
        # Exercise the real evaluation lifecycle with a local fake DSH process.
        # The fake uses the normal tools and produces evidence; it never reads labels.
        dataset=self.root/'dataset';dataset.mkdir()
        import shutil
        shutil.copy2(self.workspace/'clip.mp4',dataset/'clip.mp4')
        write_json(dataset/'vstat_qa_clean.json',{'data':{'fixture':[self.question]}})
        fake=self.root/'bin';fake.mkdir()
        program='''import sys,os
from pathlib import Path
sys.path.insert(0,os.environ['DEEPSEEK_VIDEO_TOOL_DIR'])
from external_results import ExternalModels
from events import EventLedger
w=Path.cwd();e=ExternalModels(w);m=e.catalog('clip.mp4')['models'][0]['model_id']
refs=[meta['inspection_id'] for meta,_ in e.inspect('clip.mp4',m,[0,1,2])]
events=EventLedger(e.inspector,e.evidence)
events.contract('clip.mp4','mcq','pattern',0,19,'Choose visible pattern','Whole clip','letter')
o=events.observe('clip.mp4',0,2,'Visible pattern supports A',inspection_ids=refs)
events.submit('clip.mp4','Visible source evidence','Sampled frames',answer='A',observation_ids=[o['observation_id']])
print('ANSWER: A')
'''
        executable=fake/'npx';executable.write_text('#!'+sys.executable+'\n'+program);executable.chmod(0o755)
        # The base evaluator reads its normal config; isolate outputs with a random tag.
        tag='offline_expanded_'+self.root.name.replace('-','_')
        env=dict(os.environ,PATH=str(fake)+':'+os.environ['PATH'],AGENT='deepseek',DEEPSEEK_VIDEO_TOOLS='1',
            DEEPSEEK_VIDEO_TOOL_DIR=str(ROOT/'tools/video_mcp_expanded_v5'),
            DEEPSEEK_VIDEO_PATCH=str(ROOT/'tools/video_mcp_v2/deepseek.patch.yml'),
            VR_VIDEO_PYTHON=sys.executable,VR_EXTERNAL_REPORT=str(self.report),
            DATASET=str(dataset),WORKERS='1',TIMEOUT='30',TAG=tag,RESULTS_SUBDIR='expanded_offline_tests',
            DSH_HOME=str(self.root/'sessions'),VR_SAM3_WAIT_SECONDS='0',VR_D4RT_WAIT_SECONDS='0',
            VR_LOGIC_REVIEW='off',VR_SECOND_OPINIONS='off',VR_EVIDENCE_MAX_REPAIRS='0')
        for key in ('VIDEO','TASKS','QGREP','LIMIT','EVAL_INDICES'):env.pop(key,None)
        result=subprocess.run([sys.executable,str(ROOT/'scripts/evaluation/inference/agent_evaluation_v5.py')],
            cwd=ROOT,env=env,capture_output=True,text=True,timeout=40)
        self.assertEqual(result.returncode,0,result.stderr[-3000:])
        output=ROOT/'scripts/evaluation/results/expanded_offline_tests'/f'agent_predictions_deepseek_{tag}.jsonl'
        self.addCleanup(output.unlink,missing_ok=True)
        self.addCleanup(shutil.rmtree,output.parent/'agent_traces'/f'deepseek_{tag}',ignore_errors=True)
        records=[json.loads(line) for line in output.read_text().splitlines()]
        self.assertIsNone(records[0]['error'],records[0].get('evidence_gate'))
        self.assertEqual(records[0]['prediction'],'A')
        self.assertEqual(records[0]['answer'],'B')
        self.assertTrue(records[0]['harness_v2']['external_models']['inspections'])

    def test_retry_archives_failed_rows_and_traces(self):
        traces=self.root/'traces';trace=traces/'0001';trace.mkdir(parents=True)
        (trace/'transcript.txt').write_text('old failed trace')
        predictions=self.root/'predictions.jsonl'
        failed=dict(index=1,key=self.question['video_path']+'::'+self.question['question'],error='timeout',trace_txt=str(trace/'transcript.txt'))
        predictions.write_text(json.dumps(failed)+'\n')
        archive_failed(predictions,[dict(key=question_key(self.question))],traces)
        self.assertEqual(predictions.read_text(),'')
        self.assertFalse(trace.exists())
        self.assertEqual(len(list((self.root/'retries').rglob('transcript.txt'))),1)

    def test_real_mcp_returns_external_predictions_and_source_images(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def check():
            parameters=StdioServerParameters(command=sys.executable,args=[str(ROOT/'tools/video_mcp_expanded_v5/server.py'),
                '--workspace',str(self.workspace)])
            async with stdio_client(parameters) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    result=await session.call_tool('external_model_catalog',{'video_path':'clip.mp4'})
                    self.assertFalse(result.isError)
                    result=await session.call_tool('external_model_inspect',{'video_path':'clip.mp4',
                        'model_id':self.model_id,'frame_indices':[0,1,2]})
                    self.assertFalse(result.isError)
                    self.assertTrue(any(item.type=='image' for item in result.content))
        asyncio.run(check())


class PipelineTests(unittest.TestCase):
    def test_questions_without_external_models_are_retained(self):
        probes=[dict(index=1,key='q1',source_sha256='hash',report=dict(requirements=[],remaining_gaps=['No suitable model']))]
        rows=make_handoff(probes,[],[],{})
        self.assertEqual(rows[0]['status'],'not_needed');self.assertEqual(rows[0]['remaining_gaps'],['No suitable model'])
        # A plan that wanted an external model, but got none, is not "not needed".
        probes[0]['report']['requirement_plans']=[dict(requirement_id='R1',status='test_external_candidates')]
        self.assertEqual(make_handoff(probes,[],[],{})[0]['status'],'no_model_selected')

    def test_partial_acquisition_preserves_blockers_and_completed_models(self):
        downloads=[dict(key='q1',status='blocked',models=[dict(repository_id='Q1',status='complete'),
            dict(repository_id='Q2',model='other/model',status='blocked',reason='Gated',next_action='Obtain access')])]
        projected=inference_inputs(downloads,{'q1'})
        self.assertEqual(len(projected[0]['models']),1)
        probes=[dict(index=1,key='q1',source_sha256='hash',report=dict(requirements=[]))]
        inferred=[dict(key='q1',status='complete',source_sha256='hash',trace_dir='/trace',models=[dict(repository_id='Q1',status='inferred')])]
        result=make_handoff(probes,downloads,inferred,{'q1':{'Q1','Q2'}})
        self.assertEqual(result[0]['status'],'blocked');self.assertEqual(len(result[0]['models']),2)
        with self.assertRaises(ValueError):make_handoff(probes,downloads,[],{'q1':{'Q1','Q2'}})

    def test_failed_or_missing_stage_cannot_silently_fall_back(self):
        with self.assertRaises(ValueError):inference_inputs([dict(key='q1',status='failed')],{'q1'})
        probe=dict(index=1,key='q1',source_sha256='hash',report=dict(requirements=[]))
        with self.assertRaises(ValueError):make_handoff([probe],[],[],{'q1':{'Q1'}})

    def test_full_pipeline_retains_no_model_questions_and_runs_both_graders(self):
        import argparse
        import expanded_pipeline as pipeline
        import model_downloads
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);evaluation=root/'evaluation';evaluation.mkdir()
            download_config=evaluation/'downloads.yaml'
            download_config.write_text('storage:\n  directory: models\n  max_gb: 500\n')
            inference_config=evaluation/'inference.yaml';inference_config.write_text('inference: {}\n')
            row=dict(index=1,key='a'*64,question='Fixture',video_path='clip.mp4')
            probe=dict(row,status='complete',source_sha256='b'*64,schema_version=4,
                quality_policy_version=model_downloads.QUALITY_POLICY_VERSION,
                workflow_version=model_downloads.WORKFLOW_VERSION,research_policy_version=model_downloads.RESEARCH_POLICY_VERSION,
                report=dict(requirements=[],external_candidates=[],remaining_gaps=[]))
            args=argparse.Namespace(tag='fixture',probe=None,downloads=None,inference=None)
            cfg=dict(dataset=str(root),workers=3,download_config=str(download_config),inference_config=str(inference_config),
                timeouts=dict(probe=30,download=30,inference=30,answer=30),grading=dict(strict=True,mra=True))
            called=[]
            def fake(argv,**kwargs):
                name=Path(argv[1]).name;called.append(name)
                if name=='expanded_probe.py':
                    target=evaluation/'results/requirements_probe/fixture_probe';target.mkdir(parents=True)
                    write_json(target/'reports.json',[probe])
                elif name=='expanded_evaluation.py':
                    handoff=Path(argv[argv.index('--inference')+1])
                    self.assertEqual(json.loads(handoff.read_text())[0]['status'],'not_needed')
                return subprocess.CompletedProcess(argv,0)
            with patch.object(pipeline,'EVAL',evaluation),patch.object(pipeline.subprocess,'run',side_effect=fake):
                pipeline.execute(args,cfg,[row],root/'pipeline')
            self.assertEqual(called,['expanded_probe.py','expanded_evaluation.py','grade.py','grade_lmms_eval.py'])
            self.assertEqual(json.loads((root/'pipeline/pipeline.json').read_text())['status'],'complete')

    def test_root_keeps_every_stage_in_one_folder(self):
        import argparse
        import expanded_pipeline as pipeline
        import model_downloads
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);evaluation=root/'evaluation';evaluation.mkdir()
            download_config=evaluation/'downloads.yaml'
            download_config.write_text('storage:\n  directory: models\n  max_gb: 500\n')
            inference_config=evaluation/'inference.yaml';inference_config.write_text('inference: {}\n')
            row=dict(index=1,key='a'*64,question='Fixture',video_path='clip.mp4')
            probe=dict(row,status='complete',source_sha256='b'*64,schema_version=4,
                quality_policy_version=model_downloads.QUALITY_POLICY_VERSION,
                workflow_version=model_downloads.WORKFLOW_VERSION,research_policy_version=model_downloads.RESEARCH_POLICY_VERSION,
                report=dict(requirements=[],external_candidates=[],remaining_gaps=[]))
            run=root/'run/q1'
            args=argparse.Namespace(tag='fixture',probe=None,downloads=None,inference=None,root=run)
            cfg=dict(dataset=str(root),workers=3,download_config=str(download_config),inference_config=str(inference_config),
                timeouts=dict(probe=30,download=30,inference=30,answer=30),grading=dict(strict=True,mra=True))
            seen={}
            def fake(argv,**kwargs):
                name=Path(argv[1]).name;seen[name]=dict(env=kwargs['env'].get('VR_STAGE_OUT'),argv=[str(a) for a in argv])
                if name=='expanded_probe.py':
                    target=Path(kwargs['env']['VR_STAGE_OUT']);target.mkdir(parents=True)
                    write_json(target/'reports.json',[probe])
                return subprocess.CompletedProcess(argv,0)
            with patch.object(pipeline,'EVAL',evaluation),patch.object(pipeline.subprocess,'run',side_effect=fake):
                pipeline.execute(args,cfg,[row],run)
            self.assertEqual(seen['expanded_probe.py']['env'],str(run/'research'))
            self.assertEqual(seen['expanded_evaluation.py']['env'],str(run/'answer'))
            self.assertIsNone(seen['grade.py']['env'])
            self.assertEqual(seen['grade.py']['argv'][-1],str(run/'answer/agent_predictions_deepseek_fixture.jsonl'))
            self.assertFalse((evaluation/'results').exists())


if __name__=='__main__':unittest.main()
