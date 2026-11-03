"""Offline integration/regression checks; no API calls, downloads or GPU submissions."""
import asyncio
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch,MagicMock
import numpy as np
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from video import VideoInspector
from video_evidence import EvidenceLedger
from events import EventLedger,compute,audit_events
from evidence_repair import check_evidence,run_repair_loop
from logic_review import build_packet,make_request,validate_review,call_json
from model_broker import ModelBroker
from sam3_stage import file_sha256
from track_analysis import analyze
from v2_preserve import preserve_v2


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        subprocess.run(['ffmpeg','-v','error','-nostdin','-f','lavfi','-i','testsrc=size=64x48:rate=10:duration=2',
            '-c:v','libx264','-pix_fmt','yuv420p','-threads','1',str(self.root/'clip.mp4')],check=True,capture_output=True)
        self.inspector=VideoInspector(self.root)
        self.evidence=EvidenceLedger(self.inspector); self.events=EventLedger(self.inspector,self.evidence)
        self.digest=file_sha256(self.root/'clip.mp4')
        self.contract()
    def tearDown(self): self.tmp.cleanup()
    def contract(self,kind='count'):
        return self.events.contract('clip.mp4',kind,'visible changes',0,19,'Count distinct visible changes',
            'Include a visible opening action, exclude pre-clip inferred causes','events')
    def observation(self,a=1,b=3):
        refs=[]
        for metadata,jpeg in self.inspector.inspect_frames('clip.mp4',frame_indices=list(range(a,b+1))):
            refs.append(self.evidence.register('clip.mp4','video_frames',metadata,jpeg)['inspection_id'])
        self.evidence.mark_batch('clip.mp4',refs)
        return self.events.observe('clip.mp4',a,b,'The source pattern moves across these frames')['observation_id']
    def event(self,eid='event1',decision='include',**kw):
        obs=self.observation()
        return self.events.resolve('clip.mp4',eid,1,3,'pattern','change',[obs],decision,
            'Pattern displacement','Could be a duplicate view','Compare before and after','One distinct change',**kw)
    def submit(self):
        return self.events.submit('clip.mp4','One included event','The source interval was inspected','count',confidence='high')
    def packet(self):
        self.event();self.submit()
        check=check_evidence(self.root,self.digest,'ANSWER: 1')
        return build_packet(self.root,self.digest,'How many changes?',check)


class EventTests(Fixture):
    def test_count_and_provenance(self):
        self.event();self.assertEqual(self.submit()['answer'],'1')
        check=check_evidence(self.root,self.digest,'ANSWER: 1')
        self.assertEqual(check['status'],'accepted'); self.assertFalse(check['recovery_requested'])
        wrong=check_evidence(self.root,self.digest,'ANSWER: 2')
        self.assertEqual(wrong['evidence_rating'],'invalid')
    def test_exclusions_and_duplicates_not_counted(self):
        self.event(); self.event('duplicate','exclude',duplicate_of='event1')
        self.assertEqual(self.submit()['answer'],'1')
        with self.assertRaises(ValueError): self.event('bad','include',duplicate_of='event1')
    def test_count_cannot_omit_included_or_supply_wrong_number(self):
        self.event()
        with self.assertRaises(ValueError): self.events.submit('clip.mp4','Count','Coverage','count',event_ids=[])
        with self.assertRaises(ValueError): self.events.submit('clip.mp4','Count','Coverage','count',answer='4')
    def test_changed_event_requires_explicit_reason(self):
        first=self.event()['event']; obs=first['observation_ids']
        with self.assertRaises(ValueError):
            self.events.resolve('clip.mp4','event1',1,3,'pattern','change',obs,'exclude','Duplicate','Other event','Compare','Same occurrence')
        self.events.resolve('clip.mp4','event1',1,3,'pattern','change',obs,'exclude','Duplicate','Other event','Compare','Same occurrence',revision_reason='Reinterpreted frames as duplicate')
    def test_stale_submission_detected(self):
        self.event();self.submit();self.event('second')
        self.assertTrue(audit_events(self.root,self.digest)['gaps'])
    def test_uncertainty_selects_one_check(self):
        self.event('maybe','uncertain',next_check='Inspect frames 0..4')
        self.submit()
        check=check_evidence(self.root,self.digest,'ANSWER: 0')
        self.assertEqual(check['targets'][0]['event_id'],'maybe');self.assertTrue(check['recovery_requested'])
    def test_no_audio_is_explicit(self):
        from audio_events import audio_candidates
        self.assertEqual(audio_candidates(self.inspector,'clip.mp4')['status'],'no_audio')
    def test_auto_refs_and_tamper(self):
        obs=self.observation(0,12)
        data=json.loads((self.root/'video_evidence.json').read_text())
        refs=data['entries'][obs]['inspection_ids'];self.assertEqual(len(refs),2)
        self.events.submit('clip.mp4','No events observed','Inspected sampled interval','count',observation_ids=[obs])
        (self.root/data['inspections'][refs[0]]['image_path']).write_bytes(b'changed')
        self.assertEqual(check_evidence(self.root,self.digest,'ANSWER: 0')['evidence_rating'],'invalid')
    def test_manual_mcq_without_events(self):
        self.events.contract('clip.mp4','mcq','pattern',0,19,'Choose visible state','Whole clip','choice',revision_reason='Different test task')
        obs=self.observation()
        result=self.events.submit('clip.mp4','Observed state matches option B','Source frames inspected',answer='B',observation_ids=[obs])
        self.assertEqual(result['answer'],'B');self.assertEqual(check_evidence(self.root,self.digest,'ANSWER: B')['status'],'accepted')
    def test_arithmetic(self):
        rows={'a':dict(value=1.25,decision='include'),'b':dict(value=.5,decision='include')}
        self.assertEqual(compute(rows,'sum',['a','b'],1),'1.8')
        self.assertEqual(compute(rows,'ratio',['a','b'],2),'2.50')
        self.assertEqual(compute(rows,'difference',['a','b'],2),'0.75')
        with self.assertRaises(ValueError):compute(rows,'count',['a','a'])
    def test_pending_specialist_blocks_answer(self):
        self.event();self.submit()
        (self.root/'specialist_requests.json').write_text(json.dumps(dict(requests=[dict(request_id='j',status='queued')])))
        check=check_evidence(self.root,self.digest,'ANSWER: 1')
        self.assertEqual(check['status'],'needs_repair');self.assertIn('specialist_status',check['hard_errors'][-1])
    def test_trace_preserves_events_and_broker(self):
        self.event();self.submit();trace=self.root/'trace';trace.mkdir()
        (self.root/'model_broker.json').write_text('{"history":[]}')
        result=preserve_v2(self.root,trace)
        self.assertEqual(result['event_summary'][self.digest]['events'],1)
        self.assertTrue((trace/'model_broker.json').exists())


class ReviewerTests(Fixture):
    def test_short_request_no_thinking(self):
        req=make_request(self.packet(),self.root,'deepseek-flash')
        self.assertEqual(req['thinking'],{'type':'disabled'});self.assertEqual(req['max_tokens'],16384)
        self.assertNotIn('output_config',req)
    def test_bad_finding_does_not_drop_valid_finding(self):
        packet=self.packet()
        valid=dict(category='other',premise_quote='One included event',entry_ids=packet['allowed_entry_ids'],
            inspection_ids=packet['allowed_inspection_ids'],counterexample='Two visible states might be one occurrence',
            answer_impact='Could change count',needed_check='Inspect a local source sequence')
        bad=dict(valid,inspection_ids=['invented'])
        result=validate_review(dict(verdict='unsupported',rationale='Check count',findings=[bad,valid]),packet)
        self.assertEqual(len(result['findings']),1);self.assertEqual(len(result['discarded_findings']),1)
        result=validate_review(dict(verdict='unsupported',rationale='Check count',findings=[bad]),packet)
        self.assertEqual(result['verdict'],'inconclusive')
    def test_transient_retry_once(self):
        response=dict(stop_reason='end_turn',content=[dict(type='text',text='{"ok":true}')],usage={'output_tokens':10})
        fail=subprocess.CompletedProcess([],1,'','ConnectionResetError')
        good=subprocess.CompletedProcess([],0,json.dumps(response),'')
        with patch('logic_review.subprocess.run',side_effect=[fail,good]) as p:
            result,usage,meta=call_json({}, {},time.monotonic()+30)
        self.assertTrue(result['ok']);self.assertEqual(p.call_count,2)
    def test_auth_not_retried(self):
        fail=subprocess.CompletedProcess([],1,'','HTTPError HTTP 401')
        with patch('logic_review.subprocess.run',return_value=fail) as p:
            with self.assertRaises(RuntimeError):call_json({}, {},time.monotonic()+30)
        self.assertEqual(p.call_count,1)
    def test_blind_derivations_and_adjudication(self):
        self.event();self.submit();check=check_evidence(self.root,self.digest,'ANSWER: 1')
        check['event_audit']['submission']['confidence']='low'
        responses=[({'answer':'1','rationale':'one state transition','needed_check':'unavailable'},{'output_tokens':3},{}),
                   ({'answer':'2','rationale':'two state transitions','needed_check':'frames 2-3'},{'output_tokens':4},{}),
                   ({'preferred':0,'reason':'Only one transition','needed_check':'unavailable'},{'output_tokens':2},{})]
        trace=self.root/'trace';trace.mkdir()
        from second_opinion import run
        with patch('second_opinion.call_json',side_effect=responses) as call:
            result=run(self.root,self.digest,'How many?',check,trace,{},time.monotonic()+90)
        self.assertEqual(result['usage']['output_tokens'],9)
        blind=json.loads(call.call_args_list[0].args[0]['messages'][0]['content'][0]['text'])
        self.assertNotIn('candidate_answer',blind);self.assertNotIn('events',blind)
        self.assertFalse(result['disagrees_with_candidate'])


class GeometryTests(Fixture):
    def results(self,frames=None):
        root=self.root/'tracks';root.mkdir(); frames=frames or [0,1,2,3,4]
        n=len(frames);p=np.zeros((2,n,2));p[0,:,0]=np.arange(n);p[1,:,0]=2
        vis=np.ones((2,n),bool)
        np.savez(root/'tracks.npz',uv_source=p,xyz_reference=np.pad(p,((0,0),(0,0),(0,1))),
            xyz_camera=np.pad(p,((0,0),(0,0),(0,1))),visibility=vis,visibility_logits=vis.astype(float),confidence_raw=vis.astype(float))
        (root/'manifest.json').write_text(json.dumps(dict(kind='d4rt_points',status='complete',source_sha256=self.digest,
            frame_indices=frames,timestamps_seconds=[i/10 for i in frames],tracks=[dict(track_id='a'),dict(track_id='b')],reference_frame=0)))
    def test_velocity_uses_seconds_and_closest_approach(self):
        self.results()
        out=analyze(self.inspector,'clip.mp4','tracks','a')
        self.assertAlmostEqual(out['candidates'][0]['speed'],10)
        out=analyze(self.inspector,'clip.mp4','tracks','a','closest_approach','b')
        self.assertEqual(out['candidates'][0]['frame_index'],2)
        self.assertEqual(out['candidates'][0]['distance'],0)
    def test_no_velocity_across_skipped_frames(self):
        self.results([0,2,4,6,8])
        self.assertEqual(analyze(self.inspector,'clip.mp4','tracks','a')['candidates'],[])
        self.assertEqual(len(analyze(self.inspector,'clip.mp4','tracks','a','discontinuities')['candidates']),4)
    def test_crossings(self):
        self.results()
        out=analyze(self.inspector,'clip.mp4','tracks','a','region_crossings',region=[1.5,-1,2.5,1])
        self.assertEqual([r['transition'] for r in out['candidates']],['entry','exit'])


class BrokerTests(unittest.TestCase):
    def test_rejects_free_queries_and_unknown_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker=ModelBroker(Path(tmp))
            with self.assertRaises(ValueError):broker.search('answers to volleyball dataset')
            with self.assertRaises(ValueError):broker.download('some/unknown-repo')
    def test_model_revision_and_download_limits(self):
        import types
        with tempfile.TemporaryDirectory() as tmp:
            broker=ModelBroker(Path(tmp));broker.root=Path(tmp)/'cache'
            info=types.SimpleNamespace(id='org/detector',sha='a'*40,downloads=10,library_name='transformers',card_data={'license':'mit'})
            api=MagicMock();api.list_models.return_value=[info];api.model_info.return_value=info
            with patch('huggingface_hub.HfApi',return_value=api):
                results=broker.search('object_detection')
            item=results['models'][0];self.assertEqual(item['revision'],'a'*40)
            info.siblings=[types.SimpleNamespace(rfilename='model.safetensors',size=500)]
            with patch('huggingface_hub.HfApi',return_value=api),patch.dict(os.environ,VR_MODEL_MAX_BYTES='100'):
                with self.assertRaises(ValueError):broker.download(item['model_id'])


class MCPTests(Fixture):
    def test_stdio_new_tools_and_counting(self):
        async def run():
            params=StdioServerParameters(command=sys.executable,args=[str(Path(__file__).with_name('server.py')),'--workspace',str(self.root)])
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();tools=await session.list_tools();names={t.name for t in tools.tools}
                    self.assertNotIn('video_evidence_record',names)
                    self.assertTrue({'question_contract','record_observation','resolve_event_candidate',
                        'submit_evidence_answer','track_query','video_audio_candidates',
                        'specialist_submit','model_repository_search','model_repository_files',
                        'model_repository_read','model_repository_follow','model_builder_submit',
                        'model_builder_status','model_builder_results'}<=names)
                    result=await session.call_tool('video_frames',dict(video_path='clip.mp4',frame_indices=list(range(13))))
                    self.assertFalse(result.isError,result)
                    result=await session.call_tool('record_observation',dict(video_path='clip.mp4',start_frame=0,end_frame=12,observation='Pattern visible'))
                    self.assertFalse(result.isError,result)
                    data=json.loads(result.content[0].text);self.assertEqual(len(data['inspection_ids']),2)
                    result=await session.call_tool('resolve_event_candidate',dict(video_path='clip.mp4',event_id='change',start_frame=0,end_frame=12,
                        actor='pattern',event_type='change',observation_ids=[data['observation_id']],decision='include',reason='Motion',
                        alternative='Duplicate',check='Source sequence',finding='One occurrence'))
                    self.assertFalse(result.isError,result)
                    result=await session.call_tool('submit_evidence_answer',dict(video_path='clip.mp4',derivation='One event',coverage='Visible interval',operation='count'))
                    self.assertFalse(result.isError,result);self.assertEqual(json.loads(result.content[0].text)['answer'],'1')
                    from test_counting_policy import summary
                    result=await session.call_tool('resolve_event_candidate',dict(video_path='clip.mp4',event_id='maybe',start_frame=0,end_frame=12,
                        actor='pattern',event_type='change',observation_ids=[data['observation_id']],decision='uncertain',reason='Hidden boundary',
                        alternative='Another occurrence',check='Source sequence',finding='Completion unresolved'))
                    self.assertFalse(result.isError,result)
                    result=await session.call_tool('submit_evidence_answer',dict(video_path='clip.mp4',
                        derivation='A second occurrence is plausible but remains uncertain',coverage='The boundary is hidden',
                        operation='count_estimate',count_summary=summary(1,2),no_further_check_reason='No alternative view',
                        revision_reason='Reviewed an additional candidate'))
                    self.assertFalse(result.isError,result)
                    estimated=json.loads(result.content[0].text)
                    self.assertEqual(estimated['answer'],'2')
                    self.assertEqual(estimated['submission']['included_count'],1)
                    self.assertEqual(estimated['submission']['unresolved_event_ids'],['maybe'])
                    self.assertEqual(estimated['submission']['answer_basis'],'estimate')
        asyncio.run(run())


if __name__=='__main__':unittest.main()
