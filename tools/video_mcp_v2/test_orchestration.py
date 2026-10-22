"""Failure-path tests for v2 repairs, Slurm routing and specialist provenance."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch,MagicMock
from test_v2 import Fixture
from evidence_repair import run_repair_loop
from specialist_jobs import SpecialistJobs
from sam3_stage import file_sha256
from sam3_jobs import write_json


class RepairTests(Fixture):
    def test_default_keeps_initial_answer_without_followup(self):
        self.event('maybe','uncertain',next_check='Inspect the local contact')
        self.submit();trace=self.root/'trace';trace.mkdir()
        process=MagicMock(returncode=0);process.communicate.return_value=('ANSWER: 0','')
        with patch('evidence_repair.subprocess.Popen',return_value=process) as popen:
            raw,meta=run_repair_loop(['fake'],'question',self.root,trace,
                {'VR_LOGIC_REVIEW':'off','VR_SECOND_OPINIONS':'off'},60,'clip.mp4',
                lambda _:str(self.root/'session'/'log'),lambda _:None)
        self.assertEqual(popen.call_count,1);self.assertEqual(raw,'ANSWER: 0')
        self.assertEqual(meta['evidence_repair_count'],0)
        self.assertEqual(meta['evidence_gate']['status'],'accepted_with_uncertainty')

    def test_unchanged_evidence_stops_after_one_followup(self):
        self.event('maybe','uncertain',next_check='Inspect the local contact')
        self.submit();trace=self.root/'trace';trace.mkdir()
        process=MagicMock(returncode=0);process.communicate.return_value=('ANSWER: 0','')
        session=self.root/'session'/ 'session.v4.jsonl.zstd';session.parent.mkdir()
        with patch('evidence_repair.subprocess.Popen',return_value=process) as popen:
            raw,meta=run_repair_loop(['fake'],'question',self.root,trace,{'VR_LOGIC_REVIEW':'off','VR_SECOND_OPINIONS':'off'},
                60,'clip.mp4',lambda _:str(session),lambda _:None,max_repairs=3)
        self.assertEqual(popen.call_count,2);self.assertEqual(meta['evidence_gate']['reason'],'no_evidence_progress')
        self.assertEqual(raw,'ANSWER: 0')
    def test_reviewer_failure_keeps_productive_repair(self):
        self.event('maybe','uncertain',next_check='Inspect source');self.submit()
        trace=self.root/'trace';trace.mkdir();session=self.root/'session'/'session.v4.jsonl.zstd'
        process=MagicMock(returncode=0);process.communicate.return_value=('ANSWER: 0','')
        with patch('evidence_repair.subprocess.Popen',return_value=process) as popen,patch('logic_review.review_candidate',return_value=dict(status='error',mode='enforce')):
            _,meta=run_repair_loop(['fake'],'question',self.root,trace,{'VR_LOGIC_REVIEW':'enforce','VR_SECOND_OPINIONS':'off'},
                60,'clip.mp4',lambda _:str(session),lambda _:None,max_repairs=3)
        self.assertEqual(popen.call_count,2)
        self.assertEqual(meta['evidence_gate']['status'],'accepted_with_uncertainty')

    def test_failed_process_is_not_accepted_as_no_progress(self):
        self.event('maybe','uncertain',next_check='Inspect source');self.submit()
        trace=self.root/'trace';trace.mkdir()
        first=MagicMock(returncode=0);first.communicate.return_value=('ANSWER: 0','')
        failed=MagicMock(returncode=1);failed.communicate.return_value=('ANSWER: 0','')
        with patch('evidence_repair.subprocess.Popen',side_effect=[first,failed]):
            _,meta=run_repair_loop(['fake'],'question',self.root,trace,{'VR_LOGIC_REVIEW':'off','VR_SECOND_OPINIONS':'off'},
                60,'clip.mp4',lambda _:str(self.root/'session'/'log'),lambda _:None,max_repairs=3)
        self.assertEqual(meta['evidence_gate']['reason'],'harness_process_error')



class SpecialistJobTests(Fixture):
    def jobs(self):
        with patch.dict(os.environ,VR_SPECIALIST_JOB_ROOT=str(self.root/'cache'),VR_SPECIALIST_QUEUE_MODE='triple'):
            return SpecialistJobs(self.root,self.inspector)
    def model(self):
        return dict(model_id='m',repo_id='org/model',revision='a'*40,capability='object_state',
            pipeline='image-classification',local_path=str(self.root/'model'),files_sha256={})
    def test_three_profiles_and_completion(self):
        jobs=self.jobs(); commands=[]
        def submit(directory,record,args,env):
            commands.append((args,env));record.update(job_id=str(len(commands)+100),status='submitted')
        with patch('specialist_jobs.ModelBroker.resolve',return_value=self.model()),patch.dict(os.environ,VR_SPECIALIST_PYTHON=sys.executable,DEEPSEEK_API_KEY='test-key'),patch.object(jobs,'_submit_one',side_effect=submit),patch.object(jobs,'_command',return_value=subprocess.CompletedProcess([],0,'','')),patch.object(jobs,'_slurm_state',return_value=('PENDING',None)):
            response=jobs.submit('clip.mp4','m',0,2)
        self.assertEqual(len(commands),3)
        self.assertIn('--partition=pli-lc',commands[2][0]);self.assertIn('--exclusive',commands[2][0])
        self.assertTrue(all('DEEPSEEK_API_KEY' not in env for _,env in commands))
        key=response['request_id'];entry=jobs.root/key
        request=jobs.requests[key]['parameters'];result=entry/'pli'/'results';result.mkdir()
        (result/'predictions.json').write_text('[{"frame_index":0,"predictions":[]}]')
        write_json(result/'manifest.json',dict(status='complete',request=request,source_sha256=request['source_sha256'],
            results_sha256=file_sha256(result/'predictions.json'),note='Candidate only'))
        with patch.object(jobs,'_command',return_value=subprocess.CompletedProcess([],0,'','')),patch.object(jobs,'_slurm_state',return_value=('COMPLETED',None)):
            response=jobs.status(key)
        self.assertEqual(response['status'],'complete')
        self.assertEqual(jobs.result(response['results_path'])['predictions'][0]['frame_index'],0)
        self.assertNotIn('local_path',jobs.result(response['results_path'])['model'])
    def test_unknown_job_and_oversized_window(self):
        jobs=self.jobs()
        with self.assertRaises(ValueError):jobs.status('unknown')
        with patch('specialist_jobs.ModelBroker.resolve',return_value=self.model()):
            with self.assertRaises(ValueError):jobs.submit('clip.mp4','m',-1,20)


class ProfileTests(unittest.TestCase):
    def test_all_restricted_plugins_must_be_disabled(self):
        import yaml
        from verify_profile import verify, RESTRICTED
        entries=[dict(id=k,disabled=True) for k in RESTRICTED]+[dict(id='mcp-video')]
        self.assertTrue(verify(yaml.safe_dump(entries))['video_mcp'])
        entries[0]['disabled']=False
        with self.assertRaises(ValueError):verify(yaml.safe_dump(entries))


if __name__=='__main__':unittest.main()
