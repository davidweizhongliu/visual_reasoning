"""Repository research, custom adapter, and queue-isolation regression tests."""
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from model_builder_jobs import ModelBuilderJobs, validate_adapter
from model_builder_worker import infer, sha256, write_json
from repository_browser import RepositoryBrowser
from sam3_stage import file_sha256
from test_v2 import Fixture


ADAPTER = r'''
import argparse, json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--video'); p.add_argument('--output'); p.add_argument('--start-frame')
p.add_argument('--end-frame'); p.add_argument('--frame-step'); p.add_argument('--model-root')
a=p.parse_args()
Path(a.output).write_text(json.dumps({"frames":[int(a.start_frame),int(a.end_frame)],
 "video_exists":Path(a.video).is_file(),"predictions.json":"predictions.json"}))
'''


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.browser=RepositoryBrowser(self.root)
    def tearDown(self):self.tmp.cleanup()

    def seed(self):
        data=self.browser._read()
        repo=self.browser._register(data,kind='github',repo_id='org/model',revision='a'*40,
            capability='ball_tracking',url='https://github.com/org/model')
        self.browser._save(data);return repo

    def test_full_pinned_read_and_exact_link_follow_policy(self):
        repo=self.seed();readme=b'# Install\npip install -r requirements.txt\nhttps://huggingface.co/org/weights\n'
        with patch.object(self.browser,'_request_json',return_value={
                'encoding':'base64','content':base64.b64encode(readme).decode()}):
            result=self.browser.read(repo['repository_id'],'README.md')
        self.assertIn('pip install',result['content'])
        self.assertIn('https://huggingface.co/org/weights',result['links'])
        repos,urls=self.browser.build_sources([repo['repository_id']],result['links'])
        self.assertEqual(urls,result['links'])
        with self.assertRaises(ValueError):
            self.browser.build_sources([repo['repository_id']],['https://example.com/unseen'])
        with self.assertRaises(ValueError):
            self.browser.follow(result['document_id'],'https://github.com/other/unseen')

    def test_search_uses_fixed_capability_query(self):
        item={'full_name':'org/tracker','fork':False,'default_branch':'main',
            'stargazers_count':5,'description':'ball tracker'}
        with patch.object(self.browser,'_request_json',side_effect=[{'items':[item]}, {'sha':'b'*40}]) as request:
            result=self.browser.search('ball_tracking','github',1)
        self.assertEqual(result['repositories'][0]['revision'],'b'*40)
        self.assertIn('%22ball%20tracking%22%20computer%20vision%20in%3Aname%2Cdescription',
                      request.call_args_list[0].args[0])
        with self.assertRaises(ValueError):self.browser.search('volleyball-0002 answer','github',1)

    def test_huggingface_search_uses_task_term_and_pins_revision(self):
        item=MagicMock(id='org/action-model')
        info=MagicMock(sha='c'*40,downloads=12,library_name='transformers')
        api=MagicMock();api.list_models.return_value=[item];api.model_info.return_value=info
        with patch('huggingface_hub.HfApi',return_value=api):
            result=self.browser.search('action_recognition','huggingface',1)
        api.list_models.assert_called_once_with(search='action-recognition',sort='downloads',limit=3)
        self.assertEqual(result['repositories'][0]['revision'],'c'*40)

    def test_benchmark_repository_names_rejected(self):
        data=self.browser._read()
        with self.assertRaises(ValueError):
            self.browser._register(data,kind='github',repo_id='org/vstat-answer-key',revision='a'*40,
                capability='pose',url='https://github.com/org/vstat-answer-key')


class AdapterTests(Fixture):
    def test_network_import_rejected(self):
        with self.assertRaises(ValueError):validate_adapter(ADAPTER+'\nimport requests\n')
        self.assertEqual(len(validate_adapter(ADAPTER)),64)

    def test_offline_inference_contract(self):
        build=self.root/'build';(build/'venv/bin').mkdir(parents=True)
        os.symlink(sys.executable,build/'venv/bin/python')
        (build/'adapter.py').write_text(ADAPTER)
        write_json(build/'build_manifest.json',dict(status='complete',adapter_sha256=sha256(build/'adapter.py')))
        plan=dict(source_sha256=self.digest,plan_sha256='p',start_frame=1,end_frame=4,frame_step=1,repositories=[])
        plan_path=self.root/'plan.json';write_json(plan_path,plan);output=self.root/'result'
        infer(plan_path,build,self.root/'clip.mp4',output)
        prediction=json.loads((output/'predictions.json').read_text())
        self.assertEqual(prediction['frames'],[1,4]);self.assertTrue(prediction['video_exists'])

    def test_queue_race_uses_private_build_and_result_directories(self):
        repo=dict(repository_id='Q1',kind='github',repo_id='org/model',revision='a'*40,
            capability='ball_tracking',url='https://github.com/org/model',metadata={})
        with patch.dict(os.environ,VR_MODEL_BUILDER_JOB_ROOT=str(self.root/'jobs'),
                VR_MODEL_BUILDER_QUEUE_MODE='triple',VR_VIDEO_PYTHON=sys.executable,
                VR_BUILDER_BASE_PYTHON=sys.executable,VR_BUILDER_UV=shutil.which('true')):
            jobs=ModelBuilderJobs(self.root,self.inspector)
        commands=[]
        def submit(directory,record,args,env):
            commands.append(args);record.update(job_id=str(100+len(commands)),status='submitted')
        with patch('model_builder_jobs.RepositoryBrowser.build_sources',return_value=([repo],[])),\
             patch.object(jobs,'_submit_one',side_effect=submit),\
             patch.object(jobs,'_command',return_value=subprocess.CompletedProcess([],0,'','')),\
             patch.object(jobs,'_slurm_state',return_value=('PENDING',None)):
            response=jobs.submit('clip.mp4','ball_tracking',['Q1'],ADAPTER,0,5)
        self.assertEqual(len(commands),3)
        outputs=[]
        for command in commands:
            script_index=next(i for i,value in enumerate(command) if value.endswith('.sbatch'))
            outputs.append(command[command.index('--output',script_index)+1])
        self.assertEqual(len(set(outputs)),3)
        self.assertTrue(any('/pli_lc/results' in path for path in outputs))
        request_id=response['request_id'];entry=jobs.root/request_id
        plan=json.loads((entry/'plan.json').read_text());result=entry/'pli/results';result.mkdir(parents=True)
        (result/'predictions.json').write_text('{"events":[]}')
        write_json(result/'manifest.json',dict(status='complete',source_sha256=self.digest,
            plan_sha256=plan['plan_sha256'],predictions_sha256=file_sha256(result/'predictions.json'),
            repositories=[repo],note='candidate'))
        (entry/'pli/build').mkdir();write_json(entry/'pli/build/build_manifest.json',{'status':'complete'})
        with patch.object(jobs,'_command',return_value=subprocess.CompletedProcess([],0,'','')),\
             patch.object(jobs,'_slurm_state',return_value=('COMPLETED',None)):
            done=jobs.status(request_id)
        self.assertEqual(done['status'],'complete')
        self.assertEqual(jobs.result(done['results_path'])['predictions'],{'events':[]})
        audit=json.loads((self.root/'model_builder_requests.json').read_text())
        self.assertNotIn('adapter_code',json.dumps(audit))

    def test_bubblewrap_hides_workspace_and_network(self):
        if not shutil.which('bwrap'):self.skipTest('bubblewrap unavailable')
        command=['bwrap','--unshare-net','--ro-bind','/usr','/usr','--ro-bind','/bin','/bin',
            '--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64','--proc','/proc','--dev','/dev',
            '--tmpfs','/tmp','--dir','/work','--chdir','/work','/bin/sh','-c',
            'test ! -e /scratch/gpfs/KARTHIKN/dl3533/visual_reasoning && test ! -e /sys/class/net/eth0']
        subprocess.run(command,check=True,capture_output=True,timeout=20)


if __name__=='__main__':unittest.main()
