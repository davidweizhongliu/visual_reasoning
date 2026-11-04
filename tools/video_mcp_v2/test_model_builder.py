"""Repository research, custom adapter, and queue-isolation regression tests."""
import base64
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

# Finished jobs would start a background env-store linker inside each test's temporary folder.
os.environ['VR_MODEL_BUILDER_ENV_STORE'] = 'off'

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

    def test_github_git_suffix_is_stripped(self):
        """Submodule links (github.com/owner/name.git) must pin owner/name: archive URLs 404 with .git."""
        from model_builder_worker import github_archive_url
        data=self.browser._read()
        repo=self.browser._register(data,kind='github',repo_id='princeton-vl/lietorch.git',revision='b'*40,
            capability='camera_pose',url='https://github.com/princeton-vl/lietorch.git')
        self.assertEqual(repo['repo_id'],'princeton-vl/lietorch')
        same=self.browser._register(data,kind='github',repo_id='princeton-vl/lietorch',revision='b'*40,
            capability='camera_pose',url='https://github.com/princeton-vl/lietorch')
        self.assertEqual(same['repository_id'],repo['repository_id'])
        hf=self.browser._register(data,kind='huggingface',repo_id='org/weights.git',revision='c'*40,
            capability='camera_pose',url='https://huggingface.co/org/weights.git')
        self.assertEqual(hf['repo_id'],'org/weights.git')  # only GitHub names are rewritten
        old_plan=dict(repo_id='princeton-vl/lietorch.git',revision='b'*40)
        self.assertEqual(github_archive_url(old_plan),
            'https://github.com/princeton-vl/lietorch/archive/'+'b'*40+'.zip')

    def test_follow_strips_git_suffix_from_submodule_link(self):
        repo=self.seed(); link='https://github.com/princeton-vl/lietorch.git'
        data=self.browser._read()
        data['documents']['D1']=dict(repository_id=repo['repository_id'],links=[link]); self.browser._save(data)
        calls=[]
        def api(url):
            calls.append(url); return {'default_branch':'main','sha':'d'*40}
        with patch.object(self.browser,'_request_json',side_effect=api):
            result=self.browser.follow('D1',link)
        followed=result.get('repository',result)
        self.assertEqual(followed['repo_id'],'princeton-vl/lietorch')
        self.assertTrue(all('lietorch.git' not in u for u in calls),calls)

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
            'stargazers_count':5,'description':'small object tracker'}
        with patch.object(self.browser,'_request_json',side_effect=[{'items':[item]}, {'sha':'b'*40}]) as request:
            result=self.browser.search('small_fast_object_tracking','github',1)
        self.assertEqual(result['repositories'][0]['revision'],'b'*40)
        self.assertIn('%22small%20object%22%20tracking%20in%3Aname%2Cdescription',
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
        infer(plan_path,build,self.root/'clip.mp4',self.root/'smoke',smoke_frames=2)
        self.assertEqual(json.loads((self.root/'smoke/predictions.json').read_text())['frames'],[1,2])
        self.assertEqual(json.loads((self.root/'smoke/manifest.json').read_text())['smoke_frames'],2)

    def jobs(self,queue_mode='triple'):
        with patch.dict(os.environ,VR_MODEL_BUILDER_JOB_ROOT=str(self.root/'jobs'),
                VR_MODEL_BUILDER_QUEUE_MODE=queue_mode,VR_VIDEO_PYTHON=sys.executable,
                VR_BUILDER_BASE_PYTHON=sys.executable,VR_BUILDER_UV=shutil.which('true')):
            return ModelBuilderJobs(self.root,self.inspector)

    def submit(self,jobs,build_status=None,smoke_status='complete',local='slurm'):
        """Submit with a fake local build; build_status None leaves it running.
        local: 'slurm' (too long for this host), 'complete', 'running', 'failed' (code
        error), 'timeout' or 'oom'."""
        repo=dict(repository_id='Q1',kind='github',repo_id='org/model',revision='a'*40,
            capability='ball_tracking',url='https://github.com/org/model',metadata={})
        def start(entry,record):
            record.update(build_attempt=record.get('build_attempt',0)+1,build_started=time.time())
            if build_status:
                (entry/'build').mkdir(exist_ok=True)
                write_json(entry/'build/build_manifest.json',dict(status=build_status,error='uv failed'))
            if build_status=='complete' and smoke_status:
                (entry/'smoke/results').mkdir(parents=True,exist_ok=True)
                write_json(entry/'smoke/results/manifest.json',dict(status=smoke_status,stage='infer',
                    error="AttributeError: `np.Inf` was removed in the NumPy 2.0 release."))
            if build_status=='complete' and smoke_status=='complete':
                (entry/'local/results').mkdir(parents=True,exist_ok=True)
                write_json(entry/'local/decision.json',dict(mode='slurm' if local=='slurm' else 'local',estimated_seconds=40))
                if local=='complete':
                    plan=json.loads((entry/'plan.json').read_text()); results=entry/'local/results'
                    (results/'predictions.json').write_text('{"records":[]}')
                    write_json(results/'manifest.json',dict(status='complete',source_sha256=plan['source_sha256'],
                        plan_sha256=plan['plan_sha256'],predictions_sha256=file_sha256(results/'predictions.json'),
                        repositories=plan['repositories'],note='local'))
                elif local in {'failed','timeout','oom'}:
                    error={'failed':'IndexError: too many indices for array','timeout':'Terminated',
                           'oom':'torch.OutOfMemoryError: CUDA out of memory'}[local]
                    write_json(entry/'local/results/manifest.json',dict(status='failed',stage='infer',error=error))
                    write_json(entry/'local/decision.json',dict(mode='local',estimated_seconds=40,
                                                                exit_code=124 if local=='timeout' else 1))
                    record['build_started']=0  # The detached process has exited.
        commands=[]
        def submit(directory,record,args,env):
            commands.append(args);record.update(job_id=str(100+len(commands)),status='submitted')
        with patch('model_builder_jobs.RepositoryBrowser.build_sources',return_value=([repo],[])),\
             patch.object(jobs,'_start_build',side_effect=start) as started,\
             patch.object(jobs,'_submit_one',side_effect=submit),\
             patch.object(jobs,'_command',return_value=subprocess.CompletedProcess([],0,'','')),\
             patch.object(jobs,'_slurm_state',return_value=('PENDING',None)):
            response=jobs.submit('clip.mp4','ball_tracking',['Q1'],ADAPTER,0,5)
        started.assert_called_once()
        return repo,response,commands

    def test_short_job_completes_locally_without_slurm(self):
        jobs=self.jobs('pli');_,response,commands=self.submit(jobs,'complete',local='complete')
        self.assertEqual((response['status'],commands),('complete',[]))
        self.assertTrue((self.root/response['results_path']/'predictions.json').is_file())
        record=json.loads((jobs.root/response['request_id']/'job.json').read_text())
        self.assertEqual((record['status'],record['results_relative']),('complete_local','local/results'))

    def test_local_full_run_in_progress_waits_without_slurm(self):
        _,response,commands=self.submit(self.jobs('pli'),'complete',local='running')
        self.assertEqual((response['status'],commands),('building',[]))

    def test_code_error_in_local_full_run_returns_without_slurm(self):
        _,response,commands=self.submit(self.jobs('pli'),'complete',local='failed')
        self.assertEqual(commands,[])  # It would fail identically after a queue wait.
        self.assertEqual((response['status'],response['stage']),('failed','full_run'))
        self.assertIn('IndexError',response['error'])

    def test_local_timeout_or_out_of_memory_falls_back_to_slurm(self):
        for local in ('timeout','oom'):
            with self.subTest(local=local):
                self.root=Path(tempfile.mkdtemp(dir=self.root))
                jobs=self.jobs('pli');_,response,commands=self.submit(jobs,'complete',local=local)
                self.assertEqual(len(commands),1)
                record=json.loads((jobs.root/response['request_id']/'job.json').read_text())
                self.assertEqual(record['local_run']['result'],'failed')

    def test_failed_local_build_never_submits_slurm(self):
        jobs=self.jobs();_,response,commands=self.submit(jobs,'failed')
        self.assertEqual(commands,[])
        self.assertEqual((response['status'],response['stage'],response['error']),('failed','build','uv failed'))

    def test_failed_smoke_test_returns_traceback_without_slurm(self):
        jobs=self.jobs();_,response,commands=self.submit(jobs,'complete','failed')
        self.assertEqual(commands,[])
        self.assertEqual((response['status'],response['stage']),('failed','smoke'))
        self.assertIn('np.Inf',response['error'])

    def test_changed_smoke_setting_creates_new_request(self):
        jobs=self.jobs();_,failed,_=self.submit(jobs,'complete','failed')
        jobs.smoke_frames=0
        _,retried,commands=self.submit(jobs,'complete',None)
        self.assertNotEqual(retried['request_id'],failed['request_id'])
        self.assertEqual(len(commands),3)  # Smoke disabled: submitted after the build.

    def test_v2_builder_tool_forwards_requires_cuda(self):
        tools={}
        class Server:
            def tool(self):
                return lambda function:tools.setdefault(function.__name__,function)
        from v2_tools import register_tools
        with patch('v2_tools.ModelBuilderJobs') as jobs:
            register_tools(Server(),self.inspector,MagicMock())
            tools['model_builder_submit']('clip.mp4','ball_tracking',['Q1'],ADAPTER,0,5,requires_cuda=True,
                                          environment={'manager':'uv','python':'3.10'})
        self.assertIs(jobs.return_value.submit.call_args.args[-1],True)
        self.assertEqual(jobs.return_value.submit.call_args.kwargs['environment'],{'manager':'uv','python':'3.10'})

    def test_completed_build_waits_for_running_smoke_test(self):
        jobs=self.jobs('pli');_,response,commands=self.submit(jobs,'complete',None)
        self.assertEqual((response['status'],commands),('building',[]))

    def test_smoke_and_local_runs_use_host_gpu_when_permitted_else_cpu(self):
        jobs=self.jobs('pli');entry=self.root/'entry';entry.mkdir()
        record=dict(smoke_frames=8,builder=dict(VR_BUILDER_TOOL_DIR='t',VR_BUILDER_RUNNER_PYTHON='r',
                                                VR_BUILDER_BASE_PYTHON='b',VR_BUILDER_UV='u'))
        def launched(requires_cuda,has_gpu):
            with patch('model_builder_jobs.subprocess.Popen') as popen,\
                 patch.object(jobs,'_host_has_gpu',return_value=has_gpu):
                jobs._start_build(entry,dict(record,requires_cuda=requires_cuda))
            command=popen.call_args.args[0]
            return command[command.index('--smoke-frames')+1],popen.call_args.kwargs['env']
        unrestricted={k:v for k,v in os.environ.items() if k!='CUDA_VISIBLE_DEVICES'}
        with patch.dict(os.environ,unrestricted,clear=True):
            for requires_cuda in (False,True):  # Host GPU available: used either way.
                frames,env=launched(requires_cuda,True)
                self.assertEqual(frames,'8');self.assertNotIn('CUDA_VISIBLE_DEVICES',env)
            frames,env=launched(False,False)  # No GPU: CPU.
            self.assertEqual((frames,env['CUDA_VISIBLE_DEVICES']),('8',''))
            self.assertEqual(launched(True,False)[0],'0')  # Skipped: CUDA required, no GPU.
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES='3'):
            frames,env=launched(False,True)
            self.assertEqual((frames,env['CUDA_VISIBLE_DEVICES']),('8','3'))  # Not GPU 0.
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''):  # This process may use no GPU.
            self.assertEqual(launched(True,True)[0],'0')
            self.assertEqual(launched(False,True)[1]['CUDA_VISIBLE_DEVICES'],'')
        with patch('model_builder_jobs.subprocess.Popen') as popen:
            jobs._start_build(entry,dict(record,smoke_frames=0))
        self.assertNotIn('--smoke-output',popen.call_args.args[0])

    def test_running_build_waits_then_submits_on_status_poll(self):
        jobs=self.jobs('pli');_,response,commands=self.submit(jobs)
        self.assertEqual((response['status'],commands),('building',[]))
        entry=jobs.root/response['request_id']
        with (entry/'build.lock').open('a') as held, \
             patch.object(jobs,'_submit_one') as submit:
            fcntl.flock(held,fcntl.LOCK_EX)  # The detached builder holds this lock.
            record=json.loads((entry/'job.json').read_text());record['build_started']=0
            write_json(entry/'job.json',record)
            started=time.monotonic()
            self.assertEqual(jobs.status(response['request_id'],wait_seconds=1)['status'],'building')
            self.assertGreaterEqual(time.monotonic()-started,1)  # Waits like a queued job.
            submit.assert_not_called()
        (entry/'build').mkdir();write_json(entry/'build/build_manifest.json',{'status':'complete'})
        (entry/'smoke/results').mkdir(parents=True);write_json(entry/'smoke/results/manifest.json',{'status':'complete'})
        def submitted(directory,record,args,env):
            commands.append(args);record.update(job_id='7',status='submitted')
        with patch.object(jobs,'_submit_one',side_effect=submitted),\
             patch.object(jobs,'_slurm_state',return_value=('PENDING',None)):
            self.assertEqual(jobs.status(response['request_id'])['status'],'queued')
        script_index=next(i for i,value in enumerate(commands[0]) if value.endswith('.sbatch'))
        self.assertEqual(commands[0][commands[0].index('--build',script_index)+1],str(entry/'build'))

    def test_build_killed_by_host_restarts_then_fails(self):
        jobs=self.jobs('pli');_,response,_=self.submit(jobs);entry=jobs.root/response['request_id']
        def stale():
            record=json.loads((entry/'job.json').read_text());record['build_started']=0
            write_json(entry/'job.json',record)
        with patch.object(jobs,'_start_build',side_effect=lambda e,r:r.update(
                build_attempt=r['build_attempt']+1,build_started=0)) as restart,\
             patch.object(jobs,'_submit_one') as submit:
            stale()
            for _ in range(jobs.build_attempts-1):
                self.assertEqual(jobs.status(response['request_id'])['status'],'building')
            failed=jobs.status(response['request_id'])
        self.assertEqual(restart.call_count,jobs.build_attempts-1);submit.assert_not_called()
        self.assertEqual((failed['status'],failed['stage']),('failed','build'))

    def test_local_build_process_is_detached_and_holds_lock(self):
        jobs=self.jobs('pli');entry=self.root/'entry';entry.mkdir()
        (entry/'build').mkdir();(entry/'build/stale').write_text('x')
        (entry/'build.sh').write_text(f'echo $$ > {entry}/pid\nsleep 30\n')
        record=dict(builder=dict(VR_BUILDER_TOOL_DIR='t',VR_BUILDER_RUNNER_PYTHON='r',
                                 VR_BUILDER_BASE_PYTHON='b',VR_BUILDER_UV='u'))
        jobs._start_build(entry,record)
        self.assertFalse((entry/'build').exists())
        record['build_started']=0;deadline=time.time()+10
        while not (entry/'pid').is_file() and time.time()<deadline:time.sleep(0.1)
        self.assertTrue(jobs._build_running(entry,record))
        # Emulate a host reboot: the builder's whole session dies at once.
        os.killpg(os.getpgid(int((entry/'pid').read_text())),signal.SIGKILL)
        deadline=time.time()+10
        while jobs._build_running(entry,record) and time.time()<deadline:time.sleep(0.1)
        self.assertFalse(jobs._build_running(entry,record))

    def test_completed_request_from_per_profile_build_layout_keeps_build_manifest(self):
        jobs=self.jobs();repo,response,_=self.submit(jobs,'complete')
        request_id=response['request_id'];entry=jobs.root/request_id
        shutil.rmtree(entry/'build')  # Submitted before builds moved to the login host.
        legacy=entry/'pli/build';legacy.mkdir(parents=True)
        write_json(legacy/'build_manifest.json',dict(status='complete',repositories=[repo]))
        plan=json.loads((entry/'plan.json').read_text());result=entry/'pli/results';result.mkdir(parents=True)
        (result/'predictions.json').write_text('{"events":[]}')
        write_json(result/'manifest.json',dict(status='complete',source_sha256=self.digest,
            plan_sha256=plan['plan_sha256'],predictions_sha256=file_sha256(result/'predictions.json'),
            build_manifest_sha256=file_sha256(legacy/'build_manifest.json'),repositories=[repo],note='candidate'))
        with patch.object(jobs,'_command',return_value=subprocess.CompletedProcess([],0,'','')),\
             patch.object(jobs,'_slurm_state',return_value=('COMPLETED',None)):
            done=jobs.status(request_id)
        copied=self.root/done['results_path']/'build_manifest.json'
        self.assertEqual(file_sha256(copied),file_sha256(legacy/'build_manifest.json'))

    def test_queue_race_shares_local_build_and_isolates_results(self):
        jobs=self.jobs();repo,response,commands=self.submit(jobs,'complete')
        self.assertEqual(len(commands),3)
        outputs=[];builds=set()
        for command in commands:
            script_index=next(i for i,value in enumerate(command) if value.endswith('.sbatch'))
            outputs.append(command[command.index('--output',script_index)+1])
            builds.add(command[command.index('--build',script_index)+1])
        self.assertEqual(len(set(outputs)),3)
        self.assertTrue(any('/pli_lc/results' in path for path in outputs))
        request_id=response['request_id'];entry=jobs.root/request_id
        self.assertEqual(builds,{str(entry/'build')})
        plan=json.loads((entry/'plan.json').read_text());result=entry/'pli/results';result.mkdir(parents=True)
        (result/'predictions.json').write_text('{"events":[]}')
        write_json(result/'manifest.json',dict(status='complete',source_sha256=self.digest,
            plan_sha256=plan['plan_sha256'],predictions_sha256=file_sha256(result/'predictions.json'),
            repositories=[repo],note='candidate'))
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
