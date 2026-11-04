"""Offline Slurm rerun tests: reuse, restarts, provenance, and evidence handoff."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_external_results as fixture
from external_results import ExternalResultsIndex, audit_external, preserve_external
from reruns import ExternalReruns, PreparedJobs, digest
from sam3_jobs import write_json
from sam3_stage import file_sha256


class RerunTests(fixture.Fixture):
    def setUp(self):
        super().setUp()
        self.jobroot=self.root/'jobs';self.parent=self.jobroot/'request1';self.build=self.parent/'build'
        self.build.mkdir(parents=True)
        self.adapter='import json\n# prepared predictions.json adapter\n'
        (self.build/'adapter.py').write_text(self.adapter)
        adapter_sha=file_sha256(self.build/'adapter.py')
        plan=dict(self.params,adapter_code=self.adapter,adapter_sha256=adapter_sha,repositories=[self.repo])
        plan.pop('plan_sha256');plan['plan_sha256']=digest(plan);self.plan=plan
        source=self.trace/'workspace'
        write_json(self.parent/'plan.json',plan)
        jobs=PreparedJobs(self.workspace,self.external.inspector)
        identity=dict(runner_sha256=file_sha256(jobs.tool_dir/'model_builder_worker.py'),
            sandbox_script_sha256=file_sha256(jobs.tool_dir/jobs.slurm_script))
        write_json(self.parent/'job.json',dict(identity=identity,builder={'VR_BUILDER_TOOL_DIR':str(jobs.tool_dir)}))
        write_json(source/'inference_selection.json',dict(settings={'job_root':str(self.jobroot),'queue_mode':'pli'}))
        write_json(source/'model_builder_requests.json',dict(requests=[dict(request_id='request1',status='complete',
            parameters={k:v for k,v in plan.items() if k!='adapter_code'},adapter_sha256=adapter_sha)]))
        build=fixture.json.loads((self.results/'build_manifest.json').read_text());build['adapter_sha256']=adapter_sha
        write_json(self.build/'build_manifest.json',build);write_json(self.results/'build_manifest.json',build)
        manifest=json.loads((self.results/'manifest.json').read_text());manifest.update(plan_sha256=plan['plan_sha256'],
            build_manifest_sha256=file_sha256(self.results/'build_manifest.json'))
        write_json(self.results/'manifest.json',manifest)
        ExternalResultsIndex(self.report).stage(self.question,self.workspace/'clip.mp4',self.workspace)
        self.model_id=self.external.catalog('clip.mp4')['models'][0]['model_id']
        self.reruns=ExternalReruns(self.workspace)
        self.submitted=[]
        def fake(directory,record,args,env):
            self.submitted.append(args)
            record.update(job_id='123',status='submitted')
        self.submit_patch=patch.object(PreparedJobs,'_submit_one',side_effect=fake)
        self.state_patch=patch.object(PreparedJobs,'_slurm_state',return_value=('PENDING',None))
        self.build_patch=patch.object(PreparedJobs,'_start_build',side_effect=AssertionError('must not rebuild'))
        for patcher in (self.submit_patch,self.state_patch,self.build_patch):patcher.start();self.addCleanup(patcher.stop)

    def submit(self):
        return self.reruns.submit('clip.mp4',self.model_id,5,15,2)

    def test_span_is_required_and_long_runs_need_a_reason(self):
        with self.assertRaises(TypeError):  # no default span
            self.reruns.submit('clip.mp4',self.model_id)
        import reruns as module
        with patch.object(module,'LONG_SPAN_FRAMES',3):
            with self.assertRaisesRegex(ValueError,'long run'):
                self.reruns.submit('clip.mp4',self.model_id,5,15,2)
            self.assertEqual(self.reruns.submit('clip.mp4',self.model_id,5,15,2,
                             span_reason='every hit in the rally must be measured')['status'],'queued')

    def finish(self,key):
        entry=self.jobroot/key;plan=json.loads((entry/'plan.json').read_text())
        output=entry/'results';output.mkdir()
        write_json(output/'predictions.json',dict(schema_version=1,output_description='Synthetic source frame measurement',
            records=[dict(frame_index=i,status='ok',data={'value':i}) for i in range(5,16,2)]))
        write_json(output/'manifest.json',dict(status='complete',source_sha256=self.digest,plan_sha256=plan['plan_sha256'],
            predictions_sha256=file_sha256(output/'predictions.json'),repositories=plan['repositories'],cached_artifacts=[],
            build_manifest_sha256=file_sha256(self.build/'build_manifest.json')))
        return output

    def test_reuses_prepared_build_and_deduplicates_after_restart(self):
        result=self.submit();self.assertEqual(result['status'],'queued')
        second=ExternalReruns(self.workspace).submit('clip.mp4',self.model_id,5,15,2)
        self.assertEqual(result['request_id'],second['request_id']);self.assertEqual(len(self.submitted),1)
        command=self.submitted[0];self.assertEqual(command[command.index('--build')+1],str(self.build))
        with self.assertRaisesRegex(ValueError,'pending rerun'):
            self.reruns.submit('clip.mp4',self.model_id,6,16,1)
        with self.assertRaisesRegex(ValueError,'has not finished'):audit_external(self.workspace,self.digest)
        trace=self.root/'pending-trace';trace.mkdir()
        preserve_external(self.workspace,trace)
        self.assertTrue((trace/'model_builder_requests.json').is_file())
        with self.assertRaisesRegex(ValueError,'Unknown rerun'):
            self.reruns.status('clip.mp4','0'*64,0)

    def test_completed_rerun_enters_normal_query_inspection_and_trace(self):
        key=self.submit()['request_id'];self.finish(key)
        result=ExternalReruns(self.workspace).status('clip.mp4',key,0)
        model_id=result['model_id'];self.assertNotEqual(model_id,self.model_id)
        page=self.external.query('clip.mp4',model_id)
        self.assertEqual([r['frame_index'] for r in page['records']],[5,7,9,11,13,15])
        self.external.inspect('clip.mp4',model_id,[5,9,15])
        self.assertEqual(audit_external(self.workspace,self.digest)['models'],2)
        repeat=self.reruns.status('clip.mp4',key,0);self.assertEqual(repeat['model_id'],model_id)
        self.assertEqual(len(self.external.catalog('clip.mp4')['models']),2)
        trace=self.root/'trace';trace.mkdir();preserve_external(self.workspace,trace)
        self.assertTrue((trace/'model_builder_requests.json').is_file())
        self.assertEqual(len(list((trace/'external_models').glob('*/raw/predictions.json'))),2)
        self.assertEqual(len(list((trace/'external_models').glob('*/overlays/overlay.mp4'))),2)
        manifest=self.workspace/'external_models.json'
        saved=json.loads(manifest.read_text());self.assertEqual(saved['models'][-1]['validation']['verdict'],'uncertain')

    def test_bad_intervals_build_drift_and_changed_results_rejected(self):
        for start,end,step in [(-1,4,1),(0,40,1),(2,1,1),(0,5,0),(True,5,1)]:
            with self.assertRaises(ValueError):self.reruns.submit('clip.mp4',self.model_id,start,end,step)
        original=(self.build/'adapter.py').read_text();(self.build/'adapter.py').write_text('changed')
        with self.assertRaisesRegex(ValueError,'adapter or plan changed'):self.submit()
        (self.build/'adapter.py').write_text(original)
        key=self.submit()['request_id'];output=self.finish(key)
        (output/'predictions.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'provenance mismatch'):self.reruns.status('clip.mp4',key,0)

    def local(self, outcome):
        """Run the rerun with the host GPU enabled; the fake launcher writes OUTCOME."""
        import subprocess
        launched, real_popen = [], subprocess.Popen
        def fake_popen(command, *args, **kwargs):
            if not any(str(c).endswith('run_local_gpu_job.sh') for c in command):
                return real_popen(command, *args, **kwargs)  # ffprobe etc. via subprocess.run
            entry = Path(command[5])  # flock --nonblock LOCK bash run_local_gpu_job.sh ENTRY ...
            launched.append(command)
            if outcome == 'complete':
                results = self.finish(entry.name)
                (entry/'local').mkdir(exist_ok=True); results.rename(entry/'local'/'results')
                (entry/'local.exit').write_text('0')
            elif outcome == 'oom':  # The worker caught the error and wrote a failed manifest.
                (entry/'local'/'results').mkdir(parents=True)
                write_json(entry/'local'/'results'/'manifest.json',
                           dict(status='failed', stage='run', error='OutOfMemoryError: CUDA out of memory'))
                (entry/'local.exit').write_text('1')
            else:
                (entry/'local.exit').write_text(str(outcome))
                (entry/'local.out').write_text('Traceback: ValueError: bad frame\n' if outcome == 1 else 'timed out\n')
        with patch.dict('os.environ', {'VR_LOCAL_GPU_MAX_SECONDS': '1800', 'CUDA_VISIBLE_DEVICES': '0'}), \
             patch('reruns.subprocess.Popen', side_effect=fake_popen), \
             patch.object(PreparedJobs, '_host_has_gpu', return_value=True), \
             patch.object(PreparedJobs, '_local_running', return_value=False):
            first = self.submit()
            return first, launched, ExternalReruns(self.workspace).status('clip.mp4', first['request_id'], 0)

    def test_rerun_runs_on_host_gpu_first(self):
        first, launched, result = self.local('complete')
        self.assertEqual(len(launched), 1); self.assertEqual(self.submitted, [])
        self.assertIn(str(self.build), launched[0])
        self.assertEqual(result['status'], 'complete'); self.assertNotEqual(result['model_id'], self.model_id)
        self.assertEqual(json.loads((self.jobroot/first['request_id']/'job.json').read_text())['status'], 'complete_local')

    def test_local_timeout_falls_back_to_slurm_but_code_errors_return(self):
        _, launched, result = self.local(124)
        self.assertEqual(len(self.submitted), 1); self.assertEqual(result['status'], 'queued')
        record = json.loads((self.jobroot/result['request_id']/'job.json').read_text())
        self.assertEqual(record['local_result'], dict(exit_code=124))

    def test_local_gpu_memory_failure_is_queued_on_slurm(self):
        _, _, result = self.local('oom')
        self.assertEqual(len(self.submitted), 1); self.assertEqual(result['status'], 'queued')

    def test_local_code_error_is_reported_not_queued(self):
        _, _, result = self.local(1)
        self.assertEqual(self.submitted, []); self.assertEqual(result['status'], 'failed')

    def test_catalog_states_partial_coverage(self):
        model=self.external.catalog('clip.mp4')['models'][0]
        frames=self.external.inspector.info('clip.mp4')['frame_count']
        self.assertEqual(model['coverage'],f'frames 0-4 every 1 of {frames} source frames; '
                         'other frames have no predictions until external_model_submit runs them')

    def test_chained_model_reruns_only_inside_its_input_coverage(self):
        manifest_path=self.workspace/'external_models.json';recipe_path=self.workspace/'external_model_recipes.json'
        recipes=json.loads(recipe_path.read_text())
        plan=recipes['recipes'][self.model_id]['plan'];plan['input_results']=[dict(request_id='tracker')]
        plan.pop('plan_sha256');plan['plan_sha256']=digest(plan)
        write_json(recipe_path,recipes)
        manifest=json.loads(manifest_path.read_text());manifest['recipes_sha256']=file_sha256(recipe_path)
        write_json(manifest_path,manifest)
        with self.assertRaisesRegex(ValueError,"consumes another model's predictions"):self.submit()
        self.assertEqual(self.reruns.submit('clip.mp4',self.model_id,1,3,1)['status'],'queued')

    def test_existing_coverage_needs_no_job(self):
        result=self.reruns.submit('clip.mp4',self.model_id,0,4,1)
        self.assertTrue(result['reused']);self.assertEqual(self.submitted,[])
        self.assertTrue(self.external.catalog('clip.mp4')['models'][0]['rerun_available'])


    def test_withdrawn_rerun_no_longer_blocks_the_audit(self):
        """v5: an agent can set aside a rerun it started that stays pending; the audit then stops waiting."""
        key = self.submit()['request_id']
        source = json.loads((self.workspace/'external_models.json').read_text())['source_sha256']
        with self.assertRaisesRegex(ValueError, 'external_model_withdraw'):
            audit_external(self.workspace, source)
        with self.assertRaisesRegex(ValueError, 'concrete reason'):
            self.reruns.withdraw('clip.mp4', key, 'no')
        result = ExternalReruns(self.workspace).withdraw('clip.mp4', key, 'Still queued after the wait budget; the '
                                                         'answer rests on the staged predictions instead.')
        self.assertTrue(result['withdrawn'])
        audit_external(self.workspace, source)                       # no longer pending
        status = ExternalReruns(self.workspace).status('clip.mp4', key, 0)
        self.assertEqual((status['status'], status['withdrawn']), ('failed', True))
        self.finish(key)                                             # a late result is never adopted
        self.assertNotIn('model_id', ExternalReruns(self.workspace).status('clip.mp4', key, 0))
        with self.assertRaisesRegex(ValueError, 'already finished'):
            self.reruns.withdraw('clip.mp4', key, 'Withdrawing a second time should be refused.')

    def test_local_failure_without_slurm_fails_clearly(self):
        with patch.dict('os.environ', VR_GPU_QUEUE='local'):
            _, _, result = self.local(124)
        self.assertEqual(self.submitted, []); self.assertEqual(result['status'], 'failed')
        self.assertIn('No Slurm on this host', json.dumps(result) + (self.jobroot/result['request_id']/'job.json').read_text())

if __name__=='__main__':unittest.main()
