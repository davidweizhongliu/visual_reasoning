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
        with self.assertRaisesRegex(ValueError,'Await requested'):audit_external(self.workspace,self.digest)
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
        self.assertTrue(list((trace/'model_builder_results').glob('*/predictions.json')))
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

    def test_existing_coverage_needs_no_job(self):
        result=self.reruns.submit('clip.mp4',self.model_id,0,4,1)
        self.assertTrue(result['reused']);self.assertEqual(self.submitted,[])
        self.assertTrue(self.external.catalog('clip.mp4')['models'][0]['rerun_available'])


if __name__=='__main__':unittest.main()
