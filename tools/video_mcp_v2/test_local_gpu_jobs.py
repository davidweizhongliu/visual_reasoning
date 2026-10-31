"""SAM3/D4RT jobs on the submitting host's GPU, with Slurm fallback."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from sam3_jobs import Sam3Jobs, write_json

TOOL = Path(__file__).resolve().parent
ARGS = ['sbatch', '--parsable', '--chdir', '/entry', str(TOOL / 'run_sam3.sbatch'), '--video', 'in.mp4',
        '--output', '/entry/results']


class LocalGpuJobTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.entry = self.root / 'entry'; (self.entry / 'results').mkdir(parents=True)
        self.jobs = Sam3Jobs(self.root, Mock(), cache_root=self.root / 'jobs')
        self.jobs.queue_mode = 'pli'

    def dispatch(self, limit, gpu=True):
        record = dict(status='submitting', job_id=None)
        with patch.dict(os.environ, VR_LOCAL_GPU_MAX_SECONDS=str(limit), DEEPSEEK_API_KEY='secret'), \
             patch.object(self.jobs, '_host_has_gpu', return_value=gpu), \
             patch('sam3_jobs.subprocess.Popen') as popen, \
             patch.object(self.jobs, '_submit_one') as slurm:
            self.jobs._dispatch(self.entry, record, ARGS, dict(SAM3_TOOL_DIR=str(TOOL)))
        return record, popen, slurm

    def advance(self, record, exit_code=None, stderr='', manifest=None):
        if exit_code is not None:
            (self.entry / 'local.exit').write_text(str(exit_code))
        (self.entry / 'slurm.err').write_text(stderr)
        if manifest:
            write_json(self.entry / 'results/manifest.json', manifest)
        record['local_started'] = 0  # The launcher has exited.
        with patch.object(self.jobs, '_submit_one') as slurm:
            self.jobs._advance_local(self.entry, record, self.entry / 'results')
        return slurm

    def test_disabled_by_default_and_without_a_gpu(self):
        for limit, gpu in ((0, True), (600, False)):
            record, popen, slurm = self.dispatch(limit, gpu)
            popen.assert_not_called(); slurm.assert_called_once()

    def test_local_dispatch_runs_the_same_job_script_without_credentials(self):
        record, popen, slurm = self.dispatch(600)
        slurm.assert_not_called()
        command = popen.call_args.args[0]
        self.assertIn(str(TOOL / 'run_local_gpu_job.sh'), command)
        self.assertEqual(command[command.index(str(TOOL / 'run_sam3.sbatch')):], ARGS[4:])
        env = popen.call_args.kwargs['env']
        self.assertNotIn('DEEPSEEK_API_KEY', env); self.assertEqual(env['SAM3_TOOL_DIR'], str(TOOL))
        self.assertEqual((record['status'], record['dispatch']['args']), ('running_local', ARGS))

    def test_completed_local_result_is_used(self):
        record, _, _ = self.dispatch(600)
        slurm = self.advance(record, 0, manifest=dict(status='complete'))
        slurm.assert_not_called(); self.assertEqual(record['status'], 'complete_local')

    def test_timeout_missing_slot_or_resource_error_falls_back_to_slurm(self):
        for code, stderr in ((124, ''), (75, ''), (1, 'torch.OutOfMemoryError: CUDA out of memory'), (None, '')):
            with self.subTest(code=code):
                (self.entry / 'local.exit').unlink(missing_ok=True)
                record, _, _ = self.dispatch(600)
                slurm = self.advance(record, code, stderr)
                self.assertEqual(slurm.call_args.args[2], ARGS)  # Saved arguments, unchanged.
                self.assertEqual(slurm.call_args.args[3]['SAM3_TOOL_DIR'], str(TOOL))

    def test_caught_gpu_error_or_kill_retries_on_slurm_with_partial_output_set_aside(self):
        oom = dict(status='failed', error='OutOfMemoryError: CUDA out of memory. Tried to allocate 228.00 MiB')
        for code, manifest in ((1, oom), (137, dict(status='running'))):
            with self.subTest(code=code):
                (self.entry / 'results').mkdir(exist_ok=True)
                record, _, _ = self.dispatch(600)
                slurm = self.advance(record, code, manifest=manifest)
                self.assertEqual(slurm.call_args.args[2], ARGS)
                self.assertFalse((self.entry / 'results').exists())  # The Slurm run starts clean.
                aside = self.entry / record['local_result']['partial_output']
                self.assertEqual(json.loads((aside / 'manifest.json').read_text())['status'], manifest['status'])

    def test_failed_manifest_without_resource_error_is_final(self):
        record, _, _ = self.dispatch(600)
        slurm = self.advance(record, 1, manifest=dict(status='failed', error='ValueError: bad prompt'))
        slurm.assert_not_called(); self.assertEqual(record['status'], 'failed')
        self.assertTrue((self.entry / 'results/manifest.json').exists())

    def test_code_error_is_reported_without_slurm(self):
        record, _, _ = self.dispatch(600)
        slurm = self.advance(record, 1, 'ValueError: bad prompt')
        slurm.assert_not_called()
        self.assertEqual(record['status'], 'failed'); self.assertIn('exit code 1', record['error'])

    def test_launcher_enforces_slot_limit_and_records_exit_codes(self):
        slots = self.root / 'slots'; script = self.root / 'job.sbatch'
        script.write_text('echo "args: $*"; exit 3\n')
        # The slot/memory wait has its own budget (VR_LOCAL_GPU_WAIT_SECONDS), separate from the run limit.
        env = dict(os.environ, VR_LOCAL_GPU_SLOT_DIR=str(slots), VR_LOCAL_GPU_WAIT_SECONDS='2')
        run = lambda limit: subprocess.run(['bash', str(TOOL / 'run_local_gpu_job.sh'), str(self.entry), '1',
                                            str(limit), str(script), 'a', 'b'], env=env, capture_output=True, text=True)
        result = run(30)
        self.assertEqual((result.returncode, (self.entry / 'local.exit').read_text().strip()), (3, '3'))
        self.assertIn('args: a b', result.stdout)
        slots.mkdir(exist_ok=True)
        with open(slots / 'slot0', 'w') as held:  # Another job holds the only slot.
            import fcntl; fcntl.flock(held, fcntl.LOCK_EX)
            started = time.time(); result = run(2)
        self.assertEqual((result.returncode, (self.entry / 'local.exit').read_text().strip()), (75, '75'))
        self.assertGreaterEqual(time.time() - started, 2)

    def test_launcher_waits_for_free_gpu_memory(self):
        bin_dir = self.root / 'bin'; bin_dir.mkdir()
        fake = bin_dir / 'nvidia-smi'; fake.write_text('#!/bin/bash\ncat "$FAKE_FREE"\n'); fake.chmod(0o755)
        free = self.root / 'free'; script = self.root / 'job.sbatch'; script.write_text('exit 0\n')
        env = dict(os.environ, VR_LOCAL_GPU_SLOT_DIR=str(self.root / 'slots'), FAKE_FREE=str(free),
                   VR_LOCAL_MIN_FREE_GPU_MIB='20000', VR_LOCAL_GPU_WAIT_SECONDS='2',
                   PATH=f"{bin_dir}:{os.environ['PATH']}")
        run = lambda: subprocess.run(['bash', str(TOOL / 'run_local_gpu_job.sh'), str(self.entry), '2', '2',
                                      str(script)], env=env, capture_output=True, text=True)
        free.write_text('5000\n')
        result = run()
        self.assertEqual(result.returncode, 75); self.assertIn('Only 5000 MiB', result.stdout)
        free.write_text('30000\n')
        result = run()
        self.assertEqual(result.returncode, 0)
        self.assertIn('run limit 2s, wait limit 2s', result.stdout)
        self.assertEqual(result.returncode, 0); self.assertIn('with 30000 MiB free', result.stdout)


if __name__ == '__main__':
    unittest.main()
