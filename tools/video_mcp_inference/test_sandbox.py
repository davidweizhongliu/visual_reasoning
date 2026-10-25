"""Exercise the real sandbox with an interpreter outside its default mounts."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import bootstrap


def offline_available():
    try:
        return subprocess.run(['unshare', '--net', '--map-current-user', 'true'],
                              capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class SandboxTests(unittest.TestCase):
    def test_local_build_then_offline_slurm_job_with_relocated_python(self):
        root = bootstrap.ROOT
        runner = root / 'tools/video_mcp_v2/.venv/bin/python'
        base = root.parent / 'conda/envs/d4rt/bin/python'
        uv = root.parent / '.uv/bin/uv'
        if not shutil.which('bwrap') or not all(p.is_file() for p in (runner, base, uv)):
            self.skipTest('Local bubblewrap and builder Python environments required')
        if not offline_available():
            self.skipTest('Unprivileged network namespaces required to emulate compute nodes')
        prefix = subprocess.check_output([str(runner), '-c', 'import sys; print(sys.base_prefix)'], text=True).strip()
        with tempfile.TemporaryDirectory(prefix='inference-sandbox-test-', dir='/tmp') as tmp:
            p = Path(tmp)
            # Host Python works, but this absolute symlink target is hidden inside
            # the old sandbox. Reproduce a runtime mounted separately from /usr.
            (p / 'runtime').symlink_to(prefix, target_is_directory=True)
            (p / 'venv/bin').mkdir(parents=True)
            (p / 'venv/bin/python').symlink_to(p / 'runtime/bin/python')
            (p / 'venv/pyvenv.cfg').write_text(f'home = {p}/runtime/bin\ninclude-system-site-packages = false\n')
            site = Path(subprocess.check_output([str(p / 'venv/bin/python'), '-c',
                'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip())
            site.mkdir(parents=True)
            (site / 'runner_fixture_marker.py').write_text('VALUE = "venv dependency available"\n')
            video = p / 'input.mp4'
            video.write_bytes(b'synthetic input; fixture adapter does not decode video')
            adapter = '''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('video','output','start-frame','end-frame','frame-step','model-root','inputs'): p.add_argument('--'+name)
a=p.parse_args()
inputs=[json.loads(f.read_text())['marker'] for f in sorted(Path(a.inputs).glob('*/predictions.json'))] if a.inputs else []
Path(a.output).write_text(json.dumps({'schema_version':1,'output_description':'sandbox fixture',
'records':[{'frame_index':0,'status':'ok','data':{'value':1,'inputs':inputs}}]}))
'''
            plan = dict(repositories=[], limits={'download_bytes': 0}, cached_only=True,
                cached_artifacts=[], artifact_urls=[], requirement_files=[], packages=[],
                editable_repositories=[], adapter_code=adapter,
                adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest(),
                source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                start_frame=0, end_frame=0, frame_step=1, prediction_contract=1)
            plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
            (p / 'plan.json').write_text(json.dumps(plan))
            # The Slurm job sees a plan naming a GitHub repository. Building it there
            # needs DNS; compute nodes have none, so the job may only use the local build.
            offline_plan = dict(plan, repositories=[dict(repository_id='Qoffline', kind='github',
                repo_id='example/unreachable-model', revision='a' * 40, capability='tracking',
                url='https://github.com/example/unreachable-model', metadata={})])
            # Another run's predictions, mounted read-only for a dependent model.
            upstream = p / 'upstream_predictions.json'; upstream.write_text('{"marker": "upstream"}')
            offline_plan['input_results'] = [dict(request_id='c' * 64, path=str(upstream),
                bytes=upstream.stat().st_size, sha256=hashlib.sha256(upstream.read_bytes()).hexdigest())]
            (p / 'offline_plan.json').write_text(json.dumps(offline_plan))
            tool = root / 'tools/video_mcp_v2'
            fixture_tool = p / 'tool'; fixture_tool.mkdir()
            shutil.copy2(tool / 'model_environment.py', fixture_tool / 'model_environment.py')
            # Require a package available only in the runner venv in both stages.
            worker = (tool / 'model_builder_worker.py').read_text().replace('import argparse',
                'import runner_fixture_marker\nassert runner_fixture_marker.VALUE == "venv dependency available"\nimport argparse', 1)
            (fixture_tool / 'model_builder_worker.py').write_text(worker)
            env = dict(PATH='/usr/bin:/bin', VR_BUILDER_TOOL_DIR=str(fixture_tool),
                VR_BUILDER_RUNNER_PYTHON=str(p / 'venv/bin/python'),
                VR_BUILDER_BASE_PYTHON=str(base), VR_BUILDER_UV=str(uv))
            # Emulate /usr/licensed pointing into a filesystem hidden from bwrap:
            # the host alias works, but its sandbox counterpart is a broken link.
            def broken_alias(name):
                return (tool / name).read_text().replace('--tmpfs /tmp', f'--tmpfs /tmp --symlink /unmounted/licensed {p}')
            build_script = p / 'build.sh'; build_script.write_text(broken_alias('build_model_locally.sh'))
            fixed = p / 'fixed.sbatch'; fixed.write_text(broken_alias('run_model_builder.sbatch'))
            old_source = broken_alias('run_model_builder.sbatch').replace(
                '--ro-bind "$runner_base_root" /runner_python', '--ro-bind "$runner_base_root" "$runner_base_root"')
            old_source = old_source.replace('# Offline stage:',
                'runner_base_root="$("$VR_BUILDER_RUNNER_PYTHON" -c \'import sys; print(sys.base_prefix)\')"\n# Offline stage:')
            old = p / 'old.sbatch'; old.write_text(old_source)

            def build(name, run_env, plan_path=p / 'plan.json', smoke='complete'):
                # Local build, then the smoke test through the Slurm job's own offline script.
                output = p / name / 'build'
                result = subprocess.run(['bash', str(build_script), '--plan', str(plan_path),
                    '--output', str(output), '--smoke-output', str(p / name / 'smoke'), '--smoke-frames', '8',
                    '--offline-script', str(fixed), '--video', str(video),
                    '--local-output', str(p / name / 'local'), '--local-max-seconds', '60'],
                    env=dict(run_env, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True, timeout=300)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(json.loads((output / 'build_manifest.json').read_text())['status'], 'complete')
                manifest = json.loads((p / name / 'smoke/results/manifest.json').read_text())
                self.assertEqual(manifest['status'], smoke, manifest)
                if smoke == 'complete':  # A short job also completes its full interval locally.
                    self.assertEqual(json.loads((p / name / 'local/decision.json').read_text())['mode'], 'local')
                    full = json.loads((p / name / 'local/results/manifest.json').read_text())
                    self.assertEqual((full['status'], full['smoke_frames']), ('complete', 0))
                else:
                    self.assertFalse((p / name / 'local').exists())
                return output, manifest

            def job(name, wrapper, build_root, run_env):
                output = p / name / 'results'
                return output, subprocess.run(['unshare', '--net', '--map-current-user', 'bash', str(wrapper),
                    '--plan', str(p / 'offline_plan.json'), '--build', str(build_root),
                    '--video', str(video), '--output', str(output)],
                    env=run_env, capture_output=True, text=True, timeout=90)

            fixture_build, smoke = build('fixed', env)
            self.assertEqual(smoke['smoke_frames'], 8)
            # The legacy base has a real CUDA PyTorch installation. Its compiled
            # metadata must pass even though this sandbox exposes no GPU device.
            compatibility=json.loads((fixture_build/'torch_compatibility.json').read_text())
            self.assertEqual(compatibility['status'],'passed')
            self.assertTrue({'sm_80','sm_90'} <= set(compatibility['architectures']))
            # A broken adapter fails the smoke test with its traceback, before any queue.
            broken = adapter.replace('a=p.parse_args()', 'a=p.parse_args()\nimport numpy\nnumpy.Inf')
            broken_plan = dict(plan, adapter_code=broken, adapter_sha256=hashlib.sha256(broken.encode()).hexdigest())
            (p / 'broken_plan.json').write_text(json.dumps(broken_plan))
            _, smoke = build('broken', env, p / 'broken_plan.json', 'failed')
            self.assertIn('numpy', smoke['error'])
            output, result = job('fixed', fixed, fixture_build, env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((output / 'manifest.json').read_text())['status'], 'complete')
            self.assertEqual(json.loads((output / 'predictions.json').read_text())['records'][0]['data']['inputs'],
                             ['upstream'])
            self.assertNotIn('github.com', result.stdout + result.stderr)

            _, result = job('old', old, fixture_build, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Can't mkdir parents", result.stderr)

            # Exercise the production venv, including its installed .pth hooks and
            # the Hub dependency used by the trusted downloader.
            (fixture_tool / 'model_builder_worker.py').write_text(
                (tool / 'model_builder_worker.py').read_text().replace(
                    'import argparse', 'import huggingface_hub\nimport argparse', 1))
            real_env = dict(env, VR_BUILDER_RUNNER_PYTHON=str(runner))
            output, result = job('real_venv', fixed, build('real_venv', real_env)[0], real_env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((output / 'manifest.json').read_text())['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
