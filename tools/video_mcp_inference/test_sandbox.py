"""Exercise the real sandbox with an interpreter outside its default mounts."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import bootstrap


class SandboxTests(unittest.TestCase):
    def test_relocated_python_with_broken_host_alias_and_venv_dependencies(self):
        root = bootstrap.ROOT
        runner = root / 'tools/video_mcp_v2/.venv/bin/python'
        base = root.parent / 'conda/envs/d4rt/bin/python'
        uv = root.parent / '.uv/bin/uv'
        if not shutil.which('bwrap') or not all(p.is_file() for p in (runner, base, uv)):
            self.skipTest('Local bubblewrap and builder Python environments required')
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
for name in ('video','output','start-frame','end-frame','frame-step','model-root'): p.add_argument('--'+name)
a=p.parse_args()
Path(a.output).write_text(json.dumps({'schema_version':1,'output_description':'sandbox fixture',
'records':[{'frame_index':0,'status':'ok','data':{'value':1}}]}))
'''
            plan = dict(repositories=[], limits={'download_bytes': 0}, cached_only=True,
                cached_artifacts=[], artifact_urls=[], requirement_files=[], packages=[],
                editable_repositories=[], adapter_code=adapter,
                adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest(),
                source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                start_frame=0, end_frame=0, frame_step=1, prediction_contract=1)
            plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
            (p / 'plan.json').write_text(json.dumps(plan))
            tool = root / 'tools/video_mcp_v2'
            script = tool / 'run_model_builder.sbatch'
            fixture_tool = p / 'tool'; fixture_tool.mkdir()
            # Require a package available only in the runner venv in both stages.
            worker = (tool / 'model_builder_worker.py').read_text().replace('import argparse',
                'import runner_fixture_marker\nassert runner_fixture_marker.VALUE == "venv dependency available"\nimport argparse', 1)
            (fixture_tool / 'model_builder_worker.py').write_text(worker)
            env = dict(PATH='/usr/bin:/bin', VR_BUILDER_TOOL_DIR=str(fixture_tool),
                VR_BUILDER_RUNNER_PYTHON=str(p / 'venv/bin/python'),
                VR_BUILDER_BASE_PYTHON=str(base), VR_BUILDER_UV=str(uv))
            old = p / 'old.sbatch'
            # Emulate /usr/licensed pointing into a filesystem hidden from bwrap:
            # the host alias works, but its sandbox counterpart is a broken link.
            broken_alias = script.read_text().replace('--tmpfs /tmp',
                f'--tmpfs /tmp --symlink /unmounted/licensed {p}')
            old_source = broken_alias.replace('--ro-bind "$runner_base_root" /runner_python',
                '--ro-bind "$runner_base_root" "$runner_base_root"')
            old_source = old_source.replace('# Online stage:',
                'runner_base_root="$("$VR_BUILDER_RUNNER_PYTHON" -c \'import sys; print(sys.base_prefix)\')"\n# Online stage:')
            old.write_text(old_source)
            fixed = p / 'fixed.sbatch'; fixed.write_text(broken_alias)
            for name, wrapper in [('old', old), ('fixed', fixed), ('real_venv', fixed)]:
                output = p / name / 'results'
                run_env = env
                if name == 'real_venv':
                    # Exercise the production venv, including its installed .pth
                    # hooks and the Hub dependency used by the trusted downloader.
                    (fixture_tool / 'model_builder_worker.py').write_text(
                        (tool / 'model_builder_worker.py').read_text().replace(
                            'import argparse', 'import huggingface_hub\nimport argparse', 1))
                    run_env = dict(env, VR_BUILDER_RUNNER_PYTHON=str(runner))
                result = subprocess.run(['bash', str(wrapper), '--plan', str(p / 'plan.json'),
                    '--video', str(video), '--output', str(output)], env=run_env,
                    capture_output=True, text=True, timeout=90)
                if name == 'old':
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Can't mkdir parents", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads((output / 'manifest.json').read_text())['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
