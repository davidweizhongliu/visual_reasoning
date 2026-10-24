"""Opt-in real installer tests; download small runtimes, never submit Slurm jobs.

VR_TEST_MODEL_ENVIRONMENTS=1 ../video_mcp_v2/.venv/bin/python -m unittest test_environment_sandbox -v
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import bootstrap
from model_environment import normalize_environment


@unittest.skipUnless(os.environ.get('VR_TEST_MODEL_ENVIRONMENTS') == '1', 'Opt-in runtime/package downloads')
class EnvironmentSandboxTests(unittest.TestCase):
    def exercise(self, manager):
        root=bootstrap.ROOT
        tool=root/'tools/video_mcp_v2'
        runner=tool/'.venv/bin/python'
        with tempfile.TemporaryDirectory(prefix='model-environment-',dir='/tmp') as tmp:
            folder=Path(tmp); video=folder/'input.mp4'; video.write_bytes(b'fixture')
            adapter='''import argparse,json,sys,importlib.util
from pathlib import Path
import packaging
assert sys.version_info[:2] == (3,11), sys.version
assert packaging.__version__ == '24.2'
assert importlib.util.find_spec('numpy') is None, 'Base packages leaked into the model environment'
p=argparse.ArgumentParser()
for name in ('video','output','start-frame','end-frame','frame-step','model-root'): p.add_argument('--'+name)
a=p.parse_args()
Path(a.output).write_text(json.dumps({'schema_version':1,'output_description':'isolated runtime fixture',
 'records':[{'frame_index':0,'status':'ok','data':{'python':sys.version,'packaging':packaging.__version__}}]}))
'''
            plan=dict(repositories=[],limits={'download_bytes':0},cached_artifacts=[],artifact_urls=[],
                packages=['packaging==24.2'],requirement_files=[],editable_repositories=[],
                adapter_code=adapter,adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest(),
                source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),prediction_contract=1,
                start_frame=0,end_frame=0,frame_step=1,
                environment=normalize_environment(dict(manager=manager,python='3.11')))
            plan['plan_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
            path=folder/'plan.json';path.write_text(json.dumps(plan))
            env=dict(PATH='/usr/bin:/bin',VR_BUILDER_TOOL_DIR=str(tool),VR_BUILDER_RUNNER_PYTHON=str(runner),
                VR_BUILDER_BASE_PYTHON=str(root.parent/'conda/envs/d4rt/bin/python'),
                VR_BUILDER_UV=str(root.parent/'.uv/bin/uv'),CUDA_VISIBLE_DEVICES='')
            if manager == 'conda':
                base=subprocess.check_output([str(runner),'-c','import sys; print(sys.base_prefix)'],text=True).strip()
                env['VR_BUILDER_CONDA_PYTHON']=str(Path(base)/'bin/python')
            built=folder/'build'
            result=subprocess.run(['bash',str(tool/'build_model_locally.sh'),'--plan',str(path),'--output',str(built)],
                env=env,capture_output=True,text=True,timeout=900)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            metadata=json.loads((built/'environment.resolved.json').read_text())
            self.assertEqual(metadata['requested']['manager'],manager)
            manifest=json.loads((built/'build_manifest.json').read_text())
            self.assertEqual(manifest['torch_compatibility']['status'],'not_installed')
            self.assertFalse(any(name.startswith(('python/','venv/')) for name in manifest['files_sha256']))
            self.assertIn('packaging==24.2',(built/'environment.lock.txt').read_text())
            if manager == 'uv':
                self.assertIn('include-system-site-packages = false',(built/'venv/pyvenv.cfg').read_text())
                self.assertTrue((built/'python').is_dir())
            else:
                self.assertTrue((built/'conda-explicit.txt').is_file())
                self.assertTrue((built/'environment.activate.sh').is_file())
            output=folder/'results'
            # This executes the actual Slurm wrapper locally, inside an additional
            # network namespace; no sbatch and no installed manager is available inside.
            result=subprocess.run(['unshare','--net','--map-current-user','bash',str(tool/'run_model_builder.sbatch'),
                '--plan',str(path),'--build',str(built),'--video',str(video),'--output',str(output)],
                env=env,capture_output=True,text=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            self.assertEqual(json.loads((output/'manifest.json').read_text())['status'],'complete')

    def test_uv_isolated_python_and_offline_inference(self): self.exercise('uv')

    def test_conda_isolated_python_and_offline_inference(self): self.exercise('conda')


if __name__ == '__main__': unittest.main()
