"""Environment isolation, source validation and installation-plan regression tests."""
import json
import contextlib
import importlib.machinery
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import Mock, patch

from model_environment import (normalize_environment, conda_requirements, create_environment,
                               TORCH_BUILD_PROBE, torch_build_errors, validate_torch_build)
from model_builder_worker import build, build_file_hashes, sha256
import test_model_builder as builder_tests


class EnvironmentTests(unittest.TestCase):
    def test_validate_backend_and_sources(self):
        self.assertEqual(normalize_environment()['manager'], 'uv')
        self.assertEqual(normalize_environment()['python'], '3.11')
        for spec in ({'python':'/usr/bin/python'}, {'python':'3.11;echo x'},
                     {'manager':'shell'}, {'conda_packages':['numpy']},
                     {'manager':'conda','conda_packages':['--prefix=/tmp/shared']},
                     {'manager':'conda','channels':['https://unreviewed.example']},
                     {'manager':'conda','channels':['defaults']},
                     {'manager':'conda','conda_packages':['defaults::pytorch']},
                     {'pip_indexes':['https://download.pytorch.org.evil/whl/cu121']},
                     {'manager':'conda','file':{'repository_id':'Q1','path':'../environment.yml'}}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                normalize_environment(spec, ['Q1'])

    def test_conda_yaml_preserves_dependencies_but_ignores_install_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'Q1').mkdir()
            path=root/'Q1/environment.yml'
            path.write_text('name: shared\nprefix: /base\nchannels: [pytorch, conda-forge, nodefaults]\n'
                            'dependencies:\n  - python=3.10\n  - numpy=1.26\n  - pip:\n    - einops==0.8.0\n')
            spec=normalize_environment(dict(manager='conda',file=dict(repository_id='Q1',path='environment.yml')), ['Q1'])
            packages, channels, pip=conda_requirements(spec,root)
            self.assertIn('python=3.10',packages)
            self.assertEqual(channels,['pytorch','conda-forge'])
            self.assertEqual(pip,['einops==0.8.0'])
            self.assertNotIn('/base',packages)
            path.write_text('dependencies:\n - pip:\n   - https://example.com/unknown.whl\n')
            with self.assertRaises(ValueError): conda_requirements(spec,root)
            path.write_text('channels: [defaults]\ndependencies: [python=3.10]\n')
            with self.assertRaisesRegex(ValueError,'unsupported conda channel'): conda_requirements(spec,root)
            path.write_text('dependencies: [python=3.10, defaults::pytorch]\n')
            with self.assertRaisesRegex(ValueError,'Invalid conda package'): conda_requirements(spec,root)

    def test_uv_keeps_managed_interpreter_inside_offline_build(self):
        run=Mock()
        env={}
        create_environment(normalize_environment({'python':'3.10.16'}),Path('/build/repos'),Path('/build'),run,env)
        command=run.call_args.args[0]
        self.assertIn('--managed-python',command)
        self.assertNotIn('--system-site-packages',command)
        self.assertEqual(env['UV_PYTHON_INSTALL_DIR'],'/build/python')
        self.assertEqual(command[-1],'/build/venv')
        self.assertIn('3.10.16',command)

    def test_conda_uses_private_prefix_channels_and_explicit_cuda_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp); env={}; run=Mock()
            spec=normalize_environment(dict(manager='conda',python='3.10',channels=['pytorch','conda-forge'],
                                            conda_packages=['pytorch=2.1'],cuda_version='12.1'))
            with patch('model_environment.Path.is_file',return_value=True):
                create_environment(spec,output/'repos',output,run,env)
            command=run.call_args.args[0]
            self.assertEqual(command[command.index('--prefix')+1],str(output/'venv'))
            self.assertIn('--override-channels',command)
            self.assertIn('python=3.10',command)
            self.assertEqual(env['CONDA_OVERRIDE_CUDA'],'12.1')
            self.assertEqual(env['CONDA_PKGS_DIRS'],'/tmp/conda-pkgs')
            self.assertEqual(json.loads((output/'condarc.json').read_text())['default_channels'],[])

    def test_torch_compatibility_rejects_cpu_old_arches_and_new_cuda(self):
        good=dict(installed=True,torch_version='fixture',cuda_version='13.0',architectures=['sm_80','sm_90'])
        self.assertEqual(torch_build_errors(good),[])
        self.assertEqual(torch_build_errors({'installed':False}),[])
        for changed, expected in (({'cuda_version':None},'no CUDA support'),
                                  ({'cuda_version':'13.1'},'exceeds'),
                                  ({'cuda_version':'13.10'},'exceeds'),
                                  ({'cuda_version':'unknown'},'Cannot verify'),
                                  ({'architectures':['sm_75','sm_80']},'sm_90'),
                                  ({'architectures':['sm_90']},'sm_80'),
                                  ({'architectures':['compute_80','compute_90']},'compiled GPU')):
            with self.subTest(changed=changed):
                self.assertIn(expected,'; '.join(torch_build_errors(dict(good,**changed))))

    def test_probe_reads_compiled_arches_without_a_gpu(self):
        torch=types.ModuleType('torch')
        torch.__spec__=importlib.machinery.ModuleSpec('torch',loader=None)
        torch.__version__='fixture+cu124'
        torch.version=types.SimpleNamespace(cuda='12.4')
        torch.cuda=types.SimpleNamespace(get_arch_list=lambda:[])
        torch._C=types.SimpleNamespace(_cuda_getArchFlags=lambda:'sm_80 sm_86 sm_90')
        with patch.dict(sys.modules,torch=torch), patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()) as out:
            exec(TORCH_BUILD_PROBE,{})
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'')
        info=json.loads(out.getvalue())
        self.assertEqual(info['architecture_source'],'torch._C._cuda_getArchFlags')
        self.assertEqual(torch_build_errors(info),[])

    def test_torch_validation_records_failure_before_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            cpu=dict(installed=True,torch_version='fixture+cpu',cuda_version=None,architectures=[])
            run=Mock(return_value=subprocess.CompletedProcess([],0,json.dumps(cpu),''))
            with self.assertRaisesRegex(ValueError,'before Slurm.*no CUDA support'):
                validate_torch_build(output,run,{'CUDA_VISIBLE_DEVICES':'0'})
            self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'')
            self.assertEqual(json.loads((output/'torch_compatibility.json').read_text())['status'],'failed')

    def test_hashes_prune_runtime_trees_but_keep_source_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            for name in ('python/runtime/lib/stdlib.py','venv/lib/torch.py','repos/Q1/python/model.py',
                         'adapter.py','environment.resolved.json','torch_compatibility.json'):
                path=output/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(name)
            with patch('model_builder_worker.sha256',wraps=sha256) as hashed:
                files=build_file_hashes(output)
            self.assertEqual(set(files),{'repos/Q1/python/model.py','adapter.py',
                                         'environment.resolved.json','torch_compatibility.json'})
            self.assertEqual(hashed.call_count,4)

    def test_both_build_backends_stop_before_adapter_on_cpu_torch(self):
        for manager in ('uv','conda'):
            with self.subTest(manager=manager), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); output=root/'build'; plan=root/'plan.json'
                plan.write_text(json.dumps(dict(repositories=[],limits={'download_bytes':0},artifact_urls=[],
                    packages=[],requirement_files=[],editable_repositories=[],adapter_code=builder_tests.ADAPTER,
                    environment=normalize_environment({'manager':manager,'python':'3.11'}))))
                cpu=dict(installed=True,torch_version='fixture+cpu',cuda_version=None,architectures=[])
                with patch('model_builder_worker.create_environment',return_value=[]), \
                     patch('model_builder_worker.record_environment'), \
                     patch('model_builder_worker.run',return_value=subprocess.CompletedProcess([],0,json.dumps(cpu),'')):
                    with self.assertRaisesRegex(ValueError,'PyTorch GPU compatibility check failed before Slurm'):
                        build(plan,output)
                self.assertFalse((output/'build_manifest.json').exists())
                self.assertFalse((output/'adapter.py').exists())
                self.assertEqual(json.loads((output/'torch_compatibility.json').read_text())['status'],'failed')

    def test_environment_changes_invalidate_request_cache(self):
        case=builder_tests.AdapterTests();case.setUp()
        try:
            jobs=case.jobs('pli')
            repo, first, _=case.submit(jobs,'failed')
            with patch('model_builder_jobs.RepositoryBrowser.build_sources',return_value=([repo],[])), \
                 patch.object(jobs,'_start_build',side_effect=lambda e,r:r.update(build_started=time.time(),build_attempt=1)) as start:
                second=jobs.submit('clip.mp4','ball_tracking',['Q1'],builder_tests.ADAPTER,0,5,
                                   environment={'python':'3.10'})
            self.assertNotEqual(first['request_id'],second['request_id'])
            start.assert_called_once()
            plan=json.loads((jobs.root/second['request_id']/'plan.json').read_text())
            self.assertEqual(plan['environment']['python'],'3.10')
            self.assertEqual(plan['environment']['manager'],'uv')
        finally: case.tearDown()


if __name__ == '__main__': unittest.main()
