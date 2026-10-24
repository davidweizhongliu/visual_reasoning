"""Validated per-build environments. All installation happens in the online sandbox."""
from pathlib import Path, PurePosixPath
import json
import re
from urllib.parse import urlsplit


DEFAULT_PYTHON = '3.11'
CHANNELS = ('conda-forge', 'pytorch', 'nvidia')
PACKAGE = re.compile(r'[A-Za-z0-9_.-]+(?:\[[A-Za-z0-9_,.-]+\])?(?:(?:==|>=|<=|~=|!=|>|<)[A-Za-z0-9_.+!-]+(?:,[A-Za-z0-9_.+!<>=-]+)*)?')
PYTHON_VERSION = re.compile(r'3\.[0-9]{1,2}(?:\.[0-9]{1,3})?')
CONDA_PACKAGE = re.compile(r'(?:[A-Za-z0-9_-]+::)?[A-Za-z0-9_][A-Za-z0-9_.-]*(?:[ =<>!~][A-Za-z0-9_.+*,=<>!~ -]+)?')
TORCH_REQUIRED_ARCHES = ('sm_80', 'sm_90')
TORCH_MAX_CUDA = (13, 0)  # Operator-verified compute-node compatibility ceiling.

# Run in the model's interpreter, not the MCP environment. Older PyTorch releases
# return [] from get_arch_list() without a visible GPU; the underlying compiled
# flags expose the same build metadata without requiring a CUDA driver/device.
TORCH_BUILD_PROBE = '''import importlib.util,json,os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
info = {"installed": importlib.util.find_spec("torch") is not None}
if info["installed"]:
    import torch
    arches = torch.cuda.get_arch_list()
    source = "torch.cuda.get_arch_list"
    if not arches:
        get_flags = getattr(torch._C, "_cuda_getArchFlags", None)
        arches = (get_flags() or "").split() if get_flags else []
        source = "torch._C._cuda_getArchFlags"
    info.update(torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                architectures=arches, architecture_source=source)
print(json.dumps(info))
'''


def torch_build_errors(info):
    if not info['installed']:
        return []
    errors = []
    cuda = info.get('cuda_version')
    if cuda is None:
        errors.append('PyTorch has no CUDA support (torch.version.cuda is None)')
    else:
        version = re.fullmatch(r'([0-9]+)\.([0-9]+)(?:\.[0-9]+)?', str(cuda))
        if not version:
            errors.append('Cannot verify PyTorch CUDA version: ' + str(cuda))
        elif tuple(map(int, version.groups())) > TORCH_MAX_CUDA:
            errors.append('PyTorch CUDA ' + str(cuda) + ' exceeds the supported maximum 13.0')
    missing = sorted(set(TORCH_REQUIRED_ARCHES) - set(info.get('architectures', [])))
    if missing:
        errors.append('PyTorch is missing compiled GPU architectures: ' + ', '.join(missing))
    return errors


def validate_torch_build(output, run, env):
    command = [str(output / 'venv/bin/python'), '-I', '-c', TORCH_BUILD_PROBE]
    activation = output / 'environment.activate.sh'
    if activation.is_file():
        command = ['/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"',
                   'torch-build-check', str(activation), *command]
    result = run(command, env=dict(env, CUDA_VISIBLE_DEVICES=''), timeout=120)
    info = json.loads(result.stdout)
    errors = torch_build_errors(info)
    info.update(status='failed' if errors else 'passed' if info['installed'] else 'not_installed',
                required_architectures=list(TORCH_REQUIRED_ARCHES), max_cuda_version='13.0', errors=errors)
    (output / 'torch_compatibility.json').write_text(json.dumps(info, indent=2) + '\n')
    if errors:
        raise ValueError('PyTorch GPU compatibility check failed before Slurm: ' + '; '.join(errors) +
                         '. Install a CUDA-enabled build supporting sm_80 and sm_90 with CUDA <= 13.0. '
                         'For conda, select an explicit GPU build such as pytorch-gpu or pytorch=*=cuda*; '
                         'CONDA_OVERRIDE_CUDA alone does not select one. For uv, choose a compatible CUDA wheel.')
    return info


def normalize_environment(value=None, repository_ids=(), default_python=DEFAULT_PYTHON):
    if not PYTHON_VERSION.fullmatch(str(default_python)):
        raise ValueError('Default Python must be a version such as 3.11 or 3.11.11')
    value = {} if value is None else value
    allowed = {'manager', 'python', 'file', 'conda_packages', 'channels', 'pip_indexes', 'cuda_version'}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError('Unknown environment fields; use manager, python, file, conda_packages, channels, pip_indexes, cuda_version')
    manager = value.get('manager', 'uv')
    if manager not in {'uv', 'conda'}:
        raise ValueError('Environment manager must be uv or conda')
    source = value.get('file')
    if source is not None:
        if manager != 'conda' or not isinstance(source, dict) or set(source) != {'repository_id', 'path'}:
            raise ValueError('Environment file must be {repository_id,path} for conda')
        if not isinstance(source['path'], str):
            raise ValueError('Environment file path must be a relative YAML path')
        path = PurePosixPath(source['path'])
        if (source['repository_id'] not in repository_ids or path.is_absolute() or '..' in path.parts
                or path.suffix.lower() not in {'.yaml', '.yml'}):
            raise ValueError('Environment YAML must belong to a selected repository')
        source = dict(source, path=path.as_posix())
    python = value.get('python', None if source else default_python)
    if python is not None and (not isinstance(python, str) or not PYTHON_VERSION.fullmatch(python)):
        raise ValueError('Python must be a version such as 3.10 or 3.10.16, not a path')
    if python is None and not source:
        raise ValueError('Python may be omitted only when supplied by an environment YAML')
    channels = value.get('channels', [])
    if not isinstance(channels, list) or any(c not in CHANNELS for c in channels):
        raise ValueError('Supported conda channels: ' + ', '.join(CHANNELS))
    packages = value.get('conda_packages', [])
    validate_conda_packages(packages)
    cuda = value.get('cuda_version')
    if cuda is not None and (not isinstance(cuda, str) or not re.fullmatch(r'[0-9]{1,2}\.[0-9]{1,2}', cuda)):
        raise ValueError('cuda_version must be a version such as 12.1')
    if manager == 'uv' and (channels or packages or cuda):
        raise ValueError('channels, conda_packages and cuda_version require manager=conda')
    indexes = value.get('pip_indexes', [])
    if not isinstance(indexes, list) or len(indexes) > 4:
        raise ValueError('pip_indexes must be a list of at most four package indexes')
    for index in indexes:
        if not isinstance(index, str):
            raise ValueError('pip_indexes entries must be URL strings')
        parsed = urlsplit(index)
        if (parsed.scheme != 'https' or parsed.netloc != 'download.pytorch.org'
                or not re.fullmatch(r'/whl/[A-Za-z0-9_.-]+/?', parsed.path) or parsed.query or parsed.fragment):
            raise ValueError('Additional pip indexes must be https://download.pytorch.org/whl/<variant>')
    return dict(manager=manager, python=python, file=source, conda_packages=packages,
                channels=channels, pip_indexes=indexes, cuda_version=cuda)


def validate_conda_packages(packages):
    if not isinstance(packages, list) or len(packages) > 200:
        raise ValueError('Use at most 200 conda package specifications')
    for package in packages:
        if (not isinstance(package, str) or not CONDA_PACKAGE.fullmatch(package)
                or ('::' in package and package.split('::')[0] not in CHANNELS)):
            raise ValueError('Invalid conda package specification: ' + str(package))


def conda_requirements(spec, repos_root):
    packages = list(spec['conda_packages'])
    channels = list(spec['channels'])
    pip = []
    if spec['file']:
        import yaml
        source = spec['file']
        root = (repos_root / source['repository_id']).resolve()
        path = root / source['path']
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError('Environment file escapes the selected repository')
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict) or set(data) - {'name', 'prefix', 'channels', 'dependencies'}:
            raise ValueError('Environment YAML supports name, prefix, channels and dependencies only')
        # Never use repository-provided names/prefixes to select the install destination.
        declared = data.get('channels', [])
        if not isinstance(declared, list) or any(c not in (*CHANNELS, 'nodefaults') for c in declared):
            raise ValueError('Environment YAML contains an unsupported conda channel')
        channels = list(dict.fromkeys(channels + [c for c in declared if c != 'nodefaults']))
        dependencies = data.get('dependencies', [])
        if not isinstance(dependencies, list):
            raise ValueError('Environment YAML dependencies must be a list')
        for dependency in dependencies:
            if isinstance(dependency, str):
                packages.append(dependency)
            elif isinstance(dependency, dict) and set(dependency) == {'pip'}:
                if not isinstance(dependency['pip'], list):
                    raise ValueError('Environment YAML pip dependencies must be a list')
                pip.extend(dependency['pip'])
            else:
                raise ValueError('Only conda packages and pip dependencies are supported in environment YAML')
    validate_conda_packages(packages)
    if not isinstance(pip, list) or len(pip) > 200 or any(not isinstance(p, str) or not PACKAGE.fullmatch(p) for p in pip):
        raise ValueError('YAML pip dependencies must be package names/version constraints, not URLs or commands')
    if spec['python']:
        packages.append('python=' + spec['python'])
    elif not any(re.match(r'(?:[\w-]+::)?python(?:[ =<>!~]|$)', p) for p in packages):
        raise ValueError('Specify Python in environment.python or in the environment YAML')
    return packages, channels or ['conda-forge'], pip


def create_environment(spec, repos_root, output, run, env):
    """Return additional pip requirements; both backends use the same stable prefix."""
    prefix = output / 'venv'
    env.update(UV_PYTHON_INSTALL_DIR=str(output / 'python'), UV_CACHE_DIR='/tmp/uv-cache',
               UV_PYTHON_DOWNLOADS='automatic', UV_NO_CONFIG='1')
    if spec['manager'] == 'uv':
        run(['/uv/uv', 'venv', '--managed-python', '--python', spec['python'], str(prefix)], env=env)
        return []
    packages, channels, pip = conda_requirements(spec, repos_root)
    if not Path('/conda/bin/python').is_file():
        raise ValueError('Conda backend unavailable: configure VR_BUILDER_CONDA_PYTHON on the submitting host')
    condarc = output / 'condarc.json'
    condarc.write_text(json.dumps(dict(channels=channels, default_channels=[],
                                       channel_priority='strict', create_default_packages=[])))
    env.update(CONDARC=str(condarc), CONDA_PKGS_DIRS='/tmp/conda-pkgs',
               CONDA_ENVS_PATH='/tmp/conda-envs', CONDA_AUTO_UPDATE_CONDA='false',
               CONDA_NO_PLUGINS='true', CONDA_OVERRIDE_CUDA=spec['cuda_version'] or '')
    command = ['/conda/bin/python', '-I', '-m', 'conda', 'create', '--yes', '--prefix', str(prefix),
               '--solver', 'classic', '--no-default-packages', '--override-channels']
    for channel in channels:
        command += ['--channel', channel]
    run(command + packages, env=env)
    return pip


def record_environment(spec, output, run, env):
    python = str(output / 'venv/bin/python')
    inventory = json.loads(run([python, '-I', '-c',
        'import json,sys,platform; print(json.dumps(dict(python=sys.version,executable=sys.executable,platform=platform.platform())))'], env=env).stdout)
    inventory['requested'] = spec
    inventory['uv_version'] = run(['/uv/uv', '--version'], env=env).stdout.strip()
    if spec['manager'] == 'conda':
        inventory['conda_version'] = run(['/conda/bin/python', '-I', '-m', 'conda', '--version'], env=env).stdout.strip()
        command = ['/conda/bin/python', '-I', '-m', 'conda', 'list', '--prefix', str(output / 'venv')]
        inventory['conda_packages'] = json.loads(run(command + ['--json'], env=env).stdout)
        (output / 'conda-explicit.txt').write_text(run(command + ['--explicit'], env=env).stdout)
        activation = run(['/conda/bin/python', '-I', '-m', 'conda', 'shell.posix', 'activate',
                          str(output / 'venv')], env=env).stdout
        (output / 'environment.activate.sh').write_text(activation)
    (output / 'environment.resolved.json').write_text(json.dumps(inventory, indent=2) + '\n')
    return inventory
