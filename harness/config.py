"""Settings from config.yaml at the repository root (copy config.example.yaml and edit it).

Every setting becomes the environment variable the harness already reads, so an environment variable that is set
wins over the file and existing scripts keep working. API keys are never written in the config: it names files
outside the repository that hold them (lines like `export DEEPSEEK_API_KEY=...`); their variables are loaded into
this process. The key files, config.yaml itself and a datasets folder outside the repository are added to the
agent sandbox's hidden paths.

    import config; config.apply()          # once, before reading the variables (run_eval.py does this on import)
"""
import os
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_applied = False


def config_path():
    return Path(os.environ.get('VT_CONFIG') or REPO / 'config.yaml').expanduser()


def _path(p):
    p = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return p if p.is_absolute() else REPO / p


def read_key_file(path):
    """KEY=value lines (optionally `export `, quotes and comments allowed) -> dict."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[len('export '):].strip()
        key, sep, value = line.partition('=')
        if sep and key.strip().replace('_', '').isalnum():
            parts = shlex.split(value, comments=True)
            out[key.strip()] = parts[0] if parts else ''
    return out


def load(path=None):
    path = Path(path) if path else config_path()
    if not path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        sys.exit(f'{path} needs PyYAML (installed by install.sh in harness/.venv)')
    return yaml.safe_load(path.read_text()) or {}


def settings(cfg, path=None):
    """config -> (environment variables to set, paths to hide from agents)."""
    env, hide = {}, []
    paths = cfg.get('paths') or {}
    for key, var in (('runs', 'VT_RUNS'), ('datasets', 'VT_DATASETS'), ('vt_cache', 'VT_CACHE'), ('hf_home', 'HF_HOME'),
                     ('agent_home', 'VT_DSH_HOME'), ('native_cli', 'VT_NATIVE_CLI')):
        if paths.get(key):
            env[var] = str(_path(paths[key]))
    if env.get('VT_DATASETS'):
        env.setdefault('VT_LB_PROMPTS', str(Path(env['VT_DATASETS']) / 'lbprompts'))
        hide.append(env['VT_DATASETS'])                  # gold answers, wherever they live
    gpu = cfg.get('gpu') or {}
    if gpu.get('devices') not in (None, '', []):
        dev = gpu['devices']
        env['VT_GPUS'] = ','.join(str(d) for d in dev) if isinstance(dev, (list, tuple)) else str(dev)
    if gpu.get('servers_per_gpu'):
        env['VT_SERVERS_PER_GPU'] = str(gpu['servers_per_gpu'])
    threads = (cfg.get('cpu') or {}).get('threads_per_process')
    if threads:
        for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
            env[var] = str(threads)
        env['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = f'threads;{threads}'
    for name, file in (cfg.get('keys') or {}).items():
        if not file:
            continue
        f = _path(file)
        if not f.exists():
            print(f'config: key file for {name} not found: {f}', file=sys.stderr)
            continue
        env.update(read_key_file(f))
        hide.append(str(f))
    slurm = cfg.get('slurm') or {}
    for key, var in (('account', 'VT_SLURM_ACCOUNT'), ('partition', 'VT_SLURM_PARTITION'), ('qos', 'VT_SLURM_QOS'),
                     ('gpu_type', 'VT_SLURM_GPU_TYPE'), ('gpus', 'VT_SLURM_GPUS'), ('time', 'VT_SLURM_TIME'),
                     ('cpus', 'VT_SLURM_CPUS'), ('mem', 'VT_SLURM_MEM'), ('extra', 'VT_SLURM_EXTRA')):
        if slurm.get(key) not in (None, ''):
            env[var] = str(slurm[key])
    if slurm.get('enabled'):
        env['VT_SLURM'] = '1'
    routes = cfg.get('routes') or {}
    if routes.get('gpt') == 'openrouter':
        env['NATIVE_CODEX_ROUTE'] = 'openrouter'
    elif routes.get('gpt') == 'openai':
        env['VT_OPENAI_DIRECT'] = '1'                 # vt-eval adds native.py --openai-direct (OPENAI_API_KEY)
    if routes.get('gemini') in ('openrouter', 'vertex'):
        env['NATIVE_GEMINI_ROUTE'] = routes['gemini']
    hide += [str(_path(p)) for p in (cfg.get('sandbox') or {}).get('hide') or []]
    if path is not None:
        hide.append(str(Path(path).resolve()))
    return env, hide


def apply(path=None):
    """Set the config's variables in os.environ (an already-set variable wins) and add its paths to the hidden ones."""
    global _applied
    if _applied:
        return
    _applied = True
    path = Path(path) if path else config_path()
    cfg = load(path)
    if not cfg:
        return
    env, hide = settings(cfg, path)
    for var, value in env.items():
        os.environ.setdefault(var, value)
    if hide:
        have = [p for p in os.environ.get('VT_SECRETS_DIR', '').split(':') if p]
        os.environ['VT_SECRETS_DIR'] = ':'.join(dict.fromkeys(have + hide))


def summary():
    """What the config sets, for `vt-eval config` (key values are never shown)."""
    path = config_path()
    cfg = load(path)
    if not cfg:
        return f'no config at {path} (copy config.example.yaml to config.yaml)'
    env, hide = settings(cfg, path)
    keys = set()
    for file in (cfg.get('keys') or {}).values():
        if file and _path(file).exists():
            keys |= set(read_key_file(_path(file)))
    lines = [f'config: {path}']
    for var in sorted(env):
        if var in keys:
            lines.append(f'  {var} = (from a key file, set)')
        else:
            mark = '  (overridden by the environment)' if os.environ.get(var) not in (None, env[var]) else ''
            lines.append(f'  {var} = {env[var]}{mark}')
    lines.append('  hidden from agents: ' + ', '.join(hide))
    return '\n'.join(lines)
