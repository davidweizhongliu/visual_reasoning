#!/usr/bin/env python3
"""The vt GPU servers of one run as a SLURM job, for clusters whose GPUs come from a scheduler.

The run (runner and agents) stays on a machine with internet access for the model APIs; only the vt servers go to a
GPU node, which needs no internet (models load from the Hugging Face cache, videos from the shared file system). The
job's servers listen on the node's network address and accept only requests carrying this run's token, a random
secret made per run. The token is the first path segment of each server URL (http://node:port/<token>), so it travels
inside VT_SERVER: agent CLIs drop inherited variables named like secrets (*TOKEN*, *KEY*), which would cut the agent off
from its own servers. The job ends when the run ends (or at its time limit).

    servers = vt_slurm.start(root, out_dir, n_gpus=1)    # in run_eval.py / native.py with --slurm
    -> {gpu: (url, handle)} like run_eval.start_vt_servers; handle.terminate() cancels the job

Settings (config.yaml `slurm:`, or the variables directly): VT_SLURM_ACCOUNT, VT_SLURM_PARTITION, VT_SLURM_QOS,
VT_SLURM_GPU_TYPE (e.g. h100), VT_SLURM_GPUS (count), VT_SLURM_TIME (e.g. 08:00:00), VT_SLURM_CPUS, VT_SLURM_MEM,
VT_SLURM_EXTRA (more sbatch arguments, space-separated).

On the GPU node:  python vt_slurm.py serve --addr-file F --root R --logs L
"""
import argparse
import json
import os
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
# never sent into the job: the servers need no API keys
KEYS = ('DEEPSEEK_API_KEY', 'MODEL_PROXY_API_KEY', 'MODEL_PROXY_URL', 'OPENROUTER_API_KEY', 'OPENAI_API_KEY',
        'ANTHROPIC_API_KEY', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'GITHUB_TOKEN')


def _sbatch_args(n_gpus, out_dir, name):
    e = os.environ.get
    gpu = f'gpu:{e("VT_SLURM_GPU_TYPE")}:{n_gpus}' if e('VT_SLURM_GPU_TYPE') else f'gpu:{n_gpus}'
    args = ['--job-name', f'vt-{name}'[:60], '--nodes', '1', '--ntasks', '1', '--gres', gpu,
            '--cpus-per-task', e('VT_SLURM_CPUS', str(4 * n_gpus)), '--mem', e('VT_SLURM_MEM', f'{48 * n_gpus}G'),
            '--time', e('VT_SLURM_TIME', '08:00:00'), '--output', str(out_dir / 'vt_slurm_%j.log'), '--parsable']
    for opt, var in (('--account', 'VT_SLURM_ACCOUNT'), ('--partition', 'VT_SLURM_PARTITION'), ('--qos', 'VT_SLURM_QOS')):
        if e(var):
            args += [opt, e(var)]
    return args + shlex.split(e('VT_SLURM_EXTRA', ''))


class _Job:
    """Handle of the job, shaped like a server process: terminate() cancels it, poll() is None while it runs."""
    def __init__(self, job_id):
        self.job_id = job_id

    def state(self):
        out = subprocess.run(['squeue', '-h', '-j', self.job_id, '-o', '%T %r'], capture_output=True, text=True).stdout
        return out.strip()

    def poll(self):
        return None if self.state() else 0

    def terminate(self):
        subprocess.run(['scancel', self.job_id], capture_output=True)


def start(root, out_dir, n_gpus=1, name='run', timeout_s=None):
    """Submit the servers' job and wait until they answer. Returns {gpu: (url, handle)}, each url carrying the
    run's token as its first path segment."""
    out_dir = Path(out_dir).resolve()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    addr = out_dir / 'vt_slurm_servers.json'
    addr.unlink(missing_ok=True)
    token = secrets.token_urlsafe(32)
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    env.update(VT_SERVER_TOKEN=token, PYTHONPATH=str(HERE), VT_CONFIG=os.devnull)   # no config: no key files read there
    env.pop('VT_GPUS', None)                   # on the node: the GPUs SLURM allocated (CUDA_VISIBLE_DEVICES)
    script = (f'#!/bin/bash\nexec {shlex.quote(str(HERE / ".venv" / "bin" / "python"))} '
              f'{shlex.quote(str(HERE / "vt_slurm.py"))} serve --addr-file {shlex.quote(str(addr))} '
              f'--root {shlex.quote(str(root))} --logs {shlex.quote(str(out_dir))}\n')
    r = subprocess.run(['sbatch'] + _sbatch_args(n_gpus, out_dir, name), input=script, text=True, capture_output=True,
                       env=env)
    if r.returncode != 0:
        sys.exit(f'sbatch failed: {r.stderr.strip()}')
    job = _Job(r.stdout.strip().split(';')[0])
    print(f'vt servers: SLURM job {job.job_id} submitted ({n_gpus} GPU); waiting for it to start', flush=True)
    deadline = time.time() + timeout_s if timeout_s else None
    last = None
    while not addr.exists():
        st = job.state()
        if not st:
            log = out_dir / f'vt_slurm_{job.job_id}.log'
            tail = log.read_text()[-1500:] if log.exists() else '(no log)'
            sys.exit(f'SLURM job {job.job_id} ended before its vt servers were up:\n{tail}')
        if st != last:
            print(f'  job {job.job_id}: {st}', flush=True)
            last = st
        if deadline and time.time() > deadline:
            job.terminate()
            sys.exit(f'SLURM job {job.job_id} did not start within {timeout_s} s')
        time.sleep(5)
    hosts = json.loads(addr.read_text())         # http://node:port, without the token
    urls = {g: f'{u}/{token}' for g, u in hosts.items()}
    for g, url in urls.items():                # the servers answer from here, through the cluster network
        with urllib.request.urlopen(url + '/health', timeout=30) as resp:
            if not json.load(resp).get('cuda'):
                job.terminate()
                sys.exit(f'vt server {url} has no CUDA')
    print(f'vt servers (SLURM job {job.job_id}): ' + ', '.join(f'GPU {g} {u}' for g, u in hosts.items()), flush=True)
    return {g: (u, job) for g, u in urls.items()}


def serve(addr_file, root, logs):
    """On the GPU node: one server per allocated GPU, listening on the network; publish their URLs; serve until the
    job is cancelled."""
    sys.path.insert(0, str(HERE))
    import run_eval as rv
    if not os.environ.get('VT_SERVER_TOKEN'):
        sys.exit('VT_SERVER_TOKEN is not set')
    gpus = rv.visible_gpus()
    if not gpus:
        sys.exit('no GPU allocated to this job')
    servers = rv.start_vt_servers(gpus, Path(root), Path(logs), host='0.0.0.0')
    tmp = Path(str(addr_file) + '.tmp')
    tmp.write_text(json.dumps({g: url for g, (url, _) in servers.items()}))
    os.replace(tmp, addr_file)                 # appears whole: the runner waits for this file
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *a: stop.set())
    stop.wait()
    for _, proc in servers.values():
        proc.terminate()
    Path(addr_file).unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('serve')
    s.add_argument('--addr-file', required=True)
    s.add_argument('--root', required=True)
    s.add_argument('--logs', required=True)
    a = p.parse_args()
    serve(a.addr_file, a.root, a.logs)
