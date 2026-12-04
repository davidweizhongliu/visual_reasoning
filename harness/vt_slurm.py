#!/usr/bin/env python3
"""The vt GPU servers of one run as a SLURM job, for clusters whose GPUs come from a scheduler.

The run (runner and agents) stays on a machine with internet access for the model APIs; only the vt servers go to a
GPU node, which needs no internet (models load from the Hugging Face cache, videos from the shared file system). The
job's servers listen on the node's network address and accept only requests carrying this run's token, a random
secret made per run. The token is the first path segment of each server URL (http://node:port/<token>), so it travels
inside VT_SERVER: agent CLIs drop inherited variables named like secrets (*TOKEN*, *KEY*), which would cut the agent off
from its own servers. The job ends when the run ends (or at its time limit).

The job also does the run's CPU-heavy work, so the machine running the agents only waits on the model APIs: the
runner reaches the job through local relays (relay(), so the agents' VT_SERVER is an ordinary local address with no
token), whose /health says serve_all; then every vt command, and the agents' ffmpeg/ffprobe and faster_whisper
(harness/agent_remote, mounted over the real ones in the agent's sandbox), run in the job when they can. Hence the default of 16 CPUs per GPU.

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
import urllib.error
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
            '--cpus-per-task', e('VT_SLURM_CPUS', str(16 * n_gpus)), '--mem', e('VT_SLURM_MEM', f'{64 * n_gpus}G'),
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


def _job_env(token, servers_per_gpu=None):
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    env.update(VT_SERVER_TOKEN=token, PYTHONPATH=str(HERE), VT_CONFIG=os.devnull,   # no config: no key files read there
               VT_SERVE_ALL='1', HF_HUB_OFFLINE='1')                                 # compute nodes have no internet
    env.pop('VT_GPUS', None)                   # on the node: the GPUs SLURM allocated (CUDA_VISIBLE_DEVICES)
    if servers_per_gpu:
        env['VT_SERVERS_PER_GPU'] = str(servers_per_gpu)
    return env


def _script(addr, root, logs, group=None):
    q = lambda p: shlex.quote(str(p))
    return (f'#!/bin/bash\nexec {q(HERE / ".venv" / "bin" / "python")} {q(HERE / "vt_slurm.py")} serve '
            f'--addr-file {q(addr)} --root {q(root)} --logs {q(logs)}' + (f' --group {q(group)}' if group else '') + '\n')


def _health(urls):
    for url in urls.values():                  # the servers answer from here, through the cluster network
        with urllib.request.urlopen(url + '/health', timeout=30) as resp:
            if not json.load(resp).get('cuda'):
                return f'vt server {url.rsplit("/", 1)[0]} has no CUDA'
    return None


# ---- one shared, long-lived job for many runs (vt-eval serve) -------------------------------------------------------
# `hold` submits one candidate job per entry of slurm.candidates and returns at once. The first candidate to start
# claims <runs>/_slurm/winner (an exclusive create on the shared file system), cancels the other candidates and
# writes <runs>/_slurm/shared.json (its server URLs with the token; the runs folder is hidden from agents). A run with
# --slurm attaches to it (and never cancels it); `stop` cancels it.

def _group(runs):
    return Path(runs).resolve() / '_slurm'


def _squeue(job_ids):
    if not job_ids:
        return {}
    out = subprocess.run(['squeue', '-h', '-j', ','.join(job_ids), '-o', '%i %T %r %N'], capture_output=True,
                         text=True).stdout
    return {l.split()[0]: l.split()[1:] for l in out.splitlines() if l.strip()}


class _Shared(_Job):
    def terminate(self):                       # the shared job outlives the runs that use it
        pass


def hold(runs, candidates, name='vt-shared'):
    g = _group(runs)
    g.mkdir(parents=True, exist_ok=True)
    os.chmod(g, 0o700)
    if (g / 'candidates.json').exists():
        live = _squeue([c['job_id'] for c in json.loads((g / 'candidates.json').read_text())['jobs']])
        if live:
            sys.exit(f'a shared job is already held or queued ({", ".join(live)}): `vt-eval serve status`, or '
                     f'`vt-eval serve stop` first')
    for f in ('winner', 'shared.json', 'candidates.json'):
        (g / f).unlink(missing_ok=True)
    jobs = _submit(runs, g, list(enumerate(candidates)), [], name)
    if not jobs:
        sys.exit('no candidate job could be submitted')
    print(f'{len(jobs)} candidates queued; the first to start serves every --slurm run (`vt-eval serve status`)')


def _key(c):
    return tuple(str(c.get(k) or '') for k in ('account', 'partition', 'qos', 'gres', 'cpus', 'mem', 'time'))


def add(runs, candidates, name='vt-shared'):
    """Queue the candidates in `candidates` that are not queued yet, alongside a shared job's still-pending
    candidates (keeping their place in the queue). The first of all of them to start serves, as with hold()."""
    g = _group(runs)
    cands = g / 'candidates.json'
    if not cands.exists():
        sys.exit('no shared job is queued: `vt-eval serve start`')
    jobs = json.loads(cands.read_text())['jobs']
    live = _squeue([j['job_id'] for j in jobs])
    if (g / 'winner').exists() or any(s[0] == 'RUNNING' for s in live.values()):
        sys.exit('a candidate is already running: nothing to add (`vt-eval serve status`)')
    if not live:
        sys.exit('no candidate is queued any more: `vt-eval serve start`')
    have = {_key(j) for j in jobs if j['job_id'] in live}
    start = max(j['index'] for j in jobs) + 1
    new = [c for c in candidates if _key(c) not in have]
    if not new:
        sys.exit('every candidate in config.yaml is already queued')
    jobs = _submit(runs, g, list(enumerate(new, start)), jobs, name)
    print(f'{len(jobs)} candidates queued now (`vt-eval serve status`)')


def _submit(runs, g, numbered, jobs, name):
    """sbatch each (index, candidate); appends to jobs and keeps candidates.json current (the winner reads it to
    cancel the others). Each submission gets its own token: the winner writes its own into shared.json."""
    token = secrets.token_urlsafe(32)
    (g / 'candidates.json').write_text(json.dumps(dict(jobs=jobs, complete=False), indent=1))
    for i, c in numbered:
        out = g / f'cand{i}'
        out.mkdir(exist_ok=True)
        args = ['--job-name', f'{name}-{i}', '--nodes', '1', '--ntasks', '1', '--gres', c['gres'],
                '--time', str(c.get('time', '24:00:00')), '--output', str(out / 'slurm_%j.log'), '--parsable']
        for opt, key in (('--cpus-per-task', 'cpus'), ('--mem', 'mem'), ('--account', 'account'),
                         ('--partition', 'partition'), ('--qos', 'qos')):
            if c.get(key) not in (None, ''):
                args += [opt, str(c[key])]
        args += shlex.split(str(c.get('extra', '') or ''))
        r = subprocess.run(['sbatch'] + args, input=_script(out / 'servers.json', runs, out, g), text=True,
                           capture_output=True, env=_job_env(token, c.get('servers_per_gpu')))
        if r.returncode:
            print(f'  candidate {i} ({c["gres"]}, {c.get("qos")}): sbatch failed: {r.stderr.strip()[:200]}')
            continue
        jobs.append(dict(job_id=r.stdout.strip().split(';')[0], index=i, **{k: c.get(k) for k in
                                                                            ('account', 'partition', 'qos', 'gres', 'cpus', 'mem', 'time')}))
        print(f'  candidate {i}: job {jobs[-1]["job_id"]} ({c["gres"]}, {c.get("cpus") or "all"} CPUs, '
              f'{c.get("account")}/{c.get("qos")}, {c.get("time", "24:00:00")})')
        (g / 'candidates.json').write_text(json.dumps(dict(jobs=jobs, complete=False), indent=1))
    (g / 'candidates.json').write_text(json.dumps(dict(jobs=jobs, complete=True), indent=1))
    return jobs


def _attach(group, wait=True):
    """The shared job's servers {gpu: (url, handle)} if one is held (waiting while its candidates are queued), else
    None."""
    cands = group / 'candidates.json'
    if not cands.exists():
        return None
    last = None
    while True:
        jobs = [c['job_id'] for c in json.loads(cands.read_text())['jobs']]
        live = _squeue(jobs)
        shared = group / 'shared.json'
        if shared.exists():
            s = json.loads(shared.read_text())
            if live.get(s['job_id'], [''])[0] == 'RUNNING':
                for j in jobs:                 # in case the winner could not cancel the others itself
                    if j != s['job_id'] and j in live:
                        subprocess.run(['scancel', j], capture_output=True)
                problem = _health(s['urls'])
                if problem:
                    sys.exit(problem)
                job = _Shared(s['job_id'])
                print(f'vt servers: shared SLURM job {s["job_id"]} on {s["node"]} ({len(s["urls"])} servers)',
                      flush=True)
                return {g: (u, job) for g, u in s['urls'].items()}
        if not live:
            sys.exit('the shared SLURM job is not running (ended or cancelled): `vt-eval serve start`')
        if not wait:
            return None
        st = ', '.join(f'{j} {v[0]}' for j, v in sorted(live.items()))
        if st != last:
            print(f'vt servers: waiting for the shared job to start ({st})', flush=True)
            last = st
        time.sleep(15)


def status(runs):
    g = _group(runs)
    if not (g / 'candidates.json').exists():
        print('no shared job (`vt-eval serve start`)')
        return
    jobs = json.loads((g / 'candidates.json').read_text())['jobs']
    live = _squeue([c['job_id'] for c in jobs])
    winner = json.loads((g / 'shared.json').read_text()) if (g / 'shared.json').exists() else None
    for c in jobs:
        st = live.get(c['job_id'])
        mark = '  <- serving' if winner and winner['job_id'] == c['job_id'] else ''
        print(f'  job {c["job_id"]}: {" ".join(st) if st else "ended"} ({c["gres"]}, {c.get("account")}/'
              f'{c.get("qos")}){mark}')
    if winner:
        print(f'serving since {winner["started"]} on {winner["node"]}: {len(winner["urls"])} servers')


def stop(runs):
    g = _group(runs)
    if (g / 'candidates.json').exists():
        for c in json.loads((g / 'candidates.json').read_text())['jobs']:
            subprocess.run(['scancel', c['job_id']], capture_output=True)
            print(f'  cancelled {c["job_id"]}')
    for f in ('winner', 'shared.json', 'candidates.json'):
        (g / f).unlink(missing_ok=True)


def start(root, out_dir, n_gpus=1, name='run', timeout_s=None):
    """The servers for one run: the shared job if one is held (vt-eval serve), else a job of the run's own, submitted
    here and cancelled when the run ends. Waits until they answer. Returns {gpu: (url, handle)}, each url carrying the
    token as its first path segment."""
    out_dir = Path(out_dir).resolve()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    shared = _attach(_group(out_dir.parent))
    if shared:
        return relay(shared)
    addr = out_dir / 'vt_slurm_servers.json'
    addr.unlink(missing_ok=True)
    token = secrets.token_urlsafe(32)
    r = subprocess.run(['sbatch'] + _sbatch_args(n_gpus, out_dir, name), input=_script(addr, root, out_dir),
                       text=True, capture_output=True, env=_job_env(token))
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
    problem = _health(urls)
    if problem:
        job.terminate()
        sys.exit(problem)
    print(f'vt servers (SLURM job {job.job_id}): ' + ', '.join(f'GPU {g} {u}' for g, u in hosts.items()), flush=True)
    return relay({g: (u, job) for g, u in urls.items()})


def relay(servers):
    """One local relay per remote server, in this process: http://127.0.0.1:<port> passes every request on to the
    SLURM job with the token added. The agents' VT_SERVER is then the same kind of address as a local vt server's and
    holds no token; if the job cannot be reached for a moment, the relay answers 503 and the clients wait and retry.
    Returns {gpu: (local url, handle)}."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    out = {}
    for g, (target, handle) in servers.items():
        class Relay(BaseHTTPRequestHandler):
            remote = target.rstrip('/')

            def log_message(self, *a):
                pass

            def _client_gone(self):
                import select
                import socket
                try:
                    readable, _, _ = select.select([self.connection], [], [], 0)
                    return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b''
                except OSError:
                    return True

            def _pass(self, method):
                body = self.rfile.read(int(self.headers.get('Content-Length', 0) or 0)) if method == 'POST' else None
                req = urllib.request.Request(self.remote + self.path, data=body, method=method,
                                             headers={'Content-Type': self.headers.get('Content-Type',
                                                                                       'application/json')})
                got = {}

                def fetch():
                    try:
                        with urllib.request.urlopen(req, timeout=600) as r:
                            got['r'] = r.status, r.read()
                    except urllib.error.HTTPError as e:
                        got['r'] = e.code, e.read()
                    except Exception:
                        got['r'] = 503, json.dumps(dict(error='restarting')).encode()
                t = threading.Thread(target=fetch, daemon=True)
                t.start()
                rid = None
                if self.path == '/run' and body:
                    try:
                        rid = json.loads(body).get('rid')
                    except ValueError:
                        pass
                while t.is_alive():
                    t.join(0.25)
                    if rid and t.is_alive() and self._client_gone():
                        # the waiting client died without a word (SIGKILL: dsh 3 s after SIGTERM, or the run's
                        # timeout): kill its job there, as its process here would have died with it
                        try:
                            sig = urllib.request.Request(self.remote + '/signal', method='POST',
                                                         data=json.dumps(dict(rid=rid, sig=9)).encode(),
                                                         headers={'Content-Type': 'application/json'})
                            urllib.request.urlopen(sig, timeout=10).close()
                        except Exception:
                            pass                     # the server's lease kills it later instead
                        return
                status, data = got['r']
                try:
                    self.send_response(status)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass                             # the client died just as its answer came back

            def do_GET(self):
                self._pass('GET')

            def do_POST(self):
                self._pass('POST')
        srv = ThreadingHTTPServer(('127.0.0.1', 0), Relay)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        out[g] = (f'http://127.0.0.1:{srv.server_address[1]}', handle)
    return out


def _claim(group):
    """In a shared job's candidate: True if this job started first. The winner cancels the other candidates (their
    list may still be being written when a candidate starts at once, so it looks again for a while)."""
    me = os.environ.get('SLURM_JOB_ID', '')
    try:
        fd = os.open(group / 'winner', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    os.write(fd, me.encode())
    os.close(fd)

    def cancel_others():
        done = set()
        for _ in range(60):
            try:
                c = json.loads((group / 'candidates.json').read_text())
            except (OSError, ValueError):
                c = dict(jobs=[], complete=False)
            for j in c['jobs']:
                if j['job_id'] != me and j['job_id'] not in done:
                    subprocess.run(['scancel', j['job_id']], capture_output=True)
                    done.add(j['job_id'])
            if c.get('complete'):
                return
            time.sleep(5)
    threading.Thread(target=cancel_others, daemon=True).start()
    return True


def serve(addr_file, root, logs, group=None):
    """On the GPU node: VT_SERVERS_PER_GPU servers per allocated GPU, listening on the network; publish their URLs;
    serve until the job is cancelled or ends. With group (a shared job's candidate): only the first candidate to
    start serves; it publishes <group>/shared.json for the runs."""
    sys.path.insert(0, str(HERE))
    import run_eval as rv
    token = os.environ.get('VT_SERVER_TOKEN')
    if not token:
        sys.exit('VT_SERVER_TOKEN is not set')
    if group and not _claim(Path(group)):
        sys.exit('another candidate started first')
    gpus = rv.visible_gpus()
    if not gpus:
        sys.exit('no GPU allocated to this job')
    per = max(1, int(os.environ.get('VT_SERVERS_PER_GPU', '1') or 1))
    slots = [g if k == 0 else f'{g}.{k}' for g in gpus for k in range(per)]
    servers = rv.start_vt_servers(slots, Path(root), Path(logs), host='0.0.0.0')
    hosts = {g: url for g, (url, _) in servers.items()}
    tmp = Path(str(addr_file) + '.tmp')
    tmp.write_text(json.dumps(hosts))
    os.replace(tmp, addr_file)                 # appears whole: the runner waits for this file
    if group:
        import datetime
        import socket
        shared = Path(group) / 'shared.json'
        tmp = Path(str(shared) + '.tmp')
        fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
        os.write(fd, json.dumps(dict(job_id=os.environ.get('SLURM_JOB_ID', ''), node=socket.gethostname(),
                                     started=datetime.datetime.now().isoformat(timespec='seconds'),
                                     urls={g: f'{u}/{token}' for g, u in hosts.items()}), indent=1).encode())
        os.close(fd)
        os.replace(tmp, shared)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *a: stop.set())
    stop.wait()
    rv._servers_stopping.set()
    for _, proc in servers.values():
        proc.terminate()
    Path(addr_file).unlink(missing_ok=True)
    if group:
        (Path(group) / 'shared.json').unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('serve')
    s.add_argument('--addr-file', required=True)
    s.add_argument('--root', required=True)
    s.add_argument('--logs', required=True)
    s.add_argument('--group')
    a = p.parse_args()
    serve(a.addr_file, a.root, a.logs, a.group)
