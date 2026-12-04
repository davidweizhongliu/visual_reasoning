"""vt GPU server: runs the model-backed vt commands for agents whose shell has no GPU.

Why: the agent CLI runs every shell command in its own bubblewrap sandbox with a fresh minimal /dev (no /dev/nvidia*),
so inside the agent SAM3, SigLIP 2 and Depth Anything fall back to the CPU (minutes per call; past 60 s the CLI moves
the command to the background and the agent often never reads the result). The runner starts one server per GPU,
outside both sandboxes; `vt` inside the agent forwards GPU commands to it over localhost (VT_SERVER), and models stay
loaded between calls.

Protocol: POST /run {"argv": [...], "cwd": "...", "vt_out": "..."} -> {"done": true, "stdout", "stderr", "code"} or,
after `wait` seconds, {"done": false}; the job keeps running and the identical request later returns its result.
Requests run one at a time per server (one GPU). The working directory must lie under --root (the run's workspaces),
and every path argument must resolve inside that working directory.

  python -m vtools.server --port 8765 --root /path/to/runs/<name>/work      (CUDA_VISIBLE_DEVICES picks the GPU)
"""
import argparse
import contextlib
import io
import hmac
import json
import sys
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GPU_COMMANDS = {'objects', 'find', 'depth', 'measure', 'read', 'origins', 'passes', 'reach', 'sightline',
                'index', 'contact', 'body', 'replays', 'handling', 'motion', 'support'}   # index: the agent's shell cannot write the transcript cache; the server can      # plus `frames --guided`
RESULT_TTL = 1800
# Memory: the server process grows over many requests (a full Video-Index run reached 39 and 59 GB on 2026-11-10 and
# was OOM-killed). Once its resident memory passes this, it exits between jobs - after every finished job has been
# delivered - and the runner starts a fresh one on the same port. Agents see one call that waits for the restart.
MAX_RSS_GB = float(os.environ.get('VT_SERVER_MAX_RSS_GB', 20))
TOKEN = os.environ.get('VT_SERVER_TOKEN', '')   # shared secret; required when the server listens beyond localhost
DELIVERY_GRACE_S = 120                # how long a finished job waits for its client before the server exits anyway
_exit_pending = threading.Event()

_run_lock = threading.Lock()          # one GPU job at a time (chdir is process-wide, too)
_jobs = {}                            # key -> {'done': bool, 'result': dict, 'started': t, 'event': Event}
_jobs_lock = threading.Lock()
ROOT = None


def needs_gpu(argv):
    if len(argv) > 1 and argv[0] == 'vm':
        # tool-menu ablation: every flat command is served here (the agent's sandbox has no vtools at all), the
        # model commands in-process, the others in a subprocess (_execute_cpu)
        from .vm import NAMES as VM_NAMES
        return argv[1] in VM_NAMES
    return bool(argv) and (argv[0] in GPU_COMMANDS or (argv[0] == 'frames' and '--guided' in argv)
                            or (argv[0] == 'zoom' and '--follow' in argv))


def _inside(path, base):
    path, base = os.path.realpath(path), os.path.realpath(base)
    return path == base or path.startswith(base + os.sep)


def _check(argv, cwd, sealed=False):
    if not ROOT or not _inside(cwd, ROOT):
        raise ValueError(f'working directory {cwd} is outside this server\'s root')
    if not sealed and not needs_gpu(argv):
        raise ValueError('only GPU commands are served')
    for a in argv[1:]:                    # any argument naming an existing file or folder must be inside cwd
        p = os.path.join(cwd, a)
        if os.path.exists(p) and not _inside(p, cwd):
            raise ValueError(f'{a}: only files inside the working directory can be used')


def _execute(argv, cwd, vt_out, convert=False):
    from . import cli, media, observe
    out, err, code = io.StringIO(), io.StringIO(), 0
    with _run_lock:
        prev = os.getcwd()
        media.OUT_DIR = vt_out or 'vt_out'
        try:
            os.chdir(cwd)
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(list(argv)) or 0
                if convert and code == 0 and observe.OVERLAY:
                    # sealed overlay arm: draw the overlays here, so the agent never receives the measured values
                    obj = json.loads(out.getvalue())
                    obj = observe.to_overlay(obj, dict(cmd=argv[0], video=argv[1] if len(argv) > 1 else None, argv=argv))
                    out.seek(0)
                    out.truncate()
                    out.write(json.dumps(obj, indent=1, ensure_ascii=False) + '\n')
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
            if e.code and not isinstance(e.code, int):
                err.write(str(e.code) + '\n')
        except Exception:
            code = 1
            err.write(traceback.format_exc(limit=3))
        finally:
            os.chdir(prev)
    return dict(stdout=out.getvalue(), stderr=err.getvalue(), code=code)


def _execute_cpu(argv, cwd, vt_out):
    """A non-GPU command in its own subprocess, so it runs alongside GPU jobs instead of queueing behind them. Used by
    the sealed overlay arm (a non-GPU vt command, which draws its own overlays: media.emit converts when
    VT_SERVER_PROCESS is unset) and by the flat-tools ablation (a non-model command: frames, sweep, zoom, video-info,
    flow, framediff, camera-shift; in Perception-as-Text these run in the agent's own shell)."""
    import subprocess
    import sys
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, VT_OUT=vt_out or 'vt_out', VT_IN_SERVER='1', PYTHONPATH=here)
    for k in ('VT_SERVER', 'VT_SERVER_PROCESS', 'VT_RAW_JSON'):   # the last two only matter with overlays on
        env.pop(k, None)
    r = subprocess.run([sys.executable, '-m', 'vtools.cli'] + list(argv), cwd=cwd, env=env, capture_output=True, text=True)
    return dict(stdout=r.stdout, stderr=r.stderr, code=r.returncode)


def _rss_gb():
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return 0.0


def _maybe_exit():
    """Exit once memory is over the limit and no job is running or waiting to be delivered."""
    if _rss_gb() < MAX_RSS_GB:
        return
    _exit_pending.set()

    def wait_and_exit():
        t0 = time.time()
        while True:
            with _jobs_lock:
                running = any(not j['done'] for j in _jobs.values())
                undelivered = any(j['done'] for j in _jobs.values())
            if not running and (not undelivered or time.time() - t0 > DELIVERY_GRACE_S):
                print(f'vt server: {_rss_gb():.1f} GB resident, over {MAX_RSS_GB:.0f} GB: exiting for a restart',
                      flush=True)
                time.sleep(1)                 # let the last reply flush
                os._exit(0)
            time.sleep(1)
    threading.Thread(target=wait_and_exit, daemon=True).start()


def submit(argv, cwd, vt_out, wait, sealed=False):
    key = json.dumps([argv, os.path.realpath(cwd), vt_out, sealed])
    with _jobs_lock:
        now = time.time()
        for k in [k for k, j in _jobs.items() if j['done'] and now - j['started'] > RESULT_TTL]:
            del _jobs[k]
        job = _jobs.get(key)
        if job is None and _exit_pending.is_set():
            raise ConnectionRefusedError('restarting')   # the client retries until the fresh server is up
        if job is None:
            job = _jobs[key] = dict(done=False, result=None, started=now, event=threading.Event())

            def work():
                from .vm import GPU as VM_GPU
                flat_cpu = len(argv) > 1 and argv[0] == 'vm' and argv[1] not in VM_GPU   # flat-tools ablation
                if flat_cpu or (sealed and not needs_gpu(argv)):                         # ... or sealed overlay arm
                    job['result'] = _execute_cpu(argv, cwd, vt_out)
                else:
                    job['result'] = _execute(argv, cwd, vt_out, convert=sealed)
                job['done'] = True
                job['event'].set()
            threading.Thread(target=work, daemon=True).start()
    job['event'].wait(timeout=wait)
    if not job['done']:
        return dict(done=False, running_s=round(time.time() - job['started'], 1))
    with _jobs_lock:
        _jobs.pop(key, None)              # delivered: a later identical call recomputes (the video may be new)
    if not _exit_pending.is_set():
        _maybe_exit()
    return dict(done=True, **job['result'])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _route(self):
        """The request's path without the token prefix, or None if a required token is missing or wrong. With a
        token the server's address is http://host:port/<token>: the token travels inside VT_SERVER, which agent CLIs
        pass through (they scrub inherited variables named like secrets, so a separate token variable is dropped)."""
        if not TOKEN:
            return self.path
        _, tok, rest = (self.path.split('/', 2) + ['', ''])[:3]
        return '/' + rest if hmac.compare_digest(tok, TOKEN) else None

    def do_GET(self):
        path = '/health' if self.path == '/health' else self._route()   # health is open: it runs nothing
        if path is None:
            return self._reply(403, dict(error='missing or wrong server token'))
        if path == '/health':
            import torch
            self._reply(200, dict(ok=True, cuda=torch.cuda.is_available(), root=ROOT))
        else:
            self._reply(404, dict(error='not found'))

    def do_POST(self):
        path = self._route()
        if path is None:
            return self._reply(403, dict(error='missing or wrong server token'))
        if path != '/run':
            return self._reply(404, dict(error='not found'))
        try:
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            argv, cwd = list(req['argv']), req['cwd']
            sealed = bool(req.get('sealed'))       # from the sealed agent client: serve every command, return overlays
            _check(argv, cwd, sealed)
            self._reply(200, submit(argv, cwd, req.get('vt_out'), float(req.get('wait', 45)), sealed))
        except ConnectionRefusedError:
            self._reply(503, dict(error='restarting'))
        except Exception as e:
            self._reply(400, dict(error=f'{type(e).__name__}: {e}'))


def main():
    global ROOT
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--root', required=True, help='only working directories under this path are served')
    p.add_argument('--preload', action='store_true', help='load SAM3, SigLIP 2 and Depth Anything at start')
    p.add_argument('--host', default='127.0.0.1',
                   help='address to listen on (0.0.0.0 for a server other machines reach, e.g. a SLURM job; it then '
                        'requires VT_SERVER_TOKEN)')
    a = p.parse_args()
    if a.host not in ('127.0.0.1', 'localhost') and not TOKEN:
        sys.exit('a server reachable from other machines needs VT_SERVER_TOKEN (requests must carry it)')
    ROOT = os.path.realpath(a.root)
    os.environ['VT_IN_SERVER'] = '1'
    os.environ['VT_SERVER_PROCESS'] = '1'         # results stay JSON here; overlays are drawn by the agent's vt process
    os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
    if a.preload:
        from . import measure, metric, objects, search
        from PIL import Image
        search._load()
        measure.disparity(Image.new('RGB', (64, 64)))
        objects.preload()
        from . import read
        read._glm()
        read._detector()
        from . import spatial
        spatial._pose(Image.new('RGB', (64, 64)), [[0, 0, 32, 64]])
        metric.warmup()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f'vt server on {a.host}:{a.port}, root {ROOT}' + (', token required' if TOKEN else ''), flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
