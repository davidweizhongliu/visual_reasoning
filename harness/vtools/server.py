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

# SLURM job (vt_slurm.py): serve every vt command, not only the GPU ones, plus the agents' ffmpeg/ffprobe and
# faster_whisper (harness/agent_remote), so the machine running the agents does little computing of its own.
SERVE_ALL = os.environ.get('VT_SERVE_ALL') == '1'
_HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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
    if argv and argv[0] in ('_exec', '_whisper'):
        if not SERVE_ALL:
            raise ValueError(f'{argv[0]} is served only by a SLURM job\'s servers')
        if argv[0] == '_exec':
            problem = _remote().exec_args_problem(argv[1] if len(argv) > 1 else '', argv[2:], cwd)
            if problem:
                raise ValueError(problem)
        return                                # _whisper checks its audio path itself (remote_whisper.run)
    if not sealed and not SERVE_ALL and not needs_gpu(argv):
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
                    a = argv[1:] if argv[0] == 'vm' else argv       # vm <command> VIDEO ...: the flat command
                    obj = observe.to_overlay(obj, dict(cmd=a[0], video=a[1] if len(a) > 1 else None, argv=a))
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


def _run_proc(cmd, job, **kw):
    """cmd in its own process group, kept in job['proc'] so /signal can reach it (and every child, as dsh's signals
    reach the whole command's group on the agent's machine). Returns (stdout, stderr, returncode); returncode < 0 =
    killed by that signal."""
    import subprocess
    with job['lock']:
        if job['cancelled']:
            return b'', b'', -job['cancelled']
        p = job['proc'] = subprocess.Popen(cmd, cwd=kw.pop('cwd'), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, start_new_session=True, **kw)
    out, err = p.communicate()
    return out, err, p.returncode


def _execute_cpu(argv, cwd, vt_out, job=None):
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
    if job is not None:                                           # cancellable (a SLURM job's server)
        out, err, code = _run_proc([sys.executable, '-m', 'vtools.cli'] + list(argv), job, cwd=cwd, env=env)
        return dict(stdout=out.decode('utf-8', 'replace'), stderr=err.decode('utf-8', 'replace'), code=code)
    r = subprocess.run([sys.executable, '-m', 'vtools.cli'] + list(argv), cwd=cwd, env=env, capture_output=True, text=True)
    return dict(stdout=r.stdout, stderr=r.stderr, code=r.returncode)


def _remote():
    sys.path.insert(0, os.path.join(_HARNESS, 'agent_remote'))
    import remote
    return remote


def _execute_exec(argv, cwd, job):
    """An agent's ffmpeg/ffprobe (checked by _check: every file it names is inside cwd). No stdin."""
    import shutil
    prog, args = argv[0], list(argv[1:])
    exe = shutil.which(prog)
    if not exe:
        return dict(stdout='', stderr=f'{prog}: not found on the vt server\n', code=127)
    if prog == 'ffmpeg':
        args = ['-nostdin'] + args
    out, err, code = _run_proc([exe] + args, job, cwd=cwd)
    return dict(stdout=out.decode('utf-8', 'replace'), stderr=err.decode('utf-8', 'replace'), code=code)


def _execute_whisper(spec_json, cwd, job):
    """In this process (the model stays loaded); a signal sets job['cancelled'] and it stops at the next segment."""
    from . import remote_whisper
    try:
        with _run_lock:
            return dict(stdout=remote_whisper.run(json.loads(spec_json), cwd,
                                                  cancelled=lambda: job['cancelled']), stderr='', code=0)
    except remote_whisper.Cancelled:
        return dict(stdout='', stderr='', code=-job['cancelled'])
    except Exception as e:
        return dict(stdout='', stderr=f'faster_whisper (vt server): {type(e).__name__}: {e}\n', code=1)


LEASE_S = 30          # a cancellable job nobody has waited for this long is killed (its client is gone: SIGKILLed,
                      # or its runner ended); clients re-ask as soon as a wait ends, so a live one is never this late


def signal_job(rid, sig):
    """Send sig to the job's process group (or mark an in-process job cancelled). False if no such job is running."""
    import signal as _signal
    with _jobs_lock:
        job = _by_rid.get(rid)
    if job is None or job['done']:
        return False
    with job['lock']:
        if sig in (_signal.SIGTERM, _signal.SIGINT, _signal.SIGHUP, _signal.SIGQUIT, _signal.SIGKILL):
            job['cancelled'] = job['cancelled'] or sig
        p = job['proc']
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
    return True


def _lease_watch():
    import signal as _signal
    while True:
        time.sleep(5)
        now = time.time()
        with _jobs_lock:
            stale = [rid for rid, j in _by_rid.items()
                     if not j['done'] and j['waiting'] == 0 and now - j['seen'] > LEASE_S]
        for rid in stale:
            signal_job(rid, _signal.SIGKILL)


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


_by_rid = {}                          # request id (agent_remote clients) -> job, for /signal and the lease


def submit(argv, cwd, vt_out, wait, sealed=False, rid=None):
    # rid: the client's own id for this call (agent_remote.remote.call), so two identical commands are two jobs and
    # each can be stopped alone; without it, an identical request joins the running job (vt's GPU commands)
    key = json.dumps(['rid', rid] if rid else [argv, os.path.realpath(cwd), vt_out, sealed])
    with _jobs_lock:
        now = time.time()
        for k in [k for k, j in _jobs.items() if j['done'] and now - j['started'] > RESULT_TTL]:
            _by_rid.pop(_jobs.pop(k).get('rid'), None)
        job = _jobs.get(key)
        if job is None and _exit_pending.is_set():
            raise ConnectionRefusedError('restarting')   # the client retries until the fresh server is up
        if job is None:
            job = _jobs[key] = dict(done=False, result=None, started=now, event=threading.Event(), rid=rid,
                                    proc=None, cancelled=0, lock=threading.Lock(), waiting=0, seen=now)
            if rid:
                _by_rid[rid] = job

            def work():
                from .vm import GPU as VM_GPU
                flat_cpu = len(argv) > 1 and argv[0] == 'vm' and argv[1] not in VM_GPU   # flat-tools ablation
                try:
                    if argv[0] == '_exec':                                               # agent's ffmpeg/ffprobe
                        job['result'] = _execute_exec(argv[1:], cwd, job)
                    elif argv[0] == '_whisper':                                          # agent's faster_whisper
                        job['result'] = _execute_whisper(argv[1], cwd, job)
                    elif flat_cpu or ((sealed or SERVE_ALL) and not needs_gpu(argv)):    # ... or sealed overlay arm
                        job['result'] = _execute_cpu(argv, cwd, vt_out, job if rid else None)   # (or any CPU vt command)
                    else:
                        job['result'] = _execute(argv, cwd, vt_out, convert=sealed)
                except Exception:
                    job['result'] = dict(stdout='', stderr=traceback.format_exc(limit=3), code=1)
                job['done'] = True
                job['event'].set()
            threading.Thread(target=work, daemon=True).start()
        job['waiting'] += 1
    try:
        job['event'].wait(timeout=wait)
    finally:
        with _jobs_lock:
            job['waiting'] -= 1
            job['seen'] = time.time()
    if not job['done']:
        return dict(done=False, running_s=round(time.time() - job['started'], 1))
    with _jobs_lock:
        _jobs.pop(key, None)              # delivered: a later identical call recomputes (the video may be new)
        _by_rid.pop(rid, None)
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
            self._reply(200, dict(ok=True, cuda=torch.cuda.is_available(), root=ROOT, serve_all=SERVE_ALL))
        else:
            self._reply(404, dict(error='not found'))

    def do_POST(self):
        path = self._route()
        if path is None:
            return self._reply(403, dict(error='missing or wrong server token'))
        if path == '/signal':                  # {rid, sig}: a stopping signal the client received, for its job here
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                return self._reply(200, dict(ok=signal_job(str(req['rid']), int(req['sig']))))
            except Exception as e:
                return self._reply(400, dict(error=f'{type(e).__name__}: {e}'))
        if path != '/run':
            return self._reply(404, dict(error='not found'))
        try:
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            argv, cwd = list(req['argv']), req['cwd']
            sealed = bool(req.get('sealed'))       # from the sealed agent client: serve every command, return overlays
            _check(argv, cwd, sealed)
            self._reply(200, submit(argv, cwd, req.get('vt_out'), float(req.get('wait', 45)), sealed,
                                    rid=str(req['rid']) if req.get('rid') else None))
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
    threading.Thread(target=_lease_watch, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f'vt server on {a.host}:{a.port}, root {ROOT}' + (', token required' if TOKEN else ''), flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
