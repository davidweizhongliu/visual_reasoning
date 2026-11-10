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
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GPU_COMMANDS = {'objects', 'find', 'depth', 'measure', 'read', 'origins', 'passes', 'reach', 'sightline',
                'index', 'contact', 'body', 'replays', 'handling', 'motion', 'support'}   # index: the agent's shell cannot write the transcript cache; the server can      # plus `frames --guided`
RESULT_TTL = 1800

_run_lock = threading.Lock()          # one GPU job at a time (chdir is process-wide, too)
_jobs = {}                            # key -> {'done': bool, 'result': dict, 'started': t, 'event': Event}
_jobs_lock = threading.Lock()
ROOT = None


def needs_gpu(argv):
    return bool(argv) and (argv[0] in GPU_COMMANDS or (argv[0] == 'frames' and '--guided' in argv)
                            or (argv[0] == 'zoom' and '--follow' in argv))


def _inside(path, base):
    path, base = os.path.realpath(path), os.path.realpath(base)
    return path == base or path.startswith(base + os.sep)


def _check(argv, cwd):
    if not ROOT or not _inside(cwd, ROOT):
        raise ValueError(f'working directory {cwd} is outside this server\'s root')
    if not needs_gpu(argv):
        raise ValueError('only GPU commands are served')
    for a in argv[1:]:                    # any argument naming an existing file or folder must be inside cwd
        p = os.path.join(cwd, a)
        if os.path.exists(p) and not _inside(p, cwd):
            raise ValueError(f'{a}: only files inside the working directory can be used')


def _execute(argv, cwd, vt_out):
    from . import cli, media
    out, err, code = io.StringIO(), io.StringIO(), 0
    with _run_lock:
        prev = os.getcwd()
        media.OUT_DIR = vt_out or 'vt_out'
        try:
            os.chdir(cwd)
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(list(argv)) or 0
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


def submit(argv, cwd, vt_out, wait):
    key = json.dumps([argv, os.path.realpath(cwd), vt_out])
    with _jobs_lock:
        now = time.time()
        for k in [k for k, j in _jobs.items() if j['done'] and now - j['started'] > RESULT_TTL]:
            del _jobs[k]
        job = _jobs.get(key)
        if job is None:
            job = _jobs[key] = dict(done=False, result=None, started=now, event=threading.Event())

            def work():
                job['result'] = _execute(argv, cwd, vt_out)
                job['done'] = True
                job['event'].set()
            threading.Thread(target=work, daemon=True).start()
    job['event'].wait(timeout=wait)
    if not job['done']:
        return dict(done=False, running_s=round(time.time() - job['started'], 1))
    with _jobs_lock:
        _jobs.pop(key, None)              # delivered: a later identical call recomputes (the video may be new)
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

    def do_GET(self):
        if self.path == '/health':
            import torch
            self._reply(200, dict(ok=True, cuda=torch.cuda.is_available(), root=ROOT))
        else:
            self._reply(404, dict(error='not found'))

    def do_POST(self):
        if self.path != '/run':
            return self._reply(404, dict(error='not found'))
        try:
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            argv, cwd = list(req['argv']), req['cwd']
            _check(argv, cwd)
            self._reply(200, submit(argv, cwd, req.get('vt_out'), float(req.get('wait', 45))))
        except Exception as e:
            self._reply(400, dict(error=f'{type(e).__name__}: {e}'))


def main():
    global ROOT
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--root', required=True, help='only working directories under this path are served')
    p.add_argument('--preload', action='store_true', help='load SAM3, SigLIP 2 and Depth Anything at start')
    a = p.parse_args()
    ROOT = os.path.realpath(a.root)
    os.environ['VT_IN_SERVER'] = '1'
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
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    print(f'vt server on 127.0.0.1:{a.port}, root {ROOT}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
