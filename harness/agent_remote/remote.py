"""Run an agent's heavy commands on the vt server's machine instead of beside the agent (--slurm: the SLURM GPU node),
invisibly to the agent.

The runner reaches the SLURM job through a local relay (vt_slurm.relay), so the agent's VT_SERVER looks like any
local vt server (http://127.0.0.1:<port>) and holds no token. The relay's /health says serve_all=true; only then do
the agent's tools send work there:
  - vt: every command (GPU commands always went to the server; the others now too, when they can - see below);
  - ffmpeg / ffprobe and faster_whisper: run_eval mounts the files made by agent_files() over the real ones inside
    the agent's sandbox (same paths, same arguments, same outputs).
A command is sent only if it runs in a working folder the server serves and every file it names is inside that
folder (the node has no sandbox, so it never reads anything the agent could not). Anything else runs here, as before
(ffmpeg on at most 2 threads). The agent sees the same commands, files, environment and outputs; only where the work
happens, and how long it takes, differ.

Standard library only: it runs in the agent's own Python and is copied whole into the generated files.
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

WAIT_S = 45
RESTART_WAIT_S = 240
EXEC_PROGRAMS = ('ffmpeg', 'ffprobe')
_serve_all = {}


def inside(path, base):
    path, base = os.path.realpath(path), os.path.realpath(base)
    return path == base or path.startswith(base + os.sep)


def serve_all(server=None):
    """True if the vt server (default VT_SERVER) is a relay to a SLURM job that takes every command (asked once
    per process)."""
    server = server or os.environ.get('VT_SERVER')
    if server not in _serve_all:
        _serve_all[server] = False
        if server:
            try:
                with urllib.request.urlopen(server.rstrip('/') + '/health', timeout=5) as r:
                    _serve_all[server] = bool(json.load(r).get('serve_all'))
            except Exception:
                pass
    return _serve_all[server]


def files_problem(args, cwd):
    """None if every file the arguments name (also inside filter strings) lies inside cwd, else why not."""
    for a in args:
        for t in {a, *re.split(r"[=:,;'\"\[\]|\s\\]", a)}:
            if not t:
                continue
            if t.startswith('/') or t.startswith('~'):
                if not inside(os.path.expanduser(t), cwd):
                    return f'{t}: outside the working folder'
            elif '..' in t.split('/'):
                return f'{t}: outside the working folder'
            else:
                p = os.path.join(cwd, t)
                if os.path.lexists(p) and not inside(p, cwd):
                    return f'{t}: leads outside the working folder'
    return None


def exec_args_problem(prog, args, cwd):
    """None if `prog args` may run on the server from cwd, else the reason it may not. Conservative: anything that
    could read or write outside cwd (pipes, protocols, concat lists, absolute or ../ paths, symlinks leading out)
    runs locally instead."""
    if prog not in EXEC_PROGRAMS:
        return f'{prog} is not served'
    for a in args:
        if a == '-' or a.startswith(('pipe:', 'fd:', 'file:', 'concat:')) or '://' in a or a == 'concat':
            return f'{a}: pipes, protocols and concat lists run locally'
    return files_problem(args, cwd)


class Refused(Exception):
    """The server would not run it here (working folder or files outside what it serves): run it locally."""


# Signals that stop a command (dsh: SIGTERM to the command's process group, SIGKILL 3 s later; `timeout`, Ctrl-C, kill).
# While a call waits, each one received is sent on to the remote process group, so the command stops there as it
# would have here (ffmpeg finishes its output file and exits 255; others die of the signal). SIGKILL cannot be caught:
# the relay sees the dropped connection and kills the remote process (vt_slurm.relay), the server kills jobs nobody
# waits for (vtools/server.py LEASE_S).
FORWARD_SIGNALS = ('SIGINT', 'SIGTERM', 'SIGHUP', 'SIGQUIT')


def _post(url, obj, timeout):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def die_like(code):
    """Exit as the remote process did: by the same signal if it was killed by one (code < 0), else with its code."""
    import signal
    if code is not None and code < 0:
        sys.stdout.flush()
        sys.stderr.flush()
        signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
        time.sleep(5)
    sys.exit(code if code is not None else 1)


def call(argv, cwd=None, body_extra=None, server=None, on_signal='wait'):
    """Run argv on the server from cwd and wait for the result (polling). Returns {stdout, stderr, code} (code < 0:
    killed by that signal); raises Refused if the server rejects the request (the caller then runs it locally).
    A stopping signal received meanwhile is sent to the remote process; then on_signal='wait' keeps waiting for its
    result (a separate program: ffmpeg, vt), 'raise' delivers the signal here at once (the agent's own Python, as if
    the work had been running in it)."""
    import signal
    import threading
    import uuid
    base = (server or os.environ['VT_SERVER']).rstrip('/')
    rid = uuid.uuid4().hex
    data = dict(argv=list(argv), cwd=cwd or os.getcwd(), vt_out=os.environ.get('VT_OUT'), wait=WAIT_S, rid=rid)
    data.update(body_extra or {})
    req = urllib.request.Request(base + '/run', data=json.dumps(data).encode(),
                                 headers={'Content-Type': 'application/json'})
    previous = {}

    def restore():
        for s, h in previous.items():
            signal.signal(s, h)
        previous.clear()

    def forward(sig, frame):
        try:
            sent = _post(base + '/signal', dict(rid=rid, sig=int(sig)), timeout=10).get('ok')
        except Exception:
            sent = False
        if on_signal == 'raise' or not sent:          # nothing left there to wait for: stop here, as the program would
            restore()
            os.kill(os.getpid(), sig)

    if threading.current_thread() is threading.main_thread():
        for name in FORWARD_SIGNALS:
            s = getattr(signal, name)
            h = signal.getsignal(s)
            if h is not signal.SIG_IGN and h is not None:   # an ignored signal stays ignored, as it would for the program
                previous[s] = h
                signal.signal(s, forward)
    try:
        deadline = time.time() + RESTART_WAIT_S
        while True:
            try:
                with urllib.request.urlopen(req, timeout=WAIT_S + 60) as r:
                    res = json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 503 and time.time() < deadline:      # restarting, or the relay lost the job for a moment
                    time.sleep(5)
                    continue
                if e.code in (400, 403, 404):
                    raise Refused(str(e.code))
                raise Refused(str(e))
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if time.time() < deadline:
                    time.sleep(5)
                    continue
                raise Refused('unreachable')
            if res.get('done'):
                return res
            deadline = time.time() + RESTART_WAIT_S          # still running: the same request waits for it again
    finally:
        restore()


def tool_main(prog, real):
    """Entry point of the generated ffmpeg/ffprobe: on the server when possible, else the real program here."""
    args = sys.argv[1:]
    if serve_all() and exec_args_problem(prog, args, os.getcwd()) is None:
        try:
            res = call(['_exec', prog] + args)
        except Refused:
            res = None
        if res is not None:
            sys.stdout.write(res.get('stdout', ''))
            sys.stdout.flush()
            sys.stderr.write(res.get('stderr', ''))
            die_like(res.get('code', 1))
    if prog == 'ffmpeg' and serve_all() and '-threads' not in args:   # local under --slurm: keep this machine's share small
        out = []
        for a in args:
            if a == '-i':
                out += ['-threads', '2']
            out.append(a)
        args = out
    os.execv(real, [real] + args)


def agent_files(out_dir, real):
    """Write the files mounted over the agent's ffmpeg, ffprobe and faster_whisper/__init__.py, each self-contained
    (this module's source copied in). real: {'ffmpeg': path, 'ffprobe': path} the programs run locally when a command
    cannot go to the server (paths valid inside the sandbox). Returns {name: path}."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'remote.py')) as f:
        lib = f.read()
    files = {}
    os.makedirs(out_dir, exist_ok=True)
    for prog in EXEC_PROGRAMS:
        src = f'#!/usr/bin/env python3\n{lib}\n\nif __name__ == "__main__":\n    tool_main({prog!r}, {real[prog]!r})\n'
        files[prog] = _write(os.path.join(out_dir, prog), src, 0o755)
    with open(os.path.join(here, 'faster_whisper_init.py')) as f:
        fw = f.read()
    files['faster_whisper'] = _write(os.path.join(out_dir, 'faster_whisper__init__.py'),
                                     fw.replace('# @REMOTE_LIB@', lib), 0o644)
    return files


def _write(path, text, mode):
    tmp = f'{path}.{os.getpid()}'
    with open(tmp, 'w') as f:
        f.write(text)
    os.chmod(tmp, mode)
    os.replace(tmp, path)                     # runs starting at once write the same content
    return path
