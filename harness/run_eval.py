#!/usr/bin/env python3
"""Evaluation runner: the DeepSeek agent CLI (dsh) on a dataset, bare or with the vt video tools.

Without flags it is the bare baseline: the prompt template, integrity paragraph, ANSWER contract and environment line,
the pinned agent CLI version and headless profile with web tools off, and a 3600 s limit per question. --vtools adds
`vt` on PATH and one prompt paragraph; --overview, --origins, --speech-overview and --reconcile add the prepared
overview and the check turn (Perception-as-Text uses all of them; ./vt-eval run builds the commands).

Isolation: every agent runs in bubblewrap with its own PID namespace (when it ends or is killed, everything it started
ends too), and with the dataset (gold answers), all run folders except its own workspace, ~/.secrets, Hugging Face
dataset caches and other questions' agent sessions hidden.

  python run_eval.py --dataset DATA_DIR --name hss_bare_01 --workers 8 --index 1 --index 5 ...
  python run_eval.py --dataset DATA_DIR --name hss_vtools_01 --workers 8 --vtools --all
Rerunning the same --name resumes (finished questions are skipped; failed ones are retried).

Setup (once per machine): harness/install.sh and harness/download.sh (see README.md).
"""
import argparse
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config  # noqa: E402  config.yaml -> environment variables (a variable already set wins), before any is read
config.apply()
if (HERE / '.tools' / 'bin').is_dir():          # uv, Node, ffmpeg that install.sh provided (missing on this machine)
    os.environ['PATH'] = f"{HERE / '.tools' / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
AGENT_DIR = HERE / 'agent'
HOME = Path.home()
DEFAULT_RUNS = Path(os.environ.get('VT_RUNS', HERE.parent / 'runs'))
DSH_PACKAGE = os.environ.get('DSH_PACKAGE', '@deepseek-ai/dsh@0.2.1-rc.2')
ROUTE_PATCH = {'kaggle': 'kaggle.patch.yml', 'openai': 'openai.patch.yml', 'openrouter': 'openrouter.patch.yml'}
ROUTE_KEY = {'deepseek': 'DEEPSEEK_API_KEY', 'kaggle': 'MODEL_PROXY_API_KEY', 'openai': 'OPENAI_API_KEY',
             'openrouter': 'OPENROUTER_API_KEY'}
DEFAULT_MODEL = {'deepseek': 'deepseek-flash', 'kaggle': 'openai/gpt-6.1-sol', 'openai': 'gpt-5.6-sol',
                 'openrouter': 'deepseek/deepseek-v4.1-flash'}
ANSWER_LINE = re.compile(r'^[ \t>*-]*ANSWER:\s*(.+?)\s*$', re.M)
MARKER = 'End your reply with a final line in exactly this form, nothing after it:'


def load_questions(dataset):
    data = json.load(open(dataset / 'vstat_qa_clean.json'))['data']
    return [q for rows in data.values() for q in rows]


def build_prompt(q, video_name, extras):
    """Identical to agent_evaluation.build_prompt with the deepseek prompt_suffix and VR_PROMPT_EXTRA_FILE."""
    question = q['question']
    kind = q['answer_type']
    if kind == 'mcq':
        if '(A)' not in question:
            question = question + '\n\n' + '\n'.join(f'({chr(65 + i)}) {c}' for i, c in enumerate(q['choices']))
        instruction = 'Answer with the letter of the correct option.'
    elif kind == 'ordering':
        instruction = 'Answer with all event labels from earliest to latest, separated by commas.'
    elif kind == 'count_bucket':
        instruction = 'Answer with exactly one of the allowed count answers listed in the question.'
    elif kind == 'open':
        instruction = ('Answer in a few sentences, stating your conclusion and the visual evidence for it, all on the '
                       'ANSWER line.')
    else:
        instruction = 'Answer with a single number.'
    suffix = (AGENT_DIR / 'prompt_integrity.txt').read_text().strip()
    prompt = (f'The video file {video_name} is in your working directory.\n\n'
              f'Watch it and answer this question:\n\n{question}\n\n'
              f'{instruction}\n\n{suffix}\n\n'
              f'{MARKER}\nANSWER: <your answer>')
    if extras:
        prompt = prompt.replace(MARKER, '\n\n'.join(extras) + '\n\n' + MARKER, 1)
    return prompt


def score(q, pred):
    """Strict match for closed answers (mcq letters, numbers, labels); None for open answers (rubric judge)."""
    if q['answer_type'] == 'open' or pred is None:
        return None
    gold, p = str(q['answer']).strip(), str(pred).strip()
    if q['answer_type'] == 'mcq':
        m = re.match(r'^\(?([A-Za-z])\)?(?:[\s.:)\-]|$)', p)
        return bool(m) and m.group(1).upper() == gold.upper()
    norm = lambda s: re.sub(r'[^a-z0-9.,]+', '', s.lower())
    try:
        return abs(float(p) - float(gold)) < 1e-9
    except ValueError:
        return norm(p) == norm(gold)


def session_dir(dsh_home, cwd):
    return dsh_home / 'sessions' / ('--' + str(cwd).strip('/').replace('/', '-') + '--')


def other_worktrees(repo):
    """The other git worktrees of this repository (e.g. other arms' code), never this one: hidden from sealed agents."""
    out = subprocess.run(['git', '-C', str(repo), 'worktree', 'list', '--porcelain'], capture_output=True, text=True).stdout
    paths = [Path(l.split(' ', 1)[1]) for l in out.splitlines() if l.startswith('worktree ')]
    return [p for p in paths if p.resolve() != repo.resolve()]


_BIND_OK = {}


def _can_bind_over(path, empty):
    """Whether bwrap can bind a file over `path`. Some network file systems refuse it inside a private folder (Della's
    GPFS home: files in ~/.cache/huggingface, mode 700); the caller then hides the folder instead. Checked once."""
    if path not in _BIND_OK:
        r = subprocess.run(['bwrap', '--dev-bind', '/', '/', '--ro-bind', str(empty), str(path), 'true'],
                           capture_output=True)
        _BIND_OK[path] = r.returncode == 0
    return _BIND_OK[path]


def _inside(path, folder):
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except ValueError:
        return False


def sandbox_cmd(cmd, workspace, args, dsh_home):
    """bwrap around cmd: own PID namespace, hidden answers/secrets/other runs, only this workspace's sessions.
    Never hides this repository itself: dsh reads its configuration from it."""
    b = ['bwrap', '--dev-bind', '/', '/', '--proc', '/proc', '--unshare-pid', '--die-with-parent']
    # 2026-12-06: a private /tmp per agent (DeepSeek's planners left downloads in /tmp). The Gemini/Codex runs of
    # 2026-12-05..07 ran before this applied to them: their agents and planners shared the machine's /tmp.
    b += ['--tmpfs', '/tmp']
    repo = HERE.parent
    hf_home = Path(os.environ.get('HF_HOME', HOME / '.cache' / 'huggingface'))
    hide = [args.dataset.resolve(), args.runs.resolve(), HOME / '.secrets', HOME / '.git-credentials', HOME / '.ssh',
            hf_home / 'token', hf_home / 'stored_tokens']
    # Credentials kept elsewhere (e.g. on a data volume): VT_SECRETS_DIR, colon-separated.
    hide += [Path(p) for p in os.environ.get('VT_SECRETS_DIR', '').split(':') if p]
    # Everything else that may hold gold answers or answer discussion: every dataset, not just the one being run;
    # Claude's transcripts, memory and scratchpads; Hugging Face tokens. More paths: VT_SANDBOX_HIDE (colon-separated).
    hide += [repo / 'datasets', HOME / '.claude',
             HOME / '.cache' / 'huggingface' / 'token', HOME / '.cache' / 'huggingface' / 'stored_tokens']
    hide += sorted(Path('/tmp').glob('claude-*'))
    hide += sorted((HOME / '.cache' / 'huggingface' / 'hub').glob('datasets--*'))
    # an HF_HOME elsewhere (e.g. on a data volume) holds the same dataset snapshots (Video-Index gold answers): hide
    # those too (2026-12-05)
    for hf in {Path(os.environ.get('HF_HOME', HOME / '.cache' / 'huggingface'))}:
        hide += sorted((hf / 'hub').glob('datasets--*'))
    hide += [Path(p) for p in os.environ.get('VT_SANDBOX_HIDE', '').split(':') if p]
    # 2026-12-06 leak audit: a planner tried to read a plans file through git history (`git show HEAD:...`)
    hide += [repo / '.git']
    if os.environ.get('VT_OBSERVATION') == 'overlay' or TOOLS == 'models':
        # Sealed arms. Overlays: the agent's vt is a standard-library client (bin_sealed); every command runs on the vt
        # server, which draws the overlays. Flat tools: the agent reaches the models only through the flat commands
        # (bin_tools), also served by the vt server. Either way, hide the vt code and the model environment (this
        # worktree's and the main repo's) and the other worktrees, so the agent cannot import vtools, run the models
        # itself or read the measured values directly (its own python is the evaluation environment, as for bare runs).
        venv = (HERE / '.venv').resolve()
        hide += [HERE / 'vtools', venv, venv.parent / 'vtools'] + other_worktrees(repo)
    empty = HERE / '.empty_file'                      # a regular empty file: /dev/null bound read-only is unreadable
    if not empty.exists():                            # (nodev), which made huggingface_hub raise on its token file
        empty.write_text('')
    # bwrap cannot mount on a symlink or through a symlinked folder (e.g. ~/.cache/huggingface -> a data volume):
    # hide every path at its real location.
    hide = list(dict.fromkeys(Path(os.path.realpath(h)) for h in hide))
    for h in hide:
        if h.is_dir():
            b += ['--tmpfs', str(h)]
        elif h.exists():
            if _can_bind_over(h, empty):
                b += ['--ro-bind', str(empty), str(h)]    # a hidden file reads as empty
            elif h.parent.resolve() not in (repo.resolve(), workspace.resolve()) and not _inside(workspace, h.parent):
                b += ['--tmpfs', str(h.parent)]           # cannot bind over it: hide its whole folder instead
            else:
                sys.exit(f'cannot hide {h} from the agent sandbox; move it out of {h.parent}')
    b += ['--bind', str(workspace), str(workspace)]          # re-expose this question's workspace inside runs/
    mine = session_dir(dsh_home, workspace)
    mine.mkdir(parents=True, exist_ok=True)
    (dsh_home / 'storages').mkdir(parents=True, exist_ok=True)
    b += ['--tmpfs', str(dsh_home / 'sessions'), '--bind', str(mine), str(mine), '--tmpfs', str(dsh_home / 'storages')]
    for target, src in getattr(args, 'agent_mounts', None) or []:   # --slurm: agent_remote's files over the real ones
        b += ['--ro-bind', str(src), str(target)]
    if os.environ.get('VT_NET_ISOLATE') == '1':
        # 2026-12-06: no internet for agents (used for DeepSeek's video-plan reruns). The sandbox runs in the systemd
        # user slice vtagentds.slice, whose cgroup may only reach loopback (iptables, archive/runs/_agent_netblock.sh);
        # the model API goes through an allowlisting proxy (archive/runs/_agent_egress_proxy.py; agent_env sets
        # HTTPS_PROXY). Fails closed: outside traffic is rejected.
        return (['systemd-run', '--user', '--scope', '--quiet', '--slice=vtagentds.slice', '--']
                + b + ['--chdir', str(workspace), '--'] + cmd)
    return b + ['--chdir', str(workspace), '--'] + cmd


def agent_remote_mounts(args, dsh_home, bin_dirs):
    """--slurm: [(path in the sandbox, file mounted there)] putting agent_remote's ffmpeg, ffprobe and
    faster_whisper/__init__.py at the exact paths the agent's own would have (its PATH, its python), and the real
    programs at a side path for the commands that must run locally. Generated into harness/.agent_remote/."""
    sys.path.insert(0, str(HERE / 'agent_remote'))
    import remote
    gen = HERE / '.agent_remote'
    (gen / 'real').mkdir(parents=True, exist_ok=True)
    path = agent_env(args, dsh_home, bin_dirs)['PATH']
    mounts, real = [], {}
    for prog in remote.EXEC_PROGRAMS:
        found = shutil.which(prog, path=path)
        if not found:
            sys.exit(f'{prog} not found on the agents\' PATH')
        found = Path(os.path.realpath(found))
        side = gen / 'real' / prog
        if not side.exists():
            side.write_text('')
            side.chmod(0o755)
        mounts.append((side, found))
        real[prog] = (found, side)
    files = remote.agent_files(str(gen), {p: str(side) for p, (_, side) in real.items()})
    mounts += [(found, files[p]) for p, (found, _) in real.items()]
    py = next((d / 'python3' for d in bin_dirs if (d / 'python3').exists()), None)
    init = subprocess.run([str(py) if py else 'python3', '-c', 'import faster_whisper; print(faster_whisper.__file__)'],
                          capture_output=True, text=True).stdout.strip()
    if init:
        mounts.append((Path(os.path.realpath(init)), files['faster_whisper']))
    else:
        print('warning: the agents\' python has no faster_whisper; nothing to mount over', file=sys.stderr)
    return mounts


def visible_gpus():
    """GPU ids to spread agents over: VT_GPUS (e.g. "0,1"), else CUDA_VISIBLE_DEVICES, else every GPU nvidia-smi lists."""
    spec = os.environ.get('VT_GPUS') or os.environ.get('CUDA_VISIBLE_DEVICES')
    if spec is None:
        try:
            spec = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], capture_output=True,
                                  text=True, timeout=30).stdout.replace('\n', ',')
        except (OSError, subprocess.SubprocessError):
            spec = ''
    return [g.strip() for g in spec.split(',') if g.strip()]


def agent_env(args, dsh_home, bin_dirs, gpu=None):
    env = dict(os.environ)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = gpu.split('.')[0]   # vt and the agent's own Whisper see one GPU, as device 0
                                                          # (slot "0.1" from VT_SERVERS_PER_GPU is GPU 0)
    env.update(DSH_HOME=str(dsh_home), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHON_CPU_COUNT='4', HF_HUB_OFFLINE='1')
    env['PATH'] = ':'.join([str(p) for p in bin_dirs] + [env.get('PATH', '')])
    for k in ('VIDEO', 'TASKS', 'QGREP', 'LIMIT'):
        env.pop(k, None)
    for k in [k for k in env if k.startswith('VT_SLURM')]:   # the runner's job settings (config.yaml slurm:), not the agent's
        env.pop(k)
    if os.environ.get('VT_NET_ISOLATE') == '1':   # 2026-12-06: model API only via the allowlisting proxy; npm from cache
        px = os.environ.get('VT_EGRESS_PROXY', 'http://127.0.0.1:47950')
        env.update(HTTPS_PROXY=px, https_proxy=px, HTTP_PROXY=px, http_proxy=px, NO_PROXY='127.0.0.1,localhost',
                   no_proxy='127.0.0.1,localhost', NODE_USE_ENV_PROXY='1', npm_config_offline='true',
                   XDG_RUNTIME_DIR=os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}'))
    return env


def start_vt_servers(gpus, root, out_dir, host='127.0.0.1'):
    """One vt GPU server per GPU, outside every sandbox (the agent CLI's own bash sandbox mounts a fresh /dev without
    the NVIDIA devices, so vt inside the agent has no GPU). Returns {gpu: (url, process)}. host='0.0.0.0': servers
    other machines reach by this machine's name (a SLURM job; it then sets VT_SERVER_TOKEN, see vt_slurm.py)."""
    import socket
    root.mkdir(parents=True, exist_ok=True)
    name = '127.0.0.1' if host == '127.0.0.1' else socket.gethostname()
    servers = {}
    for g in gpus:
        with socket.socket() as sock:
            sock.bind((host, 0))
            port = sock.getsockname()[1]
        proc = _launch_server(g, port, root, out_dir, 'w', host)
        servers[g] = [f'http://{name}:{port}', proc, port]
    deadline = time.time() + 600
    for g, (url, proc, _port) in servers.items():
        while True:
            try:
                with urllib.request.urlopen(url + '/health', timeout=5) as r:
                    h = json.load(r)
                if not h.get('cuda'):
                    sys.exit(f'vt server on GPU {g} has no CUDA')
                break
            except (OSError, ValueError):
                if proc.poll() is not None or time.time() > deadline:
                    sys.exit(f'vt server on GPU {g} failed to start; see {out_dir}/vt_server_gpu{g}.log')
                time.sleep(2)
    print(f'vt GPU servers: {", ".join(f"GPU {g} {v[0]}" for g, v in servers.items())}', flush=True)

    def supervise():
        # a server exits on purpose when its memory passes VT_SERVER_MAX_RSS_GB, or is killed at its MemoryMax:
        # start a fresh one on the same port (agents keep their VT_SERVER address and wait for it)
        while not _servers_stopping.is_set():
            for g, v in servers.items():
                if v[1].poll() is not None and not _servers_stopping.is_set():
                    print(f'vt server on GPU {g} exited (code {v[1].returncode}); restarting on port {v[2]}', flush=True)
                    v[1] = _launch_server(g, v[2], root, out_dir, 'a', host)
            _servers_stopping.wait(5)
    threading.Thread(target=supervise, daemon=True).start()
    return {g: (v[0], _ServerHandle(v)) for g, v in servers.items()}


_servers_stopping = threading.Event()
SERVER_MEMORY_MAX = os.environ.get('VT_SERVER_MEMORY_MAX', '36G')   # hard cap per server (its own cgroup)


class _ServerHandle:
    """The live process of a supervised server (replaced on restart); terminate() also stops the supervisor."""
    def __init__(self, slot):
        self.slot = slot

    def poll(self):
        return self.slot[1].poll()

    def terminate(self):
        _servers_stopping.set()
        self.slot[1].terminate()


def _launch_server(g, port, root, out_dir, mode, host='127.0.0.1'):
    """One vt server process on GPU g. It runs in its own systemd scope with a memory cap where systemd-run is
    available, so an out-of-memory kill takes only that server, never the runner or the agents' session."""
    log = open(out_dir / f'vt_server_gpu{g}.log', mode)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=g.split('.')[0], HF_HUB_OFFLINE='1', TRANSFORMERS_VERBOSITY='error',
               HF_HUB_DISABLE_PROGRESS_BARS='1', TQDM_DISABLE='1')
    cmd = [str(HERE / '.venv' / 'bin' / 'python'), '-m', 'vtools.server', '--port', str(port), '--root', str(root),
           '--preload', '--host', host]
    if shutil.which('systemd-run') and host == '127.0.0.1':   # (a SLURM job is already capped by its own cgroup)
        cmd = ['systemd-run', '--user', '--scope', '--quiet', '-p', f'MemoryMax={SERVER_MEMORY_MAX}',
               '-p', 'MemorySwapMax=0', '--'] + cmd
    return subprocess.Popen(cmd, cwd=HERE, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)


THINGS_PROMPT = ('From this question about a video, list up to 3 kinds of physical objects or people it mentions whose '
                 'instances could be followed through the video (1-3 plain words each that an object detector would '
                 'know, e.g. "ball", "person", "red car"; no places, no abstract things). Reply with JSON only: '
                 '{"things": [...]}.\n\nQuestion: ')
THINGS_API = {'deepseek': ('https://api.deepseek.com/chat/completions', 'DEEPSEEK_API_KEY', 'deepseek-flash'),
              'openrouter': ('https://openrouter.ai/api/v1/chat/completions', 'OPENROUTER_API_KEY',
                             'deepseek/deepseek-v4.1-flash'),
              'openai': ('https://api.openai.com/v1/chat/completions', 'OPENAI_API_KEY', 'gpt-5.6-luna')}


def question_things(question, route, cache_path):
    """Up to 3 trackable things named in the question (text only; never the video or the answer). Cached."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if question in cache:
        return cache[question]
    if route not in THINGS_API:
        return []
    url, key, model = THINGS_API[route]
    body = json.dumps(dict(model=model, messages=[{'role': 'user', 'content': THINGS_PROMPT + question}],
                           max_tokens=3000)).encode()        # reasoning models think before answering
    things = []
    try:
        req = urllib.request.Request(url, data=body, headers={'Authorization': 'Bearer ' + os.environ[key],
                                                              'Content-Type': 'application/json'})
        text = json.load(urllib.request.urlopen(req, timeout=120))['choices'][0]['message']['content']
        m = re.search(r'\{.*\}', text, re.S)
        things = [str(t).strip()[:30] for t in json.loads(m.group(0)).get('things', []) if str(t).strip()][:3] if m else []
    except Exception:
        things = []
    cache[question] = things
    cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return things


EVENT_PROMPT = ('From this question about a video, describe WITHOUT answering it: (1) "event": the moment the question '
                'hinges on, as it would look in the picture (at most 12 plain visual words, e.g. "player jumps to block '
                'a shot at the basket"); (2) "subject": the main person or thing to watch at that moment, by appearance '
                'as the question describes it (at most 6 words, e.g. "player in light blue"; not a name); (3) "contact": '
                'the thing the subject touches or interacts with at that moment, if any (at most 4 words, else ""). '
                'Reply with JSON only: {"event": "...", "subject": "...", "contact": "..."}.\n\nQuestion: ')


def question_event(question, route, cache_path):
    """The moment the question hinges on, the subject to follow and what it touches (text only; never the video or
    the answer). Cached."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if question in cache:
        return cache[question]
    if route not in THINGS_API:
        return {}
    url, key, model = THINGS_API[route]
    body = json.dumps(dict(model=model, messages=[{'role': 'user', 'content': EVENT_PROMPT + question}],
                           max_tokens=3000)).encode()
    ev = {}
    try:
        req = urllib.request.Request(url, data=body, headers={'Authorization': 'Bearer ' + os.environ[key],
                                                              'Content-Type': 'application/json'})
        text = json.load(urllib.request.urlopen(req, timeout=120))['choices'][0]['message']['content']
        m = re.search(r'\{.*\}', text, re.S)
        if m:
            j = json.loads(m.group(0))
            ev = {k: str(j.get(k, '')).strip()[:90] for k in ('event', 'subject', 'contact')}
    except Exception:
        ev = {}
    cache[question] = ev
    cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return ev


def _vt_until_done(vt, args, cwd, env, tries=12):
    """Run a vt command; a GPU-server reply of STILL RUNNING (exit 3) is retried until the result arrives."""
    for _ in range(tries):
        r = subprocess.run(vt + list(args), cwd=cwd, env=env, capture_output=True, text=True, timeout=900,
                           stdin=subprocess.DEVNULL)
        if r.returncode != 3:
            return r
    return r


SPEECH_OVERVIEW = False              # set by --speech-overview
_OVL_LOCK = threading.Lock()         # overlay observation format: drawing into one output folder at a time
TOOLS = 'vt'                         # set by --tools (run_eval.py, native.py): 'models' = the flat-tools ablation
PLAN_FROM = 'the question alone'     # what the plan was made from, as event.txt tells the agent (--plan)
PLAN_FROM_AGENT = 'the question and a look at the video'   # --plan agent (the wording DeepSeek's video-plan runs used)
SLURM = False                        # set by --slurm: the overview's passes run in the SLURM job too
OVERVIEW_TIMELINE_MAX_S = 600      # every-frame change timeline for clips up to 10 min; longer ones get the scene outline


PLAN_PROMPT = ('You prepare evidence for a question about a video WITHOUT answering it and without guessing the answer. '
               'From the question text alone, reply with JSON only:\n'
               '{"things": [{"name": "...", "tracked": true|false, "handled": true|false}],\n'
               ' "event": "...", "subject": "...", "contact": "...", "read": true|false, "motion": true|false}\n'
               '- things: up to 3 kinds of physical objects (not people, not places, not clothing) the question is '
               'about, 1-3 plain words an object detector would know ("ball", "metal strip", "red car"). Every flag '
               'defaults to false; set one true only if the question cannot be answered without that evidence.\n'
               '  tracked = the question asks where this thing came from, where it went, whether it is still there, or '
               'how many there are.\n'
               '  handled = the question asks what a person\'s hands do with this thing or how it is held, attached, '
               'turned, placed or lifted.\n'
               '- event: the moment the question hinges on, as it would look in the picture (at most 12 plain visual '
               'words). subject: the main person or thing to watch then, by appearance as the question describes it (at '
               'most 6 words, not a name). contact: the thing the subject touches or interacts with then (at most 4 '
               'words, or "").\n'
               '- read: the answer must be read off text or numbers shown on a display, clock, counter, sign or '
               'scoreboard in the video (not a shirt number used only to say who someone is).\n'
               '- motion: the question asks about things that really move by themselves in the scene (wind, water, '
               'lights, flags, crowds) - not about a hypothetical movement.\n\n'
               'Question: ')
CACHE_DIR = DEFAULT_RUNS / '_cache'
_plan_lock = threading.Lock()


def _parse_plan(text):
    j = json.loads(re.search(r'\{.*\}', text, re.S).group(0))
    things = []
    for t in (j.get('things') or [])[:3]:
        name = str(t.get('name', '')).strip()[:30] if isinstance(t, dict) else ''
        if name:
            things.append(dict(name=name, tracked=bool(t.get('tracked')), handled=bool(t.get('handled'))))
    return dict(things=things, **{k: str(j.get(k, '') or '').strip()[:90] for k in ('event', 'subject', 'contact')},
                **{k: bool(j.get(k)) for k in ('read', 'motion')})


def question_plan(question, route):
    """What evidence to prepare for this question: things to track or watch hands on, the moment it hinges on, and
    which optional passes to run. Text only (never the video or the answer). Cached across runs by question and
    prompt."""
    import hashlib
    path = CACHE_DIR / 'question_plan.json'
    key = hashlib.sha1((PLAN_PROMPT + question).encode()).hexdigest()
    with _plan_lock:
        cache = json.loads(path.read_text()) if path.exists() else {}
    if key in cache:
        return cache[key]
    if route not in THINGS_API:
        return {}
    url, envkey, model = THINGS_API[route]
    body = json.dumps(dict(model=model, messages=[{'role': 'user', 'content': PLAN_PROMPT + question}],
                           max_tokens=3000)).encode()
    plan = {}
    try:
        req = urllib.request.Request(url, data=body, headers={'Authorization': 'Bearer ' + os.environ[envkey],
                                                              'Content-Type': 'application/json'})
        text = json.load(urllib.request.urlopen(req, timeout=120))['choices'][0]['message']['content']
        plan = _parse_plan(text)
    except Exception:
        return {}                                      # not cached: the next run asks again
    with _plan_lock:
        cache = json.loads(path.read_text()) if path.exists() else {}
        cache[key] = plan
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return plan


# --plan agent (the planning ablation, DeepSeek; ablation-observation df41bd0): the plan is written by a dsh agent
# that may watch the video. Same PLAN_PROMPT; only the instruction sentence differs.
PLAN_AGENT_PROMPT = (PLAN_PROMPT.replace(
    'From the question text alone, reply with JSON only:',
    'You may watch the video ./{video} as much as you need first: extract frames, clips or contact sheets with '
    'ffmpeg or Python and open them with read_image. Then end your reply with the plan as JSON only, on the last '
    'lines, in this form:'))          # then the question and the environment line (no str.format: JSON braces)


def _plan_from_text(text):
    """The plan JSON in a reply (the last {...} block), normalised as question_plan does; None if there is none."""
    blocks = re.findall(r'\{(?:[^{}]|\{[^{}]*\})*\}', text or '', re.S)
    for b in reversed(blocks):
        try:
            j = json.loads(b)
        except ValueError:
            continue
        if not isinstance(j, dict) or 'things' not in j:
            continue
        things = []
        for t in (j.get('things') or [])[:3]:
            name = str(t.get('name', '')).strip()[:30] if isinstance(t, dict) else ''
            if name:
                things.append(dict(name=name, tracked=bool(t.get('tracked')), handled=bool(t.get('handled'))))
        return dict(things=things, **{k: str(j.get(k, '') or '').strip()[:90] for k in ('event', 'subject', 'contact')},
                    **{k: bool(j.get(k)) for k in ('read', 'motion')})
    return None


def agent_plan(q, src, args, out_dir, tag, trace, dsh_home, bin_dirs, gpu, timeout=None):   # 2026-12-06: 900 s planner cap removed (user: no time limits; rerun of the 49 cut planners)
    """The plan ablation: the same plan as question_plan, made by a dsh agent that can watch the video (its own shell
    with ffmpeg/OpenCV and read_image; no vt, never the answer) in a sandboxed workspace of its own. Resumed once if it
    ends without the JSON; {} (the question-independent overview) if it still has none. Trace in <trace>/plan/."""
    ws = out_dir / 'work' / (tag + '_plan')
    ptrace = trace / 'plan'
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    ptrace.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, ws / src.name)
    except OSError:
        shutil.copy2(src, ws / src.name)
    env_text = (AGENT_DIR / 'prompt_environment.txt').read_text().strip()
    prompt = PLAN_AGENT_PROMPT.replace('{video}', src.name) + q['question'] + '\n\n' + env_text
    (ptrace / 'prompt.txt').write_text(prompt)
    base = ['npx', '-y', DSH_PACKAGE, '--profile', 'headless', '--patch', str(AGENT_DIR / 'dsh_noweb.yml')]
    if args.route in ROUTE_PATCH:
        base += ['--patch', str(AGENT_DIR / ROUTE_PATCH[args.route])]
    env = agent_env(args, dsh_home, [d for d in bin_dirs if d.name not in ('bin', 'bin_sealed')], gpu)
    env.pop('VT_SERVER', None)
    started = time.monotonic()

    def call(cmd, name):
        left = max(120, timeout - (time.monotonic() - started)) if timeout else None
        with open(ptrace / f'stderr{name}.txt', 'w') as err:
            proc = subprocess.Popen(sandbox_cmd(cmd, ws, args, dsh_home), cwd=ws, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=err, text=True, start_new_session=True)
            killer = threading.Timer(left, lambda: os.killpg(proc.pid, signal.SIGKILL)) if left else None
            if killer:
                killer.start()
            try:
                out, _ = proc.communicate()
            finally:
                if killer:
                    killer.cancel()
        (ptrace / f'stdout{name}.txt').write_text(out or '')
        return out or ''

    plan = _plan_from_text(call(base + [prompt], ''))
    if plan is None:
        sid = newest_session_id(dsh_home, ws)
        if sid:
            plan = _plan_from_text(call(base + ['--session-id', sid, 'You stopped without the plan. Reply now with the '
                                                'plan as JSON only, in the form given above.'], '_resume'))
    copy_session(dsh_home, ws, ptrace)
    shutil.rmtree(ws, ignore_errors=True)
    (ptrace / 'plan.json').write_text(json.dumps(dict(plan=plan, seconds=round(time.monotonic() - started, 1)),
                                                 ensure_ascii=False, indent=1))
    return plan or {}


def _module_deps(name, seen=None):
    """The vtools source files a module depends on (itself plus its relative imports, transitively)."""
    seen = set() if seen is None else seen
    f = HERE / 'vtools' / f'{name}.py'
    if name in seen or not f.exists():
        return seen
    seen.add(name)
    src = f.read_text()
    for m in re.finditer(r'^\s*from \. import ([\w, ]+)|^\s*from \.(\w+) import', src, re.M):
        for dep in (m.group(1).replace(' ', '').split(',') if m.group(1) else [m.group(2)]):
            _module_deps(dep, seen)
    return seen


PASS_MODULE = {'origins': 'instances', 'handling': 'handling', 'replays': 'replays', 'find': 'search', 'zoom': 'looks',
               'read': 'read', 'motion': 'motion', 'body': 'body'}


def _pass_key(video, args):
    """Cache key of one overview pass: the video file, the arguments, and the source of the tool modules it uses."""
    import hashlib
    h = hashlib.sha1()
    st = video.stat()
    h.update(str(st.st_size).encode())
    with open(video, 'rb') as f:
        h.update(f.read(1 << 20))
        if st.st_size > (2 << 20):
            f.seek(st.st_size - (1 << 20))
            h.update(f.read(1 << 20))
    h.update(json.dumps(args).encode())
    for dep in sorted(_module_deps(PASS_MODULE[args[0]])):
        h.update((HERE / 'vtools' / f'{dep}.py').read_bytes())
    return h.hexdigest()


def prepare_overview(video, workspace, trace, plan=None, vt_server=None):
    """Evidence the agent sees from the start (VideoSeek found the overview is the tool that matters most, and agents
    tend to skip optional tools). Built by the runner outside the sandbox, into ./overview/. Raw evidence only.

    Always: sweep pages, camera motion, the every-frame change timeline, one people-tracking pass (first appearances,
    exits, posture drops - the completeness check that does not depend on the question's wording) and the event
    windows (a few seconds, dense). Chosen by the question (question_plan): per-thing tracking, hands on a thing,
    reading displays, the motion map. Replays are searched for always. GPU passes are cached across runs (CACHE_DIR/overview)."""
    plan = plan or {}
    out = workspace / 'overview'
    out.mkdir(exist_ok=True)
    env = dict(os.environ, VT_OUT=str(out), VT_RAW_JSON='1')     # the runner reads the JSON itself
    if vt_server and SLURM:               # --slurm: every pass runs in the job (vt decides); see `run` below
        env['VT_SERVER'] = vt_server
    vt = [str(HERE / 'bin' / 'vt')]
    # Overlay observation format (--observation overlay): the overview's files carry no measured values; each pass's
    # measurements are drawn on frames (vtools/observe.py) and the files point to those images.
    ovl = os.environ.get('VT_OBSERVATION') == 'overlay'

    def ovl_images(o, cmd, folder):
        """The overlay version of one pass's result: its own images plus the overlays drawn from its JSON."""
        from vtools import media, observe
        with _OVL_LOCK:                     # media.OUT_DIR is one global; overviews are built in parallel threads
            prev = media.OUT_DIR
            media.OUT_DIR = str(folder)
            try:
                return observe.to_overlay(o, dict(cmd=cmd, video=str(workspace / video.name))).get('images', [])
            except (Exception, SystemExit) as e:          # never let a drawing end the question (SystemExit
                log.append(f'overlay {cmd} failed: {type(e).__name__}: {e}')   # escaped here before: 17 questions)
                return list(o.get('images', []) or [])
            finally:
                media.OUT_DIR = prev
    if SLURM:   # in the job; vt index there is a GPU command and may answer STILL RUNNING: wait for it, as here
        run = lambda *a: _vt_until_done(vt, list(a), workspace, env, tries=40)
    else:
        run = lambda *a: subprocess.run(vt + list(a), cwd=workspace, env=env, capture_output=True, text=True, timeout=900)
    lines, log = [], [f'plan: {json.dumps(plan, ensure_ascii=False)}']
    slug = lambda t: re.sub(r'\W+', '_', t).strip('_')[:24] or 'x'

    def gpu_pass(label, args, tries=60):
        """One vt GPU command with its own folder ./overview/<label>/ - from the cache when this video, these
        arguments and this tool source have been run before. Returns the parsed result, or None if it failed."""
        sub = out / label
        cdir = CACHE_DIR / 'overview' / _pass_key(video, args)
        t0 = time.time()
        if (cdir / 'stdout.json').exists():
            shutil.copytree(cdir / 'files', sub, dirs_exist_ok=True)
            log.append(f'pass {label}: cached')
            return json.loads((cdir / 'stdout.json').read_text().replace('@@OV@@', str(sub)))
        sub.mkdir(exist_ok=True)
        r = _vt_until_done(vt, [args[0], video.name] + args[1:], workspace,
                           dict(os.environ, VT_OUT=str(sub), VT_SERVER=vt_server, VT_RAW_JSON='1'), tries=tries)
        try:
            o = json.loads(r.stdout)
        except ValueError:
            log.append(f'pass {label}: FAILED {r.stderr[-200:]!r}')
            return None
        tmp = cdir.parent / f'{cdir.name}.tmp{os.getpid()}_{threading.get_ident()}'
        try:
            (tmp / 'files').mkdir(parents=True, exist_ok=True)
            shutil.copytree(sub, tmp / 'files', dirs_exist_ok=True)
            (tmp / 'stdout.json').write_text(r.stdout.replace(str(sub), '@@OV@@'))
            os.replace(tmp, cdir)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)       # another worker cached it first
        log.append(f'pass {label}: ran in {time.time() - t0:.0f}s')
        return o

    try:
        info = json.loads(run('info', video.name).stdout)
        dur = info['duration']
        whole = ['--start', '0', '--end', f'{dur:.3f}']
        sw = json.loads(run('sweep', video.name).stdout)
        lines.append(f"- sweep_pNN.jpg ({len(sw['images'])} pages): the whole clip, one frame every {sw['every_s']} s, "
                     'in time order.')
        cam = json.loads(run('camera', video.name).stdout)
        if ovl:
            (out / 'camera.txt').write_text('How the camera moves over the clip, drawn on frames (arrow = where the '
                                            'camera turned in that shot or segment; ticks every 10 degrees; a ring = no '
                                            'turn): ' + ', '.join(ovl_images(cam, 'camera', out)) + '\n')
            lines.append('- camera.txt: how the camera moves (pans, tilts, turns per shot), drawn as arrows on frames.')
        else:
            (out / 'camera.txt').write_text('\n'.join(cam['shots'] + [''] + cam['camera_motion']
                                                      + ([f"confidence: {cam['confidence']}"] if cam.get('confidence') else [])
                                                      + ['', cam['note']]) + '\n')
            lines.append(f"- camera.txt: how the camera moves (pans, tilts, turns per shot, measured){'; LOW confidence on this clip' if (cam.get('confidence') or '').startswith('LOW') else ''}.")
        short = dur <= OVERVIEW_TIMELINE_MAX_S and bool(vt_server)

        def origin_block(th, o):
            if ovl:                         # the numbered boxes on each first-seen frame carry it
                return f'"{th}": where each one first appears and leaves view, numbered boxes on the frames: ' + \
                    ', '.join(o.get('images', []))
            rows = o.get('new_instances_by_first_appearance', [])[:8]
            return (f'"{th}" ({len(rows)} listed; images: {", ".join(o.get("images", []))}):\n' + '\n'.join(
                f"  {x['id']}: first seen {x['first_seen_s']}s at {x['first_box']}, {x['how']}"
                + (f"; touching a person: {x['touching_person']}" if 'touching_person' in x else '')
                + (f"; {x['gone']}" if x.get('gone') else '') for x in rows)
                + '\n  reappeared where another was just seen (probably the same thing): '
                + '; '.join(o.get('reappeared_where_another_was_seen', []))
                + '\n  leaving view, in time order: ' + '; '.join(o.get('instances_leaving_view_in_time_order', [])))

        blocks = []
        if short:
            # always: one pass following every person (first appearances, exits, posture drops)
            o = gpu_pass('people', ['origins', 'person'] + whole + ['--fps', '2', '--no-cap'])
            if o:
                blocks.append(origin_block('person', o))
                drops = [] if ovl else o.get('box_height_drops', [])      # overlay: the close-ups show the drops
                pimg = [im for im in o.get('images', []) if 'posture_' in im]
                (out / 'posture.txt').write_text(
                    'Brief drops in each person\'s box height (every person followed over the whole clip, 2 frames a '
                    'second; measured against the same person\'s height in the surrounding seconds, beyond 3x their '
                    'own jitter): bending, crouching, kneeling, falling - or being partly hidden. Look densely '
                    '(vt frames --fps 10, vt zoom --follow, vt body) around each time'
                    + (' shown in the close-ups.\n' if ovl else '.\n') + '\n'.join(drops)
                    + (f"\nimages (before / lowest): {', '.join(pimg)}" if pimg else '') + '\n')
                lines.append('- posture.txt: when anyone in view briefly bends, crouches or falls ('
                             + ('shown' if ovl else 'measured') + '), with before/lowest close-ups.')
            # chosen by the question: things whose comings and goings matter
            for th in [t['name'] for t in plan.get('things', []) if t.get('tracked')]:
                o = gpu_pass(f'origins_{slug(th)}', ['origins', th] + whole + ['--fps', '2', '--no-cap', '--with', 'person'])
                if o:
                    blocks.append(origin_block(th, o))
        if blocks:
            (out / 'origins.txt').write_text('Where each instance first appears (followed over the whole clip; linked by '
                                             'position between sampled frames, so check the crops):\n\n'
                                             + '\n\n'.join(blocks) + '\n')
            lines.append('- origins.txt: where each person' + ''.join(
                f', {t["name"]!r}' for t in plan.get('things', []) if t.get('tracked')) + ' first appears and leaves '
                'view (entering or leaving at an edge, appearing in someone\'s hands, disappearing through a door), '
                'with crops.')
        held = [t['name'] for t in plan.get('things', []) if t.get('handled')]
        if short and held:
            hb = []
            for th in held:
                o = gpu_pass(f'hands_{slug(th)}', ['handling', th, '--closeups'], tries=90)
                if o:
                    hb.append(f'"{th}" (images: {", ".join(ovl_images(o, "handling", out / f"hands_{slug(th)}") if ovl else o.get("images", [])) or "none"}):\n  '
                              + ('green border = hands on it on that frame, grey = not' if ovl else
                                 '\n  '.join(o.get('hands_on_segments_in_time_order', [])))
                              + ('\n  the hands close up on every frame (15 a second) around each segment - what they '
                                 'do (turn, grip, place) shows here:\n    '
                                 + '\n    '.join(s.split(': ', 1)[-1] if ovl else s
                                                 for s in o['hands_close_up_every_frame'])
                                 if o.get('hands_close_up_every_frame') else ''))
            if hb:
                (out / 'hands.txt').write_text('When people\'s hands are on each thing (over the whole clip, 2 frames a '
                                               'second; where hands are, not what they do - look at the close-ups of '
                                               'each segment):\n\n' + '\n\n'.join(hb) + '\n')
                lines.append(f'- hands.txt: when people\'s hands are on {", ".join(repr(t) for t in held)}, with hand '
                             'close-ups on every frame (moments of working on, holding, turning or placing them).')
        if short and plan.get('read'):
            o = gpu_pass('read', ['read'] + whole)
            if o and o.get('regions'):
                rb = [f"{r['region']} at {r['first_box']} ({r['frames_read']} frames read):\n  "
                      + '\n  '.join(r.get('per_second_reading_when_it_changes', []))
                      + ('\n  counting check: ' + '; '.join(r['counting_check']) if r.get('counting_check') else '')
                      for r in o['regions']]
                (out / 'read.txt').write_text('What signs, counters and displays say over the whole clip (OCR per '
                                              'second, majority of several reads; check the strips when few agree):\n\n'
                                              + '\n\n'.join(rb)
                                              + ('\n\nhow the numeric displays relate, in the units they show:\n  '
                                                 + '\n  '.join(o['counter_offsets_in_display_units'])
                                                 if o.get('counter_offsets_in_display_units') else '')
                                              + f"\n\nimages: {', '.join(o.get('images', []))}\n")
                lines.append('- read.txt: what the signs, counters and displays say over time, and how numeric '
                             'displays relate to each other.')
        replay_spans = []
        if short:                       # always: cheap once the clip's embeddings are cached, and the question's
            rp = gpu_pass('replays', ['replays'], tries=20)      # wording rarely says that a moment is shown twice
            if rp:
                (out / 'replays.txt').write_text('Later shots that re-show an earlier moment (replays, slow motion, '
                                                 'recaps)' + (', each shown as its frames above the matched original '
                                                              'frames' if ovl else '') + ':\n'
                                                 + ('' if ovl else '\n'.join(rp.get('replays', [])))
                                                 + (f"\nimages: {', '.join(rp.get('images', []))}" if rp.get('images') else '')
                                                 + '\n\n' + rp.get('note', '') + '\n')
                lines.append('- replays.txt: later shots that re-show an earlier moment (replays, slow motion), '
                             + ('shown.' if ovl else 'measured.'))
                for m in re.finditer(r'P\d+: ([\d.]+)-([\d.]+)s re-shows ([\d.]+)-([\d.]+)s', '\n'.join(rp.get('replays', []))):
                    replay_spans.append(tuple(float(v) for v in m.groups()))
        if plan.get('event') and vt_server:
            # event windows: the moment the question hinges on (located by a text search), seen densely from 5 s
            # before to 2 s after - the lead-up included - with crops that follow the subject and what it touches
            fo = gpu_pass('event_find', ['find', plan['event']], tries=20)
            try:
                hits = sorted(fo['results'][0]['hits'], key=lambda h: -h['score'])
            except (TypeError, KeyError, IndexError):
                hits = []
            picks = []
            for h in hits:
                if all(abs(h['seconds'] - p) >= 5 for p in picks):
                    picks.append(h['seconds'])
                if len(picks) == 2:
                    break
            eb = []
            for k, t in enumerate(picks, 1):
                s0, e0 = max(0.0, t - 5.0), min(dur, t + 2.0)
                b = [f'E{k}: the best-matching moment, from 5 s before to 2 s after' if ovl else
                     f'E{k}: best match at {t:.1f}s; dense window {s0:.1f}-{e0:.1f}s']
                try:
                    fr = json.loads(run('frames', video.name, '--start', f'{s0:.2f}', '--end', f'{e0:.2f}', '--fps',
                                        '10').stdout)
                    b.append('  every frame (10/s), whole picture: ' + ', '.join(fr.get('images', [])))
                except ValueError:
                    pass
                spans = [(s0, e0, '')] + [(r0, min(r1, r0 + 7.0), ' (replay of this moment)')
                                          for r0, r1, o0, o1 in replay_spans if o0 < e0 and o1 > s0][:1]
                for si, (a0, a1, tag) in enumerate(spans):
                    # 15 frames a second (a limb flick or a contact lasts about a tenth of a second), in pieces of
                    # at most 4.5 s because one follow-zoom call holds 72 frames
                    n_parts = max(1, -int(-(a1 - a0) // 4.5))
                    cuts = [a0 + (a1 - a0) * i / n_parts for i in range(n_parts + 1)]
                    for thing, margin in ((plan.get('subject'), '0.6'), (plan.get('contact'), '1.5')):
                        if not thing:
                            continue
                        imgs, missed = [], 0
                        for ci, (c0, c1) in enumerate(zip(cuts, cuts[1:])):
                            z = gpu_pass(f'event_E{k}_{slug(thing)}_{si}{ci}',
                                         ['zoom', '--follow', thing, '--margin', margin, '--start', f'{c0:.2f}',
                                          '--end', f'{c1:.2f}', '--fps', '15'], tries=20)
                            if z:
                                imgs += z.get('images', [])
                                missed += z.get('not_found_on', 0)
                        if ovl:                         # no times or counts in the text: the sheets are labelled
                            where = f'  {tag.strip(" ()")}: ' if tag else '  '
                            b.append(where + (f'15 frames a second, CLOSE UP following "{thing}": ' + ', '.join(imgs)
                                              if imgs else f'"{thing}" not found to follow'))
                        elif imgs:
                            b.append(f'  {a0:.1f}-{a1:.1f}s{tag}, 15 frames a second, CLOSE UP following "{thing}"'
                                     + (f' (not found on {missed} frames)' if missed else '') + ': ' + ', '.join(imgs))
                        else:
                            b.append(f'  {a0:.1f}-{a1:.1f}s{tag}: "{thing}" not found to follow')
                if plan.get('subject'):
                    subj = plan['subject']
                    mv = []
                    mid = (s0 + e0) / 2                     # two halves: vt motion holds 72 frames (15 a second)
                    for ci, (c0, c1) in enumerate(((s0, mid), (mid, e0))):
                        o = gpu_pass(f'event_E{k}_motion_{ci}', ['motion', subj, '--start', f'{c0:.2f}', '--end',
                                                                  f'{c1:.2f}'], tries=20)
                        if o:
                            mv += ([] if ovl else [f'    {x}' for x in o.get('movement', [])[1:]]) \
                                + [f"    images: {', '.join(o.get('images', []))}"]
                    if mv:
                        b.append(f'  HOW "{subj}" moves in this window, '
                                 + ('its path drawn on the frame (dots at equal time steps) and its poses:\n' if ovl else
                                    'measured on every frame (frames show poses; this states the movement):\n')
                                 + '\n'.join(mv))
                    o = gpu_pass(f'event_E{k}_body', ['body', subj, '--start', f'{s0:.2f}', '--end', f'{e0:.2f}',
                                                       '--fps', '10'], tries=30)
                    if o and o.get('images'):
                        b.append(f'  head, hands and feet of "{subj}" close up on every frame (what the head hits, what '
                                 f"the hands hold): {', '.join(o['images'])}"
                                 + (f" [{'; '.join(o.get('person_found', []))}]" if o.get('person_found') and not ovl else ''))
                eb.append('\n'.join(b))
            if eb:
                (out / 'event.txt').write_text(
                    f'The moment the question hinges on, described from {PLAN_FROM}: "{plan["event"]}" '
                    f'(subject "{plan.get("subject", "")}", touching "{plan.get("contact", "")}"). A text search placed '
                    + ('it in the windows below' if ovl else 'it at the times below')
                    + ' - it can be wrong: if these frames do not show that moment, find it '
                    'yourself. Each window starts 5 s before, because what decides the answer often happens just '
                    'before the moment the question names. Open the CLOSE UP images: in the whole picture the subject '
                    'can be too small to read.\n\n' + '\n\n'.join(eb) + '\n')
                lines.append(f'- event.txt: the moment the question hinges on ("{plan["event"]}"), seen frame by '
                             'frame from 5 s before to 2 s after, with close-ups following the subject and what it '
                             'touches.')
        if dur <= OVERVIEW_TIMELINE_MAX_S:
            if plan.get('motion'):
                mm = json.loads(run('motionmap', video.name).stdout)
                if (mm.get('confidence') or '').startswith('LOW'):
                    for im in mm.get('images', []):          # a misleading map is worse than none
                        Path(workspace / im).unlink(missing_ok=True) if not Path(im).is_absolute() else Path(im).unlink(missing_ok=True)
                    (out / 'motion.txt').write_text('No motion map for this clip. ' + (
                        'The camera moves through the scene too much to separate where things move.' if ovl
                        else mm['confidence']) + '\n')
                    lines.append('- motion.txt: why there is no motion map (the camera moves through the scene).')
                elif ovl:
                    (out / 'motion.txt').write_text('Where in the frame things move over the clip (camera motion '
                                                    'removed), as a heat map with numbered regions: '
                                                    + ', '.join(ovl_images(mm, 'motionmap', out)) + '\n')
                    lines.append('- motionmap_*.jpg and motion.txt: where in the frame things move over the whole clip '
                                 '(camera motion removed).')
                else:
                    (out / 'motion.txt').write_text('\n'.join(mm['regions_most_active_first'] + ['', 'confidence: ' +
                                                    mm.get('confidence', ''), mm['note']]) + '\n')
                    lines.append('- motionmap_*.jpg and motion.txt: where in the frame things move over the whole clip '
                                 '(camera motion removed), how often and at what rhythm.')
            tl = json.loads(run('timeline', video.name, '--start', '0', '--end', f'{dur:.3f}', '--top', '6').stdout)
            spikes = ', '.join(f"{s['spike']} {s['seconds']}s" for s in tl['spikes']) or 'none above threshold'
            cuts = ', '.join(f'{c}s' for c in tl['cuts_seconds'][:15]) or 'none'
            if ovl:
                lines.append('- timeline_0_*.jpg: change measured on every frame (camera shift removed), spikes marked '
                             'S1, S2, ... on the plot. spike_SN.jpg shows every frame around each spike.')
            else:
                lines.append(f'- timeline_0_*.jpg: change measured on every frame (camera shift removed). Spikes: {spikes}; '
                             f'cuts: {cuts}. spike_SN.jpg shows every frame around each spike.')
            if SPEECH_OVERVIEW:
                # for datasets with audio (off by default; same as harness_v03 --speech-overview): what is said
                tr = json.loads(run('index', 'transcript', video.name, '0', f'{dur + 1:.0f}').stdout)
                if tr.get('lines'):
                    (out / 'transcript.txt').write_text(
                        'What is said in this video (speech recognised from the audio track by Whisper; times are '
                        'when each line starts; names and unclear words can be wrong):\n' + '\n'.join(tr['lines']) + '\n')
                    lines.append(f"- transcript.txt: what is said in the video, with times ({len(tr['lines'])} lines, "
                                 'recognised from the audio).')
        else:
            ov = run('index', 'overview', video.name)
            (out / 'outline.txt').write_text(ov.stdout)
            lines.append('- outline.txt: the scene list of this long video (times and what is said). Use '
                         '`vt index search` / `vt find` to locate moments, then look at the frames.')
    except Exception as e:                        # the overview is a help; never block the question on it
        log.append(f'overview failed: {type(e).__name__}: {e}')
    (trace / 'overview_log.txt').write_text('\n'.join(log + lines))
    if TOOLS == 'models':
        lines = [l.replace('`vt index search` / `vt find`', '`whisper` / `siglip`') for l in lines]
    head = ('Overview, prepared before you started, in ./overview/ (open these images first, then decide where to '
            'look closely; they are spaced samples and change measurements, so brief or small things can still be '
            'missed):')
    return head + '\n' + '\n'.join(lines) if lines else 'Overview: not available for this video.'


def run_one(q, idx, args, out_dir, dsh_home, bin_dirs, extras, lock, preds_path, gpu_slots, sample=1):
    gpu = gpu_slots.get() if gpu_slots else None    # one slot per worker (4 per GPU with 8 workers), returned when done
    try:
        return _run_one(q, idx, args, out_dir, dsh_home, bin_dirs, extras, lock, preds_path, gpu, sample)
    finally:
        if gpu_slots:
            gpu_slots.put(gpu)


def _run_one(q, idx, args, out_dir, dsh_home, bin_dirs, extras, lock, preds_path, gpu, sample=1):
    src = args.dataset / q['video_path']
    tag = f'q{idx:04d}' + (f'_s{sample}' if getattr(args, 'samples', 1) > 1 else '')
    workspace = out_dir / 'work' / tag
    trace = out_dir / 'traces' / tag
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    trace.mkdir(parents=True, exist_ok=True)
    video = workspace / src.name
    try:
        os.link(src, video)
    except OSError:
        shutil.copy2(src, video)
    server = getattr(args, 'vt_servers', {}).get(gpu) if getattr(args, 'vt_servers', None) else None
    if args.slurm and server and q['video_path'] in getattr(args, 'index_videos', ()):
        # --slurm: the transcript/scene index is built in the job (vt index is a GPU command), from this workspace
        # (waited for until done, as the build before the run is without --slurm)
        _vt_until_done([str(HERE / 'bin' / 'vt')], ['index', 'build', video.name], workspace,
                       dict(os.environ, VT_SERVER=server), tries=200)
    if args.overview:
        plan = ({} if not args.origins else
                agent_plan(q, src, args, out_dir, tag, trace, dsh_home, bin_dirs, gpu) if args.plan == 'agent' else
                question_plan(q['question'], args.route))
        extras = extras + [prepare_overview(video, workspace, trace, plan, server)]
    prompt = build_prompt(q, src.name, extras)
    (trace / 'prompt.txt').write_text(prompt)
    cmd = ['npx', '-y', DSH_PACKAGE, '--profile', 'headless', '--patch', str(AGENT_DIR / 'dsh_noweb.yml')]
    if args.route in ROUTE_PATCH:
        cmd += ['--patch', str(AGENT_DIR / ROUTE_PATCH[args.route])]
    cmd.append(prompt)
    full = sandbox_cmd(cmd, workspace, args, dsh_home)
    env = agent_env(args, dsh_home, bin_dirs, gpu)
    if getattr(args, 'vt_servers', None) and gpu in args.vt_servers:
        env['VT_SERVER'] = args.vt_servers[gpu]
    started, error, timed_out = time.monotonic(), None, False
    with open(trace / 'stderr.txt', 'w') as err:
        proc = subprocess.Popen(full, cwd=workspace, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=err, text=True, start_new_session=True)
        killer = threading.Timer(args.timeout, lambda: os.killpg(proc.pid, signal.SIGKILL))
        killer.start()
        try:
            stdout, _ = proc.communicate()
        finally:
            killer.cancel()
    stdout = stdout or ''
    (trace / 'stdout.txt').write_text(stdout)
    if proc.returncode is not None and proc.returncode < 0:
        timed_out = True
        if not ANSWER_LINE.search(stdout):
            error = f'killed after {args.timeout}s without an answer'
    elif proc.returncode != 0:
        error = f'exit {proc.returncode}: ' + (trace / 'stderr.txt').read_text()[-400:].strip()
    copy_session(dsh_home, workspace, trace)
    # A turn that ended without an answer (the model stopped after reasoning) is resumed once to ask for it.
    resumed_for_answer = False
    if not error and not ANSWER_LINE.search(stdout):
        sid = newest_session_id(dsh_home, workspace)
        if sid:
            task = ('You stopped without giving a final answer. Using what you have already found, answer the question '
                    f'now.\n\n{MARKER}\nANSWER: <your answer>')
            left = max(300, args.timeout - (time.monotonic() - started))
            with open(trace / 'stderr_resume.txt', 'w') as err:
                proc3 = subprocess.Popen(sandbox_cmd(cmd[:-1] + ['--session-id', sid, task], workspace, args, dsh_home),
                                         cwd=workspace, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=err, text=True, start_new_session=True)
                killer = threading.Timer(left, lambda: os.killpg(proc3.pid, signal.SIGKILL))
                killer.start()
                try:
                    out3, _ = proc3.communicate()
                finally:
                    killer.cancel()
            (trace / 'stdout_resume.txt').write_text(out3 or '')
            if ANSWER_LINE.search(out3 or ''):
                stdout, resumed_for_answer = out3, True
            copy_session(dsh_home, workspace, trace)
    first_answer, reconciled = None, None
    if args.reconcile and not error and ANSWER_LINE.search(stdout):
        digest = (models_digest if TOOLS == 'models' else measurement_digest)(trace / 'session.jsonl')
        unopened = unopened_evidence(trace / 'session.jsonl', workspace)
        sid = newest_session_id(dsh_home, workspace)
        if sid:
            first_answer = ANSWER_LINE.findall(stdout)[-1].strip()
            task = (RECONCILE.replace('your vt commands', 'your model commands') if TOOLS == 'models' else RECONCILE).format(
                digest=digest or f'(no {TOOLS} measurements were run)', marker=MARKER,
                                    unopened=UNOPENED.format(files='\n'.join(unopened)) if unopened else '')
            (trace / 'reconcile_prompt.txt').write_text(task)
            rcmd = cmd[:-1] + ['--session-id', sid, task]
            left = max(300, args.timeout - (time.monotonic() - started))
            with open(trace / 'stderr_reconcile.txt', 'w') as err:
                proc2 = subprocess.Popen(sandbox_cmd(rcmd, workspace, args, dsh_home), cwd=workspace, env=env,
                                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, text=True,
                                         start_new_session=True)
                killer = threading.Timer(left, lambda: os.killpg(proc2.pid, signal.SIGKILL))
                killer.start()
                try:
                    out2, _ = proc2.communicate()
                finally:
                    killer.cancel()
            out2 = out2 or ''
            (trace / 'stdout_reconcile.txt').write_text(out2)
            if ANSWER_LINE.search(out2):
                stdout, reconciled = out2, True
            else:
                reconciled = False                      # keep the first answer
            copy_session(dsh_home, workspace, trace)
    if (workspace / 'vt_out').is_dir():
        shutil.copytree(workspace / 'vt_out', trace / 'vt_out', dirs_exist_ok=True)
    matches = ANSWER_LINE.findall(stdout)
    pred = matches[-1].strip() if matches else (stdout.strip() or None)
    rec = dict(index=idx, video_path=q['video_path'], source_task=q.get('source_task'), answer_type=q['answer_type'],
               question=q['question'], answer=q['answer'], prediction=pred, answer_line_found=bool(matches),
               correct=None if error else score(q, pred), raw_response=stdout.strip(), error=error,
               timed_out=timed_out, wall_seconds=round(time.monotonic() - started, 1), trace=str(trace),
               agent=DSH_PACKAGE, route=args.route, model=os.environ.get('VR_LLM_MODEL', DEFAULT_MODEL[args.route]),
               vtools=args.vtools, overview=args.overview, gpu=gpu, first_answer=first_answer, reconciled=reconciled,
               resumed_for_answer=resumed_for_answer, sample=sample)
    if 'rubric_criteria' in q:
        rec['rubric_criteria'] = q['rubric_criteria']
    with lock:
        with open(preds_path, 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    shutil.rmtree(workspace, ignore_errors=True)
    return rec


RECONCILE = """Before your answer is final: below is every measurement your vt commands returned in this session.

{digest}

{unopened}For each measurement that bears on the question, say in one line whether your answer agrees with it. If your answer contradicts a measurement, do one of two things: open the specific frames or images that show the measurement is wrong (you can still run vt and look), or change your answer to fit the measurement. How the picture looks at a glance, ground rows or apparent sizes, and recalled knowledge of the place do not override a measurement on their own. Then check your answer against the question and against yourself: it must answer every part of the question, and it must say the same as your own findings above - if your reasoning concludes something (for example that neither of two people could reach a thing), the ANSWER line must state that conclusion, not a different one. If the person or thing the question is about changes posture or moves suddenly at some moment (posture.txt, event.txt, vt motion), say what it is doing at that moment and whether the question is really about that moment, before settling on another one. Then give your final answer.

{marker}
ANSWER: <your answer>"""

UNOPENED = """First, evidence that was prepared for this question and that you have not opened yet (close-ups on every frame of the moment the question hinges on, of the hands on the things it names, and of posture changes):

{files}

Open each of these images now and say in one line what it shows, before anything else. A conclusion that something did not happen, or about how something is held or done, is not final while a close-up of that moment is unopened.

"""

DIGEST_KEYS = ['metric_3d_table_closest_first', 'scale_check', 'reach', 'sightlines', 'NOT_FOUND',
               'per_second_reading_when_it_changes', 'counting_check', 'new_instances_by_first_appearance',
               'heading_toward_the_region_at_the_end', 'region_events_in_time_order', 'shots', 'confidence',
               'most_changing', 'summary', 'timeline', 'instances_leaving_view_in_time_order', 'box_height_drops', 'replays', 'counter_offsets_in_display_units',
               'hands_on_segments_in_time_order']


def code_version():
    """The harness code this run uses: the git commit, whether the working tree differs from it, and a hash of the
    harness sources (so a run can be tied to exact code even when changes are uncommitted)."""
    import hashlib
    git = lambda *a: subprocess.run(['git', '-C', str(HERE), *a], capture_output=True, text=True).stdout.strip()
    h = hashlib.sha1()
    for f in sorted([HERE / 'run_eval.py', *HERE.glob('prompt*.txt'), *(HERE / 'vtools').glob('*.py'),
                     *(HERE / 'agent').glob('*.yml')]):
        h.update(f.name.encode() + f.read_bytes())
    return dict(commit=git('rev-parse', 'HEAD'), dirty=bool(git('status', '--porcelain', '--', str(HERE))),
                harness_dir=HERE.name, source_sha1=h.hexdigest())


def unopened_evidence(session_path, workspace, limit=14):
    """Prepared close-ups (./overview/<pass>/...) that the agent never opened, most relevant first: the event
    windows, then hand close-ups, then posture changes. Relative paths with what each is."""
    # opened = passed to the image-reading tool; a path that only appears in a text file the agent printed (event.txt
    # and hands.txt list every close-up) does not count
    opened = set()
    try:
        with open(session_path, errors='ignore') as fh:
            for line in fh:
                if '"read_image"' not in line:
                    continue
                try:
                    msg = json.loads(line)
                    blocks = msg['data']['message']['content'] if msg.get('type') == 'assistant/message' else []
                except (ValueError, KeyError, TypeError):
                    continue
                for b in blocks:
                    if b.get('type') == 'tool-call' and b.get('name') == 'read_image':
                        try:
                            opened.add(json.loads(b.get('arguments') or '{}').get('file_path', ''))
                        except ValueError:
                            pass
    except OSError:
        return []
    text = '\n'.join(opened)
    ov = Path(workspace) / 'overview'
    groups = [('event_E', 'close-up of the moment the question hinges on'),
              ('hands_', 'hands on a thing the question names, every frame'),
              ('people', 'a person bending, crouching or falling (before / lowest)')]
    out = []
    for prefix, what in groups:
        for d in sorted(p for p in ov.glob(prefix + '*') if p.is_dir()):
            for f in sorted(d.glob('*.jpg')):
                if prefix == 'hands_' and not f.name.startswith('handsclose'):
                    continue
                if prefix == 'people' and not f.name.startswith('posture'):
                    continue
                if f'{d.name}/{f.name}' in text:
                    continue
                out.append(f'- overview/{d.name}/{f.name}  ({what})')
    return out[:limit]


def measurement_digest(session_path, limit=12000):
    """The measurement lines of every vt result in the session (the agent's own evidence), newest last."""
    if not session_path.exists():
        return ''
    dec = json.JSONDecoder()
    blocks, seen = [], set()
    for line in session_path.read_text(errors='replace').splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get('type') != 'tool/result':
            continue
        content = ev.get('data', {}).get('message', {}).get('content', [])
        text = ''.join(c.get('text', '') for c in content if isinstance(c, dict))
        m = re.search(r'"command": "(\w+)"', text)
        if not m or not any(k in text for k in DIGEST_KEYS):
            continue
        parts = []
        for k in DIGEST_KEYS:
            i = text.find(f'"{k}": ')
            if i < 0:
                continue
            try:
                val, _ = dec.raw_decode(text, i + len(k) + 4)
            except ValueError:
                continue
            if k == 'scale_check' and isinstance(val, list):
                checks = [v for v in val if '->' in str(v)]
                ok = sum('consistent' in str(v) for v in checks)
                parts.append(f'  scale_check: {ok} of {len(checks)} objects of known size measure consistent with '
                             'their standard size')
            elif isinstance(val, list):
                val = [json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else str(v) for v in val][:16]
                parts.append(f'  {k}: ' + ' | '.join(val))
            elif val:
                parts.append(f'  {k}: {val}')
        call = ev.get('data', {}).get('message', {}).get('toolCallId', '')
        block = f'vt {m.group(1)}:\n' + '\n'.join(parts)
        if parts and block not in seen:
            seen.add(block)
            blocks.append(block)
    text = '\n\n'.join(blocks)
    return text[-limit:] if len(text) > limit else text


def models_digest(session_path, limit=12000, per=900):
    """Tool-menu ablation: every model command output in the session (compact JSON, newest last) - the counterpart of
    measurement_digest, which reads the intent-level keys of vt results."""
    if not session_path.exists():
        return ''
    blocks, seen = [], set()
    for line in session_path.read_text(errors='replace').splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get('type') != 'tool/result':
            continue
        text = ''.join(c.get('text', '') for c in ev.get('data', {}).get('message', {}).get('content', [])
                       if isinstance(c, dict))
        m = re.search(r'"command": "(sam3|sam3-video|siglip|siglip-embed|depth-anything|moge|vitpose|text-detect|ocr|whisper|flow|'
                      r'framediff|camera-shift)"', text)
        if not m:
            continue
        i = text.find('{')
        try:
            obj, _ = json.JSONDecoder().raw_decode(text, i)
        except ValueError:
            continue
        block = f'{m.group(1)}: ' + json.dumps(obj, ensure_ascii=False)[:per]
        if block not in seen:
            seen.add(block)
            blocks.append(block)
    text = '\n\n'.join(blocks)
    return text[-limit:] if len(text) > limit else text


def newest_session_id(dsh_home, workspace):
    dirs = sorted((p for p in session_dir(dsh_home, workspace).glob('session-*') if p.is_dir()),
                  key=lambda p: p.stat().st_mtime)
    return dirs[-1].name if dirs else None


def copy_session(dsh_home, workspace, trace):
    """Decompress the agent's full session log (every reasoning block and tool call) next to the trace."""
    # Only the newest session: a retried question leaves earlier (errored) sessions in the same folder.
    for z in sorted(session_dir(dsh_home, workspace).glob('*/*.zst*'), key=lambda p: p.stat().st_mtime)[-1:]:
        try:
            import zstandard
            with open(z, 'rb') as fi, open(trace / 'session.jsonl', 'wb') as fo:
                zstandard.ZstdDecompressor().copy_stream(fi, fo)
        except Exception:
            shutil.copy2(z, trace / z.name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True, help='folder with vstat_qa_clean.json and the videos')
    p.add_argument('--name', required=True, help='run name (folder under --runs)')
    p.add_argument('--index', type=int, action='append', default=[], help='1-based question index (repeatable)')
    p.add_argument('--all', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--timeout', type=int, default=3600)
    p.add_argument('--vtools', action='store_true', help='add vt to the shell and the tools paragraph to the prompt')
    p.add_argument('--origins', action='store_true',
                   help='with --overview: put a first-appearance table for up to 3 things named in the question '
                        '(picked by a text-only call on the question) in ./overview/origins.txt')
    p.add_argument('--plan', choices=['text', 'agent'], default='text',
                   help='with --origins: what the plan is made from: text = the question alone, one text-only call '
                        '(Perception-as-Text); agent = a dsh agent that may watch the video first (own shell, frames '
                        'and contact sheets, read_image; no vt; the planning ablation)')
    p.add_argument('--plan-agent', dest='plan', action='store_const', const='agent',
                   help='the same as --plan agent (the flag the reported runs used)')
    p.add_argument('--reconcile', action='store_true',
                   help='with --vtools: after the answer, resume the session with every measurement its vt calls '
                        'returned and ask it to reconcile its answer with them (final answer = the reconciled one)')
    p.add_argument('--overview', action='store_true',
                   help='with --vtools: put a sweep, an every-frame change timeline (<= 10 min) or the scene outline '
                        '(longer) in ./overview/ before the agent starts, and point the prompt at it')
    p.add_argument('--no-whisper', action='store_true', help='omit the speech-toolbox environment line')
    p.add_argument('--route', choices=['deepseek', 'kaggle', 'openai', 'openrouter'], default='deepseek')
    p.add_argument('--speech-overview', action='store_true',
                   help='also put the Whisper transcript of videos up to 10 min that have speech in ./overview/ '
                        '(off by default; HSS videos have no audio)')
    p.add_argument('--tools', choices=['vt', 'models'], default='vt',
                   help='with --vtools: the agent\'s action interface. vt = the intent-level commands (v5); vm = the '
                        'tool-menu ablation: each model behind vt as a flat command of its own (SAM3, SigLIP 2, Depth Anything, MoGe-3, ViTPose, '
                        'OCR, Whisper) and signal tools run directly, raw outputs. The overview is the same in both.')
    p.add_argument('--samples', type=int, default=1,
                   help='answer each question this many times, independently (aggregate with aggregate_samples.py)')
    p.add_argument('--runs', type=Path, default=DEFAULT_RUNS)
    p.add_argument('--slurm', action='store_true',
                   help='with --vtools: run the vt servers as a SLURM GPU job (vt_slurm.py; slurm: in config.yaml), '
                        'the agents on this machine')
    p.add_argument('--observation', choices=['json', 'overlay'], default='json',
                   help='how vt results reach the agent: json (v5: measurements as JSON, plus images) or overlay '
                        '(ablation: images only, every measurement drawn on frames; see vtools/observe.py)')
    args = p.parse_args()
    if args.tools == 'models' and args.observation == 'overlay':
        p.error('--tools models and --observation overlay are separate ablations; use one of them')
    if args.plan == 'agent' and not args.origins:
        p.error('--plan agent needs --origins (the plan is only made with --origins)')
    if args.observation == 'overlay':
        os.environ['VT_OBSERVATION'] = 'overlay'          # before the GPU servers and agents start: both inherit it
    else:
        os.environ.pop('VT_OBSERVATION', None)
    args.dataset = args.dataset.resolve()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.name):
        sys.exit('--name must be a safe folder name')
    key = ROUTE_KEY[args.route]
    if not os.environ.get(key):
        sys.exit(f'{key} is not set: add its key file under keys: in config.yaml (or source the key file)')
    for tool in ('bwrap', 'npx', 'ffmpeg'):
        if not shutil.which(tool):
            sys.exit(f'{tool} not found on PATH (see README.md)')
    questions = load_questions(args.dataset)
    picked = list(range(1, len(questions) + 1)) if args.all else sorted(set(args.index))
    if not picked:
        sys.exit('Give --index N (repeatable) or --all')
    out_dir = (args.runs / args.name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / 'predictions.jsonl'
    done = set()
    if preds_path.exists():
        for line in preds_path.read_text().splitlines():
            r = json.loads(line)
            if not r.get('error'):
                done.add((r['index'], r.get('sample', 1)))
    todo = [(i, k) for k in range(1, args.samples + 1) for i in picked if (i, k) not in done]
    # resolved: the sandbox binds this path, and a symlinked home (e.g. ~/.dsh_home -> a data disk) would point
    # outside it, so dsh could not create its session folder
    dsh_home = Path(os.environ.get('VT_DSH_HOME', HOME / '.dsh_home')).expanduser().resolve()
    bin_dirs = []
    agent_py = Path(os.environ.get('VT_AGENT_PYTHON', HERE / 'agent-env' / 'bin' / 'python'))
    if agent_py.exists():                         # the agent's own python3 (numpy, OpenCV, Pillow, faster-whisper)
        shim = HERE / '.agent_bin'                # outside the run folders, which the sandbox hides
        shim.mkdir(exist_ok=True)
        # A wrapper script, not a symlink: Python finds its venv (pyvenv.cfg) from the path it is started by, so a
        # symlink in .agent_bin/ started the bare system interpreter without NumPy/OpenCV/Pillow/faster-whisper.
        for n in ('python3', 'python'):         # written beside and renamed over: runs starting at once share it
            tmp = shim / f'.{n}.{os.getpid()}'
            tmp.write_text(f'#!/bin/sh\nexec "{agent_py}" "$@"\n')
            tmp.chmod(0o755)
            os.replace(tmp, shim / n)
        bin_dirs.append(shim)
        # Fail before any paid call if the agent's python3 lacks what the environment paragraph promises.
        probe = subprocess.run([str(shim / 'python3'), '-c', 'import numpy, cv2, PIL, faster_whisper'],
                               capture_output=True, text=True)
        if probe.returncode:
            sys.exit(f'agent python3 ({agent_py}) is missing packages:\n{probe.stderr[-600:]}')
    else:
        print(f'warning: no agent python at {agent_py}; agents get the system python3', file=sys.stderr)
    extras = [] if args.no_whisper else [(AGENT_DIR / 'prompt_environment.txt').read_text().strip()]
    if args.vtools:
        globals()['TOOLS'] = args.tools
        arm_bin = 'bin_tools' if args.tools == 'models' else 'bin_sealed' if args.observation == 'overlay' else 'bin'
        bin_dirs.insert(0, HERE / arm_bin)
        extras.append((HERE / ('prompt_tools.txt' if args.tools == 'models' else 'prompt_vtools.txt')).read_text().strip())
        if args.speech_overview:
            globals()['SPEECH_OVERVIEW'] = True
        if args.plan == 'agent':
            globals()['PLAN_FROM'] = PLAN_FROM_AGENT
        if args.slurm:
            globals()['SLURM'] = True
        if args.slurm:
            args.agent_mounts = agent_remote_mounts(args, dsh_home, bin_dirs)
        long = [i for i in sorted({i for i, _ in todo}) if args.speech_overview or float(subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0',
             str(args.dataset / questions[i - 1]['video_path'])], capture_output=True, text=True).stdout.strip() or 0) > 600]
        args.index_videos = {questions[i - 1]['video_path'] for i in long}
        for n, i in enumerate([] if args.slurm else sorted({questions[i - 1]['video_path']: i for i in long}.values()), 1):
            v = args.dataset / questions[i - 1]['video_path']
            print(f'[index {n}/{len(long)}] building transcript/scene index for {v.name}', flush=True)
            subprocess.run([str(HERE / 'bin' / 'vt'), 'index', 'build', str(v)], stdout=subprocess.DEVNULL)
    # Warm-up: the first dsh call installs the package and its headless profile; doing it once here avoids several
    # workers racing to install into the same DSH_HOME, and checks the configuration before any paid call.
    warm = ['npx', '-y', DSH_PACKAGE, '--profile', 'headless', '--patch', str(AGENT_DIR / 'dsh_noweb.yml')]
    if args.route in ROUTE_PATCH:
        warm += ['--patch', str(AGENT_DIR / ROUTE_PATCH[args.route])]
    chk = subprocess.run(warm + ['--dump-config'], env=agent_env(args, dsh_home, bin_dirs), capture_output=True,
                         text=True, timeout=900)
    if chk.returncode:
        sys.exit('dsh preflight failed:\n' + (chk.stderr or chk.stdout)[-1500:])
    if '"search": false' not in chk.stdout and 'search: false' not in chk.stdout:
        sys.exit('dsh preflight: web search is not disabled (dsh_noweb.yml not applied); refusing to run')
    if args.overview and not args.vtools:
        sys.exit('--overview needs --vtools')
    json.dump(dict(dataset=str(args.dataset), picked=picked, vtools=args.vtools, overview=args.overview,
                   reconcile=args.reconcile, origins=args.origins, plan=args.plan if args.origins else None, plan_agent=args.origins and args.plan == 'agent',
                   route=args.route, slurm=args.slurm,
                   model=os.environ.get('VR_LLM_MODEL', DEFAULT_MODEL[args.route]), agent=DSH_PACKAGE, timeout=args.timeout,
                   whisper=not args.no_whisper, samples=args.samples, speech_overview=args.speech_overview,
                   observation=args.observation, tools=args.tools if args.vtools else None,
                   code=code_version()),
              open(out_dir / 'run.json', 'w'), indent=1)
    print(f'{args.name}: {len(todo)} to run ({len([d for d in done if d[0] in set(picked)])} already done), '
          f'{args.samples} sample(s) per question, {args.workers} at a time; '
          f'vtools={args.vtools}', flush=True)
    lock = threading.Lock()
    servers = None
    if args.vtools and args.slurm:                  # vt servers as a SLURM GPU job (vt_slurm.py)
        import vt_slurm
        servers = vt_slurm.start(out_dir / 'work', out_dir, int(os.environ.get('VT_SLURM_GPUS', '1')), args.name)
    gpus = list(servers) if servers else visible_gpus()
    # VT_SERVERS_PER_GPU (2026-11-25): a vt server runs one job at a time and leaves its GPU partly idle, so several
    # servers per GPU raise throughput; slot "0.1" = second server on GPU 0. Scheduling only; results unchanged.
    k = int(os.environ.get('VT_SERVERS_PER_GPU', '1'))
    if k > 1 and not servers:
        gpus = [f'{g}.{j}' for j in range(k) for g in gpus]
    gpu_slots = None
    if gpus:                                      # workers spread round-robin: 8 workers on 2 GPUs = 4 per GPU
        gpu_slots = queue.Queue()
        for n in range(args.workers):
            gpu_slots.put(gpus[n % len(gpus)])
    print(f'GPUs for agents: {",".join(gpus) or "none"}', flush=True)
    if servers is None:
        servers = start_vt_servers(gpus, out_dir / 'work', out_dir) if args.vtools and gpus else {}
    args.vt_servers = {g: url for g, (url, _) in servers.items()}
    try:
        _run_pool(args, questions, todo, out_dir, dsh_home, bin_dirs, extras, lock, preds_path, gpu_slots)
    finally:
        for _, proc in servers.values():
            proc.terminate()
    _summary(args, picked, preds_path)


def _run_pool(args, questions, todo, out_dir, dsh_home, bin_dirs, extras, lock, preds_path, gpu_slots):
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, questions[i - 1], i, args, out_dir, dsh_home, bin_dirs, extras, lock,
                            preds_path, gpu_slots, k): (i, k) for i, k in todo}
        for f in as_completed(futs):
            i, k = futs[f]
            i = f'{i}' + (f' s{k}' if args.samples > 1 else '')
            try:
                r = f.result()
                mark = {True: 'RIGHT', False: 'wrong', None: '(open)' if not r['error'] else 'ERROR'}[r['correct']]
                print(f"[q{i}] {mark} {r['wall_seconds']}s: {str(r['prediction'])[:120]!r}"
                      + (f" (gold {str(r['answer'])[:80]!r})" if r['answer_type'] != 'open' else '')
                      + (f" ERROR {r['error'][:200]}" if r['error'] else ''), flush=True)
            except Exception as e:
                print(f'[q{i}] RUNNER ERROR {type(e).__name__}: {e}', flush=True)


def _summary(args, picked, preds_path):
    if not preds_path.exists():
        return
    rows = {}
    for line in preds_path.read_text().splitlines():
        r = json.loads(line)
        if r['index'] in picked:
            rows[(r['index'], r.get('sample', 1))] = r      # latest attempt per question and sample
    closed = [r for r in rows.values() if r['correct'] is not None]
    print(f'{args.name}: {sum(r["correct"] for r in closed)}/{len(closed)} closed-form correct; '
          f'{sum(1 for r in rows.values() if r["error"])} errors; '
          f'{sum(1 for r in rows.values() if r["answer_type"] == "open" and not r["error"])} open answers to judge; '
          f'predictions: {preds_path}')


if __name__ == '__main__':
    main()
