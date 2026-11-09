#!/usr/bin/env python3
"""Lean evaluation runner: bare DeepSeek agent (dsh) on a dataset, optionally with the vt video tools.

Reproduces the bare baseline used on Della (scripts/evaluation/run_deepseek_bare_sample.sh + agent_evaluation.py):
same prompt template, integrity paragraph, ANSWER contract and environment line, the same agent CLI version and profile
with web tools off, the same 3600 s limit. --vtools adds only `vt` on PATH and one prompt paragraph.

Isolation: every agent runs in bubblewrap with its own PID namespace (when it ends or is killed, everything it started
ends too), and with the dataset (gold answers), all run folders except its own workspace, ~/.secrets, Hugging Face
dataset caches and other questions' agent sessions hidden.

  python run_eval.py --dataset DATA_DIR --name hss_bare_01 --workers 8 --index 1 --index 5 ...
  python run_eval.py --dataset DATA_DIR --name hss_vtools_01 --workers 8 --vtools --all
Rerunning the same --name resumes (finished questions are skipped; failed ones are retried).

Setup (once per machine): see harness/README.md (agent CLI, agent python environment, Whisper models, keys).
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE / 'agent'
HOME = Path.home()
DEFAULT_RUNS = Path(os.environ.get('VT_RUNS', HERE.parent / 'runs'))
DSH_PACKAGE = os.environ.get('DSH_PACKAGE', '@deepseek-ai/dsh@0.2.1-rc.2')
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


def sandbox_cmd(cmd, workspace, args, dsh_home):
    """bwrap around cmd: own PID namespace, hidden answers/secrets/other runs, only this workspace's sessions."""
    b = ['bwrap', '--dev-bind', '/', '/', '--proc', '/proc', '--unshare-pid', '--die-with-parent']
    hide = [args.dataset.resolve(), args.runs.resolve(), HOME / '.secrets']
    hide += sorted((HOME / '.cache' / 'huggingface' / 'hub').glob('datasets--*'))
    hide += [Path(p) for p in os.environ.get('VT_SANDBOX_HIDE', '').split(':') if p]
    for h in hide:
        if h.exists():
            b += ['--tmpfs', str(h)]
    b += ['--bind', str(workspace), str(workspace)]          # re-expose this question's workspace inside runs/
    mine = session_dir(dsh_home, workspace)
    mine.mkdir(parents=True, exist_ok=True)
    (dsh_home / 'storages').mkdir(parents=True, exist_ok=True)
    b += ['--tmpfs', str(dsh_home / 'sessions'), '--bind', str(mine), str(mine), '--tmpfs', str(dsh_home / 'storages')]
    return b + ['--chdir', str(workspace), '--'] + cmd


def agent_env(args, dsh_home, bin_dirs):
    env = dict(os.environ)
    env.update(DSH_HOME=str(dsh_home), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHON_CPU_COUNT='4', HF_HUB_OFFLINE='1')
    env['PATH'] = ':'.join([str(p) for p in bin_dirs] + [env.get('PATH', '')])
    for k in ('VIDEO', 'TASKS', 'QGREP', 'LIMIT'):
        env.pop(k, None)
    return env


def run_one(q, idx, args, out_dir, dsh_home, bin_dirs, extras, lock, preds_path):
    src = args.dataset / q['video_path']
    workspace = out_dir / 'work' / f'q{idx:04d}'
    trace = out_dir / 'traces' / f'q{idx:04d}'
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    trace.mkdir(parents=True, exist_ok=True)
    video = workspace / src.name
    try:
        os.link(src, video)
    except OSError:
        shutil.copy2(src, video)
    prompt = build_prompt(q, src.name, extras)
    (trace / 'prompt.txt').write_text(prompt)
    cmd = ['npx', '-y', DSH_PACKAGE, '--profile', 'headless', '--patch', str(AGENT_DIR / 'dsh_noweb.yml')]
    if args.route == 'kaggle':
        cmd += ['--patch', str(AGENT_DIR / 'kaggle.patch.yml')]
    cmd.append(prompt)
    full = sandbox_cmd(cmd, workspace, args, dsh_home)
    env = agent_env(args, dsh_home, bin_dirs)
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
    if (workspace / 'vt_out').is_dir():
        shutil.copytree(workspace / 'vt_out', trace / 'vt_out', dirs_exist_ok=True)
    matches = ANSWER_LINE.findall(stdout)
    pred = matches[-1].strip() if matches else (stdout.strip() or None)
    rec = dict(index=idx, video_path=q['video_path'], source_task=q.get('source_task'), answer_type=q['answer_type'],
               question=q['question'], answer=q['answer'], prediction=pred, answer_line_found=bool(matches),
               correct=None if error else score(q, pred), raw_response=stdout.strip(), error=error,
               timed_out=timed_out, wall_seconds=round(time.monotonic() - started, 1), trace=str(trace),
               agent=DSH_PACKAGE, route=args.route, model=os.environ.get('VR_LLM_MODEL', 'deepseek-flash'),
               vtools=args.vtools)
    if 'rubric_criteria' in q:
        rec['rubric_criteria'] = q['rubric_criteria']
    with lock:
        with open(preds_path, 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    shutil.rmtree(workspace, ignore_errors=True)
    return rec


def copy_session(dsh_home, workspace, trace):
    """Decompress the agent's full session log (every reasoning block and tool call) next to the trace."""
    for z in sorted(session_dir(dsh_home, workspace).glob('*/*.zst*')):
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
    p.add_argument('--no-whisper', action='store_true', help='omit the speech-toolbox environment line')
    p.add_argument('--route', choices=['deepseek', 'kaggle'], default='deepseek')
    p.add_argument('--runs', type=Path, default=DEFAULT_RUNS)
    args = p.parse_args()
    args.dataset = args.dataset.resolve()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.name):
        sys.exit('--name must be a safe folder name')
    key = 'MODEL_PROXY_API_KEY' if args.route == 'kaggle' else 'DEEPSEEK_API_KEY'
    if not os.environ.get(key):
        sys.exit(f'Export {key} first (e.g. source ~/.secrets/deepseek.env)')
    for tool in ('bwrap', 'npx', 'ffmpeg'):
        if not shutil.which(tool):
            sys.exit(f'{tool} not found on PATH (see harness/README.md)')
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
                done.add(r['index'])
    todo = [i for i in picked if i not in done]
    dsh_home = Path(os.environ.get('VT_DSH_HOME', HOME / '.dsh_home'))
    bin_dirs = []
    agent_py = Path(os.environ.get('VT_AGENT_PYTHON', HERE / 'agent-env' / 'bin' / 'python'))
    if agent_py.exists():                         # the agent's own python3 (numpy, OpenCV, Pillow, faster-whisper)
        shim = HERE / '.agent_bin'                # outside the run folders, which the sandbox hides
        shim.mkdir(exist_ok=True)
        for n in ('python3', 'python'):
            link = shim / n
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(agent_py)
        bin_dirs.append(shim)
    else:
        print(f'warning: no agent python at {agent_py}; agents get the system python3', file=sys.stderr)
    extras = [] if args.no_whisper else [(AGENT_DIR / 'prompt_environment.txt').read_text().strip()]
    if args.vtools:
        bin_dirs.insert(0, HERE / 'bin')
        extras.append((HERE / 'prompt_vtools.txt').read_text().strip())
        long = [i for i in todo if float(subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0',
             str(args.dataset / questions[i - 1]['video_path'])], capture_output=True, text=True).stdout.strip() or 0) > 600]
        for n, i in enumerate(sorted({questions[i - 1]['video_path']: i for i in long}.values()), 1):
            v = args.dataset / questions[i - 1]['video_path']
            print(f'[index {n}/{len(long)}] building transcript/scene index for {v.name}', flush=True)
            subprocess.run([str(HERE / 'bin' / 'vt'), 'index', 'build', str(v)], stdout=subprocess.DEVNULL)
    # Warm-up: the first dsh call installs the package and its headless profile; doing it once here avoids several
    # workers racing to install into the same DSH_HOME, and checks the configuration before any paid call.
    warm = ['npx', '-y', DSH_PACKAGE, '--profile', 'headless', '--patch', str(AGENT_DIR / 'dsh_noweb.yml')]
    if args.route == 'kaggle':
        warm += ['--patch', str(AGENT_DIR / 'kaggle.patch.yml')]
    chk = subprocess.run(warm + ['--dump-config'], env=agent_env(args, dsh_home, bin_dirs), capture_output=True,
                         text=True, timeout=900)
    if chk.returncode:
        sys.exit('dsh preflight failed:\n' + (chk.stderr or chk.stdout)[-1500:])
    if '"search": false' not in chk.stdout and 'search: false' not in chk.stdout:
        sys.exit('dsh preflight: web search is not disabled (dsh_noweb.yml not applied); refusing to run')
    json.dump(dict(dataset=str(args.dataset), picked=picked, vtools=args.vtools, route=args.route,
                   model=os.environ.get('VR_LLM_MODEL', 'deepseek-flash'), agent=DSH_PACKAGE, timeout=args.timeout,
                   whisper=not args.no_whisper), open(out_dir / 'run.json', 'w'), indent=1)
    print(f'{args.name}: {len(todo)} to run ({len(done & set(picked))} already done), {args.workers} at a time; '
          f'vtools={args.vtools}', flush=True)
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, questions[i - 1], i, args, out_dir, dsh_home, bin_dirs, extras, lock,
                            preds_path): i for i in todo}
        for f in as_completed(futs):
            i = futs[f]
            try:
                r = f.result()
                mark = {True: 'RIGHT', False: 'wrong', None: '(open)' if not r['error'] else 'ERROR'}[r['correct']]
                print(f"[q{i}] {mark} {r['wall_seconds']}s: {str(r['prediction'])[:120]!r}"
                      + (f" (gold {str(r['answer'])[:80]!r})" if r['answer_type'] != 'open' else '')
                      + (f" ERROR {r['error'][:200]}" if r['error'] else ''), flush=True)
            except Exception as e:
                print(f'[q{i}] RUNNER ERROR {type(e).__name__}: {e}', flush=True)
    rows = {}
    for line in preds_path.read_text().splitlines():
        r = json.loads(line)
        if r['index'] in picked:
            rows[r['index']] = r                 # latest attempt per question
    closed = [r for r in rows.values() if r['correct'] is not None]
    print(f'{args.name}: {sum(r["correct"] for r in closed)}/{len(closed)} closed-form correct; '
          f'{sum(1 for r in rows.values() if r["error"])} errors; '
          f'{sum(1 for r in rows.values() if r["answer_type"] == "open" and not r["error"])} open answers to judge; '
          f'predictions: {preds_path}')


if __name__ == '__main__':
    main()
