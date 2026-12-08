#!/usr/bin/env python3
"""vt-eval: one command for every evaluation and ablation in the paper.

  ./vt-eval list                                        models, arms and sets
  ./vt-eval config                                      what config.yaml sets (key values are never shown)
  ./vt-eval run --model deepseek --arm text --set video-index
  ./vt-eval run --model argon --arm overlay --set vstat-numeric --dry-run     print the command, do not run
  ./vt-eval score <run name>                            accuracy (VSTAT: exact match and MRA)
  ./vt-eval download [tables]                           datasets and model weights (tables: only what reproduce needs)
  ./vt-eval reproduce                                   every table and test from the released runs

`run` builds the exact command the reported runs used (harness/run_eval.py for DeepSeek in dsh, harness/native.py
for Gemini CLI and Codex) and runs it; arguments after `--` are passed through (e.g. `-- --index 3 --index 7`).
Runs go to <paths.runs>/<name>/ and resume when restarted with the same name.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import config  # noqa: E402

# name: (runner, agent CLI, model id as the CLI names it, extra flags, extra environment, paper name). The three models
# the paper reports. Other models (Gemini 3.8 / 3.6 Flash, Hydrogen, Carbon, Terra) were run only with DeepSeek's
# plans before 2026-12-05 and are not reported; native.py --deepseek-plans reproduces those superseded runs.
MODELS = {
    'deepseek':   ('dsh', None, 'deepseek-flash', [], {}, 'DeepSeek-V4.1-Flash-1017'),
    'sol':        ('native', 'codex', 'gpt-6.1-sol', [], {}, 'GPT-6.1 Sol'),
    'argon':      ('native', 'gemini', 'gemini-4-argon', [], {}, 'Gemini 4 Argon'),
}
# Each model's own question plans (text-only, same prompt as DeepSeek's; harness/make_plans.py made them).
PLAN_FILES = {'sol': 'plans/sol.json', 'argon': 'plans/argon.json'}
# Perception-as-Text in run_eval.py. No check turn: the method's answer is the one before it (DeepSeek's Text,
# Overlay and Flat runs had one and are scored on the answer before it); add `-- --reconcile` to get it back.
V5 = ['--vtools', '--overview', '--origins', '--speech-overview']
# arm: (run_eval.py flags, native.py flags, description). Native arms other than base also get the model's plan file
# (--plan-file) unless they make their plan with --plan-agent.
ARMS = {
    'base':    ([], [], 'baseline: the agent CLI and its own shell only'),
    'text':    (V5, ['--v5', '--no-check'], 'Perception-as-Text: vt and the overview prepared from a text-only plan'),
    'overlay': (V5 + ['--observation', 'overlay'], ['--v5', '--no-check', '--observation', 'overlay'],
                'ablation: the same measurements drawn on frames instead of returned as text'),
    'flat':    (V5 + ['--tools', 'models'], ['--v5', '--no-check', '--tools', 'models'],
                'ablation: the same models as flat model-level commands (in each model\'s ablation mode)'),
    'videoplan': (V5 + ['--plan', 'agent'], ['--v5', '--no-check', '--plan-agent'],
                  'planning ablation: the plan is written by an agent of the same model that may watch the video'),
}
# Each model's ablation mode, as run: Argon's flat-tools and video-plan arms used overlays (its overlay arm led its text
# arm), DeepSeek's and Sol's used text.
ARM_EXTRA = {('argon', 'flat'): ['--observation', 'overlay'], ('argon', 'videoplan'): ['--observation', 'overlay']}
# Per-question time limit (seconds; 0 = none) where the reported runs differ from config.yaml's run: settings:
# DeepSeek's video-plan runs had none (DeepSeek's other arms: 3600 s, the default).
TIMEOUT = {('deepseek', 'videoplan'): 0}
# set: (dataset folder, frozen sample or None for all questions, native --bench, description)
SETS = {
    'video-index':   ('video_index_v1_1', None, 'videoindex', 'Video-Index 1.1, 144 questions'),
    'vstat-numeric': ('vstat', 'vstat_youtube_numeric100', 'vstat', 'VSTAT YouTube numeric, 100'),
    'vstat-mc':      ('vstat', 'vstat_youtube100', 'vstat', 'VSTAT YouTube multiple choice, 100'),
    'vstat-selfrec': ('vstat', 'vstat_selfrecorded100', 'vstat', 'VSTAT self-recorded, 100'),
    'hss':           ('hss', 'hss_video44', 'hss', 'HSS video subset, 44 (development set)'),
}
SAMPLES = REPO / 'scripts' / 'evaluation' / 'frozen_samples'


def python():
    """The harness environment's Python, which the runners and score.py need (Pillow, NumPy). Not the system Python:
    without the environment a run would fail partway, e.g. a Gemini run at its first overview."""
    return str(HERE / '.venv' / 'bin' / 'python')


def need_install():
    if not Path(python()).exists():
        sys.exit(f'{python()} not found: run ./install.sh first (it builds the harness environment)')


def build(args, cfg):
    runner, agent, model_id, mflags, menv, _ = MODELS[args.model]
    dflags, nflags, _ = ARMS[args.arm]
    folder, sample, bench, _ = SETS[args.set]
    run = cfg.get('run') or {}
    workers = str(args.workers or run.get('workers', 8))
    name = args.name or f'{args.set}_{args.model}_{args.arm}'
    runs = Path(os.environ.get('VT_RUNS', REPO / 'runs'))
    datasets = Path(os.environ.get('VT_DATASETS', REPO / 'datasets'))
    env = dict(menv)
    extra, only = [], []                   # `-- --index N`: run only those questions of the set
    it = iter(args.extra)
    for a in it:
        if a == '--index':
            only.append(int(next(it)))
        elif a.startswith('--index='):
            only.append(int(a.split('=', 1)[1]))
        else:
            extra.append(a)
    if runner == 'dsh':
        timeout = TIMEOUT.get((args.model, args.arm), run.get('timeout_s', 3600))
        cmd = [python(), 'run_eval.py', '--dataset', str(datasets / folder), '--name', name, '--runs', str(runs),
               '--workers', workers, '--timeout', str(timeout or 999999)] + dflags   # run_eval: 999999 = no limit
        picked = sorted(json.load(open(SAMPLES / f'{sample}.json'))['indices']) if sample else None
        if only:
            picked = [i for i in only if picked is None or i in set(picked)]
            if not picked:
                sys.exit(f'none of --index {only} is in the {args.set} set')
        cmd += [a for i in picked for a in ('--index', str(i))] if picked is not None else ['--all']
    else:
        nflags = nflags + ARM_EXTRA.get((args.model, args.arm), [])
        if args.arm not in ('base', 'videoplan'):
            nflags = nflags + ['--plan-file', str(HERE / PLAN_FILES[args.model])]
        if agent == 'codex' and os.environ.get('VT_OPENAI_DIRECT') == '1':
            nflags = nflags + ['--openai-direct']          # config.yaml routes.gpt: openai
        timeout = TIMEOUT.get((args.model, args.arm), run.get('native_timeout_s', 0))
        cmd = [python(), 'native.py', '--agent', agent, '--model', model_id, '--name', name, '--runs', str(runs),
               '--workers', workers, '--timeout', str(timeout)] + mflags + nflags
        cmd += ['--bench', bench] + (['--sample', sample] if sample else [] if only else ['--all'])
        cmd += [a for i in only for a in ('--index', str(i))]   # native.py: --sample with --index = their overlap
    if args.arm != 'base' and (args.slurm or os.environ.get('VT_SLURM') == '1'):
        cmd.append('--slurm')                # vt servers as a SLURM GPU job (config.yaml slurm:)
    return cmd + extra, env, runs, name


def seed_plans(runs):
    """The question plans the reported runs used, so the prepared overviews are the same (merged, never replaced)."""
    cache = runs / '_cache' / 'question_plan.json'
    plans = json.load(open(HERE / 'question_plans.json'))
    have = json.load(open(cache)) if cache.exists() else {}
    if set(plans) - set(have):
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({**plans, **have}, indent=1, ensure_ascii=False))


def cmd_list(_):
    print('Models (--model):')
    for k, (runner, agent, mid, flags, env, label) in MODELS.items():
        extra = ' '.join(flags + [f'{a}={b}' for a, b in env.items()])
        print(f'  {k:11s} {label:26s} {"dsh" if runner == "dsh" else agent + " CLI":11s} {extra}')
    print('Arms (--arm):')
    for k, (_, _, desc) in ARMS.items():
        print(f'  {k:11s} {desc}')
    print('Sets (--set):')
    for k, (_, _, _, desc) in SETS.items():
        print(f'  {k:14s} {desc}')


def cmd_run(args):
    config.apply()
    cfg = config.load()
    cmd, env, runs, name = build(args, cfg)
    shown = ' '.join(f'{k}={v}' for k, v in env.items())
    print(f'cd harness && {shown + " " if shown else ""}{shlex.join(cmd)}')
    if args.dry_run:
        return
    need_install()
    runs.mkdir(parents=True, exist_ok=True)
    seed_plans(runs)
    log = open(runs / f'{name}.log', 'a')
    p = subprocess.Popen(cmd, cwd=HERE, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        sys.stdout.write(line)
        log.write(line)
    sys.exit(p.wait())


def cmd_serve(args):
    config.apply()
    sys.path.insert(0, str(HERE))
    import vt_slurm
    runs = Path(os.environ.get('VT_RUNS', REPO / 'runs'))
    if args.action in ('start', 'add'):
        cands = (config.load().get('slurm') or {}).get('candidates') or []
        if not cands:
            sys.exit('no slurm.candidates in config.yaml (see config.example.yaml)')
        (vt_slurm.hold if args.action == 'start' else vt_slurm.add)(runs, cands)
    else:
        getattr(vt_slurm, args.action)(runs)


def cmd_score(args):
    config.apply()
    runs = Path(os.environ.get('VT_RUNS', REPO / 'runs'))
    target = args.run if os.path.isdir(args.run) else str(runs / args.run)
    need_install()
    sys.exit(subprocess.call([python(), str(HERE / 'score.py'), target]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='models, arms and sets').set_defaults(func=cmd_list)
    v = sub.add_parser('serve', help='one shared SLURM job holding the vt servers for every --slurm run: start submits '
                                     'the candidates in config.yaml slurm.candidates, the first to start serves')
    v.add_argument('action', choices=['start', 'add', 'status', 'stop'],
                   help='add: queue the config\'s candidates not queued yet, keeping the queued ones\' place')
    v.set_defaults(func=cmd_serve)
    sub.add_parser('config', help='what config.yaml sets').set_defaults(func=lambda a: print(config.summary()))
    r = sub.add_parser('run', help='run one model on one set in one arm')
    r.add_argument('--model', choices=MODELS, required=True)
    r.add_argument('--arm', choices=ARMS, required=True)
    r.add_argument('--set', choices=SETS, required=True)
    r.add_argument('--name', help='run folder name (default: <set>_<model>_<arm>); the same name resumes a run')
    r.add_argument('--workers', type=int, help='questions in parallel (default: run.workers in config.yaml)')
    r.add_argument('--dry-run', action='store_true', help='print the command only')
    r.add_argument('--slurm', action='store_true', help='run the vt GPU servers as a SLURM job (config.yaml slurm:)')
    r.add_argument('extra', nargs=argparse.REMAINDER, help='after --: passed to the runner (e.g. -- --index 3)')
    r.set_defaults(func=cmd_run)
    s = sub.add_parser('score', help='score a run')
    s.add_argument('run', help='run name (under paths.runs) or folder')
    s.set_defaults(func=cmd_score)
    d = sub.add_parser('download', help='datasets and model weights (harness/download.sh), into paths.datasets')
    d.add_argument('mode', nargs='?', choices=['tables'], help='tables: only what `reproduce` needs (no videos, no GPU)')
    d.set_defaults(func=lambda a: (config.apply(), sys.exit(subprocess.call(
        ['bash', str(HERE / 'download.sh')] + ([a.mode] if a.mode else []))))[1])
    sub.add_parser('reproduce', help='every table and test from the released runs').set_defaults(
        func=lambda a: sys.exit(subprocess.call(['bash', str(REPO / 'scripts' / 'reproduce_tables.sh')])))
    args = p.parse_args()
    if getattr(args, 'extra', None) and args.extra[0] == '--':
        args.extra = args.extra[1:]
    args.func(args)


if __name__ == '__main__':
    main()
