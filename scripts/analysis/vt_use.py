"""Accuracy of the final runs' sessions that used vt vs those that did not (descriptive, observational).

A session "used vt" if the agent ran at least one `vt <command>` in its shell. The definition (shell_commands, uses_vt)
is the one of tool_use.py and check_and_split.py (branch `clean`, fixed 2026-11-21). The runner's own overview passes
do not count. Main runs: each model's Text arm, plus Argon's Overlay arm (its main arm). Scores are the same as
final_tables.py: per question, MCQ exact / numeric MRA ("score") and exact correctness ("exact"). For each group, the
same questions' Bare score is shown, because the agent chooses when to call vt (harder questions may draw more calls),
so used-vs-not accuracy alone is not a causal effect of vt.

Needs the session logs of those runs (not part of `download.sh tables`):
  dsh: traces/qNNNN/session.jsonl; Gemini CLI and Codex: traces/qNNNN/stdout.jsonl
  VT_TRACES=<folder with the run folders> python3 scripts/analysis/vt_use.py      (default: VT_RUNS / runs/)
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS, SETS, SHORT, Model, mcnemar, run_names, valid  # noqa: E402

TRACES = os.environ.get('VT_TRACES', RUNS)
VT = re.compile(r'(?:^|[\s;&|("\x27])vt\s+([a-z][a-z_-]*)')          # as tool_use.py


def shell_commands(qdir):
    """Shell commands the agent ran: Gemini CLI and Codex stream JSON (stdout.jsonl), dsh session.jsonl. As tool_use.py."""
    out = []
    so, se = f'{qdir}/stdout.jsonl', f'{qdir}/session.jsonl'
    if os.path.exists(so):
        for line in open(so, errors='ignore'):
            try:
                x = json.loads(line)
            except ValueError:
                continue
            if x.get('type') == 'tool_use' and x.get('tool_name') == 'run_shell_command':
                out.append((x.get('parameters') or {}).get('command', ''))
            elif x.get('type') == 'item.started' and (x.get('item') or {}).get('type') == 'command_execution':
                out.append(x['item'].get('command', ''))
    if not out and os.path.exists(se):
        for line in open(se, errors='ignore'):
            if '"tool/call"' not in line:
                continue
            a = json.loads(line)['data'].get('arguments') or ''
            try:
                out.append(json.loads(a).get('command', ''))
            except (ValueError, AttributeError):
                out.append(a)
    return out


def uses_vt(cmds):
    return any(VT.search(c) for c in cmds)


def source_run(names, k):
    """The run folder whose row common.load scores for question k (first valid row, in the order of names)."""
    first = None
    for n in names:
        p = f'{RUNS}/{n}/predictions.jsonl'
        for line in open(p):
            r = json.loads(line)
            if int(r['index']) != k:
                continue
            first = first or n
            if valid(r) or 'input token count exceeds' in str(r.get('error')):
                return n
    return first


def trace_dir(run, k):
    """DeepSeek's YT MCQ Text run merges two parts (86 + 14 questions); its sessions live there."""
    runs = ['vstat_yt86_vtools_v05_01', 'vstat50_vtools_v05_01'] if run == 'vstat_yt100_vtools_v05_01' else [run]
    for r in runs:
        for grp in ('video_index', 'video_index_native', 'vstat'):
            d = f'{TRACES}/{grp}/{r}/traces/q{k:04d}'
            if os.path.isdir(d):
                return d
            d = f'{TRACES}/{r}/traces/q{k:04d}'
            if os.path.isdir(d):
                return d
    return None


def report(m, arm, sets=None, label=''):
    D = Model(m, with_ref=False)
    used, sc, ex, bsc, bex, missing = [], [], [], [], [], 0
    for s, k in D.items:
        if sets is not None and s not in sets:
            continue
        d = trace_dir(source_run(run_names(m, s, arm), k), k)
        if d is None:
            missing += 1
            continue
        used.append(uses_vt(shell_commands(d)))
        sc.append(D.value(s, arm, k, 1)); ex.append(D.value(s, arm, k, 0))
        bsc.append(D.value(s, 'Bare', k, 1)); bex.append(D.value(s, 'Bare', k, 0))
    used, sc, ex, bsc, bex = map(np.array, (used, sc, ex, bsc, bex))
    print(f'{SHORT[m]} {arm}{label}: {len(used)} sessions, used vt in {used.sum()} ({100 * used.mean():.1f}%)'
          + (f'; {missing} without a trace' if missing else ''))
    for lab, g in (('used vt', used), ('no vt', ~used)):
        n = int(g.sum())
        if not n:
            print(f'  {lab:8s} n=  0'); continue
        fixed = int(((ex == 1) & (bex == 0) & g).sum()); broken = int(((ex == 0) & (bex == 1) & g).sum())
        print(f'  {lab:8s} n={n:3d}  score {100 * sc[g].mean():5.1f}  exact {100 * ex[g].mean():5.1f}   '
              f'Bare on the same questions: score {100 * bsc[g].mean():5.1f}  exact {100 * bex[g].mean():5.1f}   '
              f'{arm} - Bare {100 * (sc[g] - bsc[g]).mean():+5.1f} (exact: fixed {fixed}, broken {broken}, '
              f'McNemar p={mcnemar(fixed, broken):.3f})')


if __name__ == '__main__':
    for m, arm in (('deepseek', 'Text'), ('gpt61sol', 'Text'), ('argon', 'Text'), ('argon', 'Overlay')):
        report(m, arm)
        for s, lab in SETS:
            report(m, arm, {s}, f' [{lab}]')
        print()
