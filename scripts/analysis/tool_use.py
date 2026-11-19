#!/usr/bin/env python3
"""Table 4 and Sec. 5.4: accuracy on questions where the Perception-as-Text agent ran at least one vt command versus
questions where it ran none (all eight models, all four sets, paired with the baseline as in Table 1), and per model
and set how often agents call vt and how often they write their own vision code.

A question counts as "used vt" when the agent ran at least one shell command invoking vt (any subcommand, help
included). Baselines are exactly those of Table 1.

Correction (2026-11-19): the submitted paper's Table 4 (1,267 / 2,285 questions; 48.6 -> 53.8 and 65.6 -> 65.7;
191 fixed / 125 broken, 188 / 187) paired Gemini 4 Hydrogen's Video-Index questions with an earlier baseline run
(vi144_native_hydrogen_bare, Gemini CLI 0.57, 51/144) instead of Table 1's (vi144_native_hydrogen_bare064, 68/144).
With Table 1's baselines: used vt 50.2 -> 53.9 (180 fixed / 133 broken), no vt 65.5 -> 65.7 (190 / 185).

Significance: exact McNemar on the discordant pairs (descriptive: pairs share questions across models), and a
question-clustered sign-flip test (each question's paired differences, summed over models, flipped together); the gap
between the two groups' gains gets a question-cluster bootstrap CI. The split is observational (agents choose).

Own OpenCV code (Sec. 5.4's "write their own OpenCV code on 96-98% of questions"): share of questions, over all four
sets, where the agent ran at least one shell command using OpenCV (cv2).
   python3 scripts/analysis/tool_use.py
"""
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, NAME, mcnemar, rows, run_path, score, vi_correct, vi_pair, vstat_pair  # noqa: E402

VT = re.compile(r'(?:^|[\s;&|("\x27])vt\s+([a-z][a-z_-]*)')
OWN = re.compile(r'python3?\s+-c|python3?\s+<<|\.py\b|cv2|ffmpeg|ffprobe|import numpy|PIL')


def shell_commands(qdir):
    """Shell commands the agent ran: Gemini CLI and Codex stream JSON (stdout.jsonl), dsh session.jsonl."""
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


def trace_dirs(m, run):
    """Trace folders for a Perception-as-Text run. DeepSeek's YouTube MCQ questions were run in two parts (86 + 50
    questions, same harness version) and merged; their sessions live in those parts."""
    if m == 'deepseek' and run == 'vstat_yt100_vtools_v05_01':
        return [run_path('vstat_yt86_vtools_v05_01') + '/traces', run_path('vstat50_vtools_v05_01') + '/traces']
    return [run_path(run) + '/traces']


def exact(rs):
    return {i: v[1] for i, v in score.numeric_scores(rs).items()}


acc = {'vt': [0] * 5, 'no': [0] * 5}
rate = defaultdict(lambda: [0, 0])     # (model, set): questions, used vt
own = defaultdict(lambda: [0, 0])      # model: questions, any OpenCV command
clusters = {True: defaultdict(int), False: defaultdict(int)}   # group -> (set, question) -> summed paired difference
cl_n = {True: defaultdict(int), False: defaultdict(int)}
for m in MODELS:
    sets = [('Video-Index', vi_pair(m)[0], *vi_correct(m))]
    for s, lab in [('ytnum100', 'YT numeric'), ('yt100', 'YT MC'), ('selfrec100', 'Self-rec.')]:
        o, b = vstat_pair(m, s)
        ro, rb = rows(o), rows(b)
        if s == 'ytnum100':
            co, cb = exact(ro), exact(rb)
        else:
            co, cb = {i: bool(x.get('correct')) for i, x in ro.items()}, {i: bool(x.get('correct')) for i, x in rb.items()}
            if s == 'selfrec100':   # numeric self-recorded questions: exact match, as in the YouTube numeric column
                co.update(exact(ro)); cb.update(exact(rb))
        sets.append((lab, o, co, cb))
    for lab, run, co, cb in sets:
        dirs = trace_dirs(m, run)
        for i in co:
            q = next((f'{d}/q{i:04d}' for d in dirs if os.path.isdir(f'{d}/q{i:04d}')), None)
            cmds = shell_commands(q) if q else []
            u = uses_vt(cmds)
            r = rate[(m, lab)]; r[0] += 1; r[1] += u
            own[m][0] += 1; own[m][1] += any('cv2' in c for c in cmds)
            clusters[u][(lab, i)] += int(co[i]) - int(cb[i]); cl_n[u][(lab, i)] += 1
            a = acc['vt' if u else 'no']
            a[0] += 1; a[1] += co[i]; a[2] += cb[i]; a[3] += co[i] and not cb[i]; a[4] += cb[i] and not co[i]

import numpy as np  # noqa: E402
rng = np.random.default_rng(20261119)
print('=== Table 4 (all eight models x four sets; baselines as in Table 1) ===')
for k, lab in [('vt', 'Used vt'), ('no', 'No vt')]:
    n, o, b, w, l_ = acc[k]
    x = np.array(list(clusters[k == 'vt'].values()), float); K = 200000
    p_cl = np.mean(np.abs((rng.choice([-1, 1], (K, len(x))) * x).sum(1)) >= abs(x.sum()) - 1e-9)
    print(f'{lab:8s} questions {n}  base {100 * b / n:.1f}  ours {100 * o / n:.1f}  ({100 * (o - b) / n:+.1f})  fixed {w}  broken {l_}'
          f'  McNemar p={mcnemar(w, l_):.4f}  question-clustered sign-flip p={p_cl:.4f} ({len(x)} questions)')
keys = sorted(set(clusters[True]) | set(clusters[False]))
A = np.array([[clusters[True].get(q, 0), cl_n[True].get(q, 0), clusters[False].get(q, 0), cl_n[False].get(q, 0)] for q in keys], float)
gap = lambda B: B[:, 0].sum() / B[:, 1].sum() - B[:, 2].sum() / B[:, 3].sum()  # noqa: E731
bs = [gap(A[rng.integers(0, len(A), len(A))]) for _ in range(20000)]
lo, hi = np.percentile(bs, [2.5, 97.5])
print(f'gain difference, used vt minus no vt: {100 * gap(A):+.1f} pts, question-cluster bootstrap 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]')
print('\n=== % of questions where the agent ran at least one vt command ===')
print(f'{"Model":26s} {"Video-Index":>11s} {"YT numeric":>11s} {"YT MC":>7s} {"Self-rec.":>10s}')
for m in MODELS:
    print(f'{NAME[m]:26s} ' + ' '.join(f'{100 * rate[(m, s)][1] / rate[(m, s)][0]:{w}.0f}'
                                       for s, w in [('Video-Index', 11), ('YT numeric', 11), ('YT MC', 7), ('Self-rec.', 10)]))
print('\n% of questions with at least one OpenCV (cv2) command, all four sets:',
      ', '.join(f'{NAME[m]} {100 * own[m][1] / own[m][0]:.0f}' for m in MODELS))
