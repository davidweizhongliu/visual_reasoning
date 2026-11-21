#!/usr/bin/env python3
"""Two post-hoc analyses of existing runs (definitions fixed 2026-11-21, before looking at any result):

1. Without the consistency check: every Perception-as-Text session records the answer it gave before the check turn
   (first_answer). Scored with the paper's rules (no time limit; a missing first answer counts as wrong; the two leaked
   answers stay wrong), per set and averaged over the eight models, next to the baseline and the final answers.
   Question-clustered sign-flip tests and bootstrap CIs, as in Table 6. Plus: how often the check changed an answer,
   in which direction, split by whether the session used vt.
2. Question-level tool-use split: a question is "high-use" if at least 4 of the 8 models called vt on it with
   Perception-as-Text (per set). Table 4 recomputed on that split, with the same question-clustered tests. Plus the
   session-level split for DeepSeek-V4.1-Flash-1017 alone (exact McNemar).
   python3 scripts/analysis/check_and_split.py
"""
import contextlib
import io
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LEAKED, MODELS, mcnemar, rows, score, vi_correct, vi_pair, vstat_pair  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    import tool_use as tu  # noqa: E402  (shell_commands, uses_vt, trace_dirs; its own report is suppressed)

rng = np.random.default_rng(20261121)
LETTER = re.compile(r'^\W*([A-Z])\b')


def first_rows(run):
    """The run's rows with the final answer replaced by the answer given before the check turn."""
    out = {}
    for i, x in rows(run).items():
        y = dict(x, prediction=x.get('first_answer'))
        if i in LEAKED.get(run, ()):
            y['leaked'] = True
        out[i] = y
    return out


def mcq_ok(x):
    if x.get('leaked'):
        return False
    a, g = LETTER.match(str(x.get('prediction') or '')), LETTER.match(str(x.get('answer') or ''))
    return bool(a and g and a.group(1) == g.group(1))


# ---- collect per (set, model, question): base, final, first, used vt ----
SETS = [('VI', None), ('YT num.', 'ytnum100'), ('YT MC', 'yt100'), ('Self-rec.', 'selfrec100')]
D = defaultdict(dict)          # set -> (model, question) -> dict
for m in MODELS:
    for lab, s in SETS:
        if s is None:
            run = vi_pair(m)[0]
            ours_c, base_c = vi_correct(m)
            fr = first_rows(run)
            final = {i: (bool(ours_c[i]),) * 2 for i in ours_c}
            base = {i: (bool(base_c[i]),) * 2 for i in base_c}
            first = {i: (mcq_ok(fr[i]),) * 2 for i in fr}
        else:
            run, brun = vstat_pair(m, s)
            ro, rb, fr = rows(run), rows(brun), first_rows(run)
            no, nb, nf = score.numeric_scores(ro), score.numeric_scores(rb), score.numeric_scores(fr)
            final, base, first = {}, {}, {}
            for i in ro:
                if i in no:
                    final[i] = (bool(no[i][1]), no[i][0]); base[i] = (bool(nb[i][1]), nb[i][0])
                    lk = fr[i].get('leaked')
                    first[i] = (bool(nf[i][1]) and not lk, 0.0 if lk else nf[i][0])
                else:
                    c = bool(ro[i].get('correct')); final[i] = (c, float(c))
                    c = bool(rb[i].get('correct')); base[i] = (c, float(c))
                    c = mcq_ok(fr[i]); first[i] = (c, float(c))
        dirs = tu.trace_dirs(m, run)
        for i in final:
            q = next((f'{d}/q{i:04d}' for d in dirs if os.path.isdir(f'{d}/q{i:04d}')), None)
            used = tu.uses_vt(tu.shell_commands(q)) if q else False
            fa = rows(run)[i]
            D[lab][(m, i)] = dict(base=base[i], final=final[i], first=first[i], used=used,
                                  changed=str(fa.get('first_answer')) != str(fa.get('prediction')),
                                  missing_first=fa.get('first_answer') in (None, ''))

# sanity check: where the check did not change the answer, the first answer must score exactly like the final one
bad = [(lab, k) for lab in D for k, r in D[lab].items() if not r['changed'] and r['first'][0] != r['final'][0]]
print(f'sanity: unchanged answers scored differently: {len(bad)} {bad[:5]}')


def signflip_ci(diff_by_q, k=100000, kb=20000):
    x = np.array(list(diff_by_q.values()), float)
    p = np.mean(np.abs((rng.choice([-1, 1], (k, len(x))) * x).sum(1)) >= abs(x.sum()) - 1e-9)
    bs = [x[rng.integers(0, len(x), len(x))].sum() for _ in range(kb)]
    return p, np.percentile(bs, [2.5, 97.5])


print('\n=== 1. Without the consistency check (8-model averages; first = answer before the check turn) ===')
print(f'{"Set":10s} {"metric":6s} {"base":>6s} {"first":>6s} {"final":>6s}   first-base [95% CI] p        final-first [95% CI] p')
# per set: (metric name, element of the (correct, score) pair). Self-recorded official score = mean over questions of
# MCQ correctness and numeric MRA, i.e. the second element.
METRICS = {'VI': [('acc', 0)], 'YT num.': [('exact', 0), ('MRA', 1)], 'YT MC': [('acc', 0)], 'Self-rec.': [('offic', 1)]}
for lab, s in SETS:
    for met, j in METRICS[lab]:
        get = lambda v, j=j: float(v[j])  # noqa: E731
        R = D[lab]; n = len(R)
        avg = {a: 100 * sum(get(r[a]) for r in R.values()) / n for a in ('base', 'first', 'final')}
        q1, q2 = defaultdict(float), defaultdict(float)
        for (m, i), r in R.items():
            q1[i] += get(r['first']) - get(r['base']); q2[i] += get(r['final']) - get(r['first'])
        M = len(MODELS); nq = len(q1)
        p1, c1 = signflip_ci(q1); p2, c2 = signflip_ci(q2)
        f = lambda c: f'[{100 * c[0] / (M * nq):+.1f}, {100 * c[1] / (M * nq):+.1f}]'  # noqa: E731
        print(f'{lab:10s} {met:6s} {avg["base"]:6.1f} {avg["first"]:6.1f} {avg["final"]:6.1f}   '
              f'{avg["first"] - avg["base"]:+5.1f} {f(c1)} p={p1:.3f}   {avg["final"] - avg["first"]:+5.1f} {f(c2)} p={p2:.3f}')

print('\nHow the check changed answers (all eight models, four sets; correctness = exact for numeric):')
for grp, sel in [('all', lambda r: True), ('used vt', lambda r: r['used']), ('no vt', lambda r: not r['used'])]:
    R = [r for lab in D for r in D[lab].values() if sel(r)]
    ch = [r for r in R if r['changed']]
    w2r = sum(not r['first'][0] and r['final'][0] for r in ch); r2w = sum(r['first'][0] and not r['final'][0] for r in ch)
    print(f'  {grp:8s} sessions {len(R):5d}  answer changed {len(ch):4d} ({100 * len(ch) / len(R):.1f}%)  wrong->right {w2r:3d}  '
          f'right->wrong {r2w:3d}  wrong->wrong {len(ch) - w2r - r2w:3d}  McNemar p={mcnemar(w2r, r2w):.3f}'
          f'  (no first answer: {sum(r["missing_first"] for r in R)})')

print('\n=== 3. Question-level tool-use split: high-use = at least 4 of 8 models called vt on the question ===')
for name, sel in [('high-use', lambda k: k >= 4), ('low-use', lambda k: k < 4)]:
    n = b = o = w = l_ = 0; cl = defaultdict(int); nq = 0
    for lab in D:
        byq = defaultdict(list)
        for (m, i), r in D[lab].items():
            byq[i].append(r)
        for i, rs in byq.items():
            if not sel(sum(r['used'] for r in rs)):
                continue
            nq += 1
            for r in rs:
                fo, fb = r['final'][0], r['base'][0]
                n += 1; o += fo; b += fb; w += fo and not fb; l_ += fb and not fo; cl[(lab, i)] += int(fo) - int(fb)
    p, ci = signflip_ci(cl)
    print(f'  {name:9s} questions {nq:3d} (model-question pairs {n:4d})  base {100 * b / n:.1f}  ours {100 * o / n:.1f}  '
          f'({100 * (o - b) / n:+.1f}, 95% CI [{100 * ci[0] / n:+.1f}, {100 * ci[1] / n:+.1f}])  fixed {w} broken {l_}  '
          f'question-clustered p={p:.4f}')
print('\nDeepSeek-V4.1-Flash-1017 alone, session-level split (as Table 4):')
for name, sel in [('used vt', True), ('no vt', False)]:
    R = [r for lab in D for (m, i), r in D[lab].items() if m == 'deepseek' and r['used'] == sel]
    o = sum(r['final'][0] for r in R); b = sum(r['base'][0] for r in R)
    w = sum(r['final'][0] and not r['base'][0] for r in R); l_ = sum(r['base'][0] and not r['final'][0] for r in R)
    print(f'  {name:8s} sessions {len(R):3d}  base {100 * b / len(R):.1f}  ours {100 * o / len(R):.1f}  ({100 * (o - b) / len(R):+.1f})  '
          f'fixed {w} broken {l_}  McNemar p={mcnemar(w, l_):.3f}')
