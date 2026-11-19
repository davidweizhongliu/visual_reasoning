#!/usr/bin/env python3
"""Table 1 (per model, both arms, four sets), Table 3 (Video-Index by capability label) and their significance tests:
exact McNemar per model and pooled over models, a question-clustered bootstrap and sign-flip test, a label-permutation
test of perception versus the other labels, and leave-one-model-out contrasts.
   python3 scripts/analysis/main_results.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, NAME, correct, mcnemar, rows, score, selfrec_official, vi_capability, vi_correct, vstat_pair  # noqa: E402

rng = np.random.default_rng(0)
avg = lambda xs: sum(xs) / len(xs)  # noqa: E731
T1 = {m: {} for m in MODELS}
D = {c: {} for c in ['vi', 'vi_perc', 'exact', 'mra', 'mc', 'self']}   # column -> question -> sum over models of (ours - base)


def add(col, i, x):
    D[col][i] = D[col].get(i, 0.0) + float(x)

# ---------------- Video-Index 1.1 ----------------
cap = vi_capability()
VI = {m: vi_correct(m) for m in MODELS}
P = [i for i in range(1, 145) if cap[i] == 'perception']
print('=== Video-Index 1.1 (144 questions per model) ===')
for m in MODELS:
    a, b = VI[m]
    w = sum(a[i] and not b[i] for i in a); l_ = sum(b[i] and not a[i] for i in a)
    T1[m]['vi'] = (100 * sum(b.values()) / 144, 100 * sum(a.values()) / 144)
    T1[m]['vi_perc'] = (100 * sum(b[i] for i in P) / 33, 100 * sum(a[i] for i in P) / 33)
    for i in a:
        add('vi', i, int(a[i]) - int(b[i]))
        if i in P:
            add('vi_perc', i, int(a[i]) - int(b[i]))
    print(f'{NAME[m]:26s} base {sum(b.values()):3d} ours {sum(a.values()):3d}  discordant {w}/{l_}  McNemar p={mcnemar(w, l_):.3f}'
          f'   perception {sum(b[i] for i in P)}/33 -> {sum(a[i] for i in P)}/33')


def pooled(sel, label):
    A = sum(VI[m][0][i] for m in MODELS for i in sel); B = sum(VI[m][1][i] for m in MODELS for i in sel)
    w = sum(VI[m][0][i] and not VI[m][1][i] for m in MODELS for i in sel)
    l_ = sum(VI[m][1][i] and not VI[m][0][i] for m in MODELS for i in sel)
    N = len(sel) * len(MODELS); dp = (w - l_) / N; se = math.sqrt(w + l_ - (w - l_) ** 2 / N) / N
    print(f'  {label:24s} n={len(sel):3d}  base {100 * B / N:.1f}  ours {100 * A / N:.1f}  diff {100 * dp:+.1f} pts '
          f'[{100 * (dp - 1.96 * se):+.1f}, {100 * (dp + 1.96 * se):+.1f}]  discordant {w}/{l_}  McNemar p={mcnemar(w, l_):.3f}')


print('Table 3 (pooled over the eight models; McNemar pools model x question pairs, descriptive):')
allq = list(range(1, 145))
pooled(allq, 'all')
for c, lab in [('perception', 'Perception'), ('temporal', 'Temporal'), ('spatial_physical', 'Spatial and physical'),
               ('reasoning_knowledge', 'Reasoning and knowledge')]:
    pooled([i for i in allq if cap[i] == c], lab)
d = np.array([sum(int(VI[m][0][i]) - int(VI[m][1][i]) for m in MODELS) for i in allq], float); M = len(MODELS)
bs = [rng.choice(d, len(d)).mean() for _ in range(20000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
print(f'question-clustered bootstrap, all: {100 * d.mean() / M:+.2f} pts [{100 * lo / M:+.1f}, {100 * hi / M:+.1f}]')
isp = np.array([cap[i] == 'perception' for i in allq])


def signflip(x, n=100000):
    o = abs(x.sum())
    return np.mean([abs((rng.choice([-1, 1], len(x)) * x).sum()) >= o for _ in range(n)])


print(f'perception gain vs zero, question-level sign-flip p={signflip(d[isp]):.3f}')
obs = d[isp].mean() - d[~isp].mean()
cnt = np.mean([abs((lambda p: d[p].mean() - d[~p].mean())(rng.permutation(isp))) >= abs(obs) - 1e-12 for _ in range(100000)])
print(f'perception minus other labels: {100 * obs / M:+.1f} pts, label-permutation p={cnt:.3f}')
loo = []
for m in MODELS:
    dd = np.array([sum(int(VI[x][0][i]) - int(VI[x][1][i]) for x in MODELS if x != m) for i in allq], float)
    loo.append(f'{m} {100 * (dd[isp].mean() - dd[~isp].mean()) / (M - 1):+.1f}')
print('leave-one-model-out (perception minus others):', ', '.join(loo))
rest = [m for m in MODELS if m not in ('gpt61sol', 'deepseek')]
print(f'perception without Sol and DeepSeek: {100 * sum(VI[m][1][i] for m in rest for i in P) / (33 * len(rest)):.1f} -> '
      f'{100 * sum(VI[m][0][i] for m in rest for i in P) / (33 * len(rest)):.1f}')

# ---------------- VSTAT ----------------
print('\n=== VSTAT YouTube numeric (100 questions) ===')
TW = TL = 0
for m in MODELS:
    o, b = vstat_pair(m, 'ytnum100')
    na, nb = score.numeric_scores(rows(o)), score.numeric_scores(rows(b)); assert len(na) == len(nb) == 100, m
    ea = {i: v[1] for i, v in na.items()}; eb = {i: v[1] for i, v in nb.items()}
    w = sum(ea[i] and not eb[i] for i in ea); l_ = sum(eb[i] and not ea[i] for i in ea); TW += w; TL += l_
    ma = 100 * avg([v[0] for v in na.values()]); mb = 100 * avg([v[0] for v in nb.values()])
    T1[m]['exact'] = (sum(eb.values()), sum(ea.values())); T1[m]['mra'] = (mb, ma)
    for i in ea:
        add('exact', i, int(ea[i]) - int(eb[i])); add('mra', i, 100 * (na[i][0] - nb[i][0]))
    print(f'{NAME[m]:26s} exact {sum(eb.values())} -> {sum(ea.values())}  discordant {w}/{l_}  p={mcnemar(w, l_):.3f}   MRA {mb:.1f} -> {ma:.1f}')
print(f'pooled discordant {TW}/{TL}  McNemar p={mcnemar(TW, TL):.3f}')

print('\n=== VSTAT YouTube multiple choice (100 questions) ===')
for m in MODELS:
    o, b = vstat_pair(m, 'yt100')
    a, bb = correct(rows(o)), correct(rows(b)); assert len(a) == len(bb) == 100, m
    w = sum(a[i] and not bb[i] for i in a); l_ = sum(bb[i] and not a[i] for i in a)
    T1[m]['mc'] = (sum(bb.values()), sum(a.values()))
    for i in a:
        add('mc', i, int(a[i]) - int(bb[i]))
    print(f'{NAME[m]:26s} {sum(bb.values())} -> {sum(a.values())}  discordant {w}/{l_}  p={mcnemar(w, l_):.3f}')

print('\n=== VSTAT self-recorded (100 questions; official score = (MCQ correct + sum of numeric MRA) / 100) ===')
for m in MODELS:
    o, b = vstat_pair(m, 'selfrec100')
    ro, rb = rows(o), rows(b); assert len(ro) == len(rb) == 100, m
    T1[m]['self'] = (selfrec_official(rb), selfrec_official(ro))
    no, nb = score.numeric_scores(ro), score.numeric_scores(rb)
    val = lambda r, n, i: n[i][0] if i in n else float(bool(r[i].get('correct')))      # noqa: E731  official credit
    hit = lambda r, n, i: bool(n[i][1]) if i in n else bool(r[i].get('correct'))       # noqa: E731  exact / correct
    for i in ro:
        add('self', i, 100 * (val(ro, no, i) - val(rb, nb, i)))
    w = sum(hit(ro, no, i) and not hit(rb, nb, i) for i in ro); l_ = sum(hit(rb, nb, i) and not hit(ro, no, i) for i in ro)
    print(f'{NAME[m]:26s} {T1[m]["self"][0]:.1f} -> {T1[m]["self"][1]:.1f}   correct/exact discordant {w}/{l_}  McNemar p={mcnemar(w, l_):.3f}')

print('\n=== Table 1 (Base / Ours) ===')
cols = ['vi', 'vi_perc', 'exact', 'mra', 'mc', 'self']
print(f'{"Model":26s} ' + '  '.join(f'{c:>11s}' for c in cols))
for m in MODELS:
    print(f'{NAME[m]:26s} ' + '  '.join(f'{T1[m][c][0]:5.1f} {T1[m][c][1]:5.1f}' for c in cols))
print(f'{"Average":26s} ' + '  '.join(f'{avg([T1[m][c][0] for m in MODELS]):5.1f} {avg([T1[m][c][1] for m in MODELS]):5.1f}' for c in cols))

print('\n=== Question-clustered tests for the Table 1 averages ===')
print('Each question\'s paired differences are summed over the eight models; the sign-flip test flips each question\'s')
print('sum as a unit, and the 95% CI is a bootstrap over questions. Units: points (accuracy, MRA or official score).')
rng2 = np.random.default_rng(20261119)
for c, lab in [('vi', 'Video-Index, all'), ('vi_perc', 'Video-Index, perception'), ('exact', 'YT numeric, exact'),
               ('mra', 'YT numeric, MRA'), ('mc', 'YT multiple choice'), ('self', 'Self-recorded, official')]:
    x = np.array(list(D[c].values()), float); n = len(x); M = len(MODELS)
    scale = (1.0 if c in ('mra', 'self') else 100.0) / M      # per-question sum -> points averaged over models
    K = 200000
    p = np.mean(np.abs((rng2.choice([-1, 1], (K, n)) * x).sum(1)) >= abs(x.sum()) - 1e-9)
    bs = x[rng2.integers(0, n, (20000, n))].mean(1) * scale
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f'  {lab:26s} n={n:3d}  diff {x.mean() * scale:+.1f} pts  95% CI [{lo:+.1f}, {hi:+.1f}]  sign-flip p={p:.3f}')
