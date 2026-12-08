"""Does text help more where the model's own vision fails? As pre-registered (locked before this script was written):
docs/preregistration/preregistration_vision_20261207.locked.md.

Per model, over the main 444: each question is Bare-wrong or Bare-right (exact correctness of the Bare arm); among the
questions where exactly one of Text and Overlay is right (discordant pairs), which arm won. H: Text wins a larger share
of the discordant pairs in Bare-wrong than in Bare-right.
  Primary: Cochran-Mantel-Haenszel over the three models, exact conditional permutation p (group labels permuted
  within each model over its discordant pairs; 100,000 permutations, seed 0), two-sided, alpha 0.05.
  Secondary: Fisher's exact test per model (two-sided), Holm over the three; direction per model.
  Descriptive: VSTAT only, VI only, MRA for numeric questions, full counts.
Same per-question scores as final_tables.py (common.py). Seeded, so the output is identical on every run.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, SHORT, Model  # noqa: E402

NPERM, SEED = 100_000, 0


def tables(m, metric=0, sets=None):
    """[(group, winner)] for the discordant pairs of model m: group 1 = Bare-wrong (Bare exact), winner 1 = Text."""
    D = Model(m, with_ref=False)
    rows = []
    for s, k in D.items:
        if sets is not None and s not in sets:
            continue
        bare = D.value(s, 'Bare', k, 0)
        t, o = D.value(s, 'Text', k, metric), D.value(s, 'Overlay', k, metric)
        if metric == 0:
            if t == o:
                continue
            win = 1 if t == 1 else 0
        else:                                          # MRA: the arm with the higher score wins; ties are not discordant
            if abs(t - o) < 1e-12:
                continue
            win = 1 if t > o else 0
        rows.append((1 if bare == 0 else 0, win))
    return np.array(rows, dtype=int).reshape(-1, 2)


def counts(r):
    """a = Bare-wrong & Text won, b = Bare-wrong & Overlay won, c = Bare-right & Text won, d = Bare-right & Overlay won."""
    g, w = r[:, 0], r[:, 1]
    return int(((g == 1) & (w == 1)).sum()), int(((g == 1) & (w == 0)).sum()), \
        int(((g == 0) & (w == 1)).sum()), int(((g == 0) & (w == 0)).sum())


def mh_or(tabs):
    num = sum(a * d / (a + b + c + d) for a, b, c, d in tabs if a + b + c + d)
    den = sum(b * c / (a + b + c + d) for a, b, c, d in tabs if a + b + c + d)
    return num / den if den else float('inf')


def cmh_perm(rs, rng):
    """Two-sided exact conditional test: statistic |sum_k (a_k - E[a_k])|, group labels permuted within each stratum
    (margins fixed, so E[a_k] is fixed)."""
    obs, exp, strata = 0.0, 0.0, []
    for r in rs:
        g, w = r[:, 0], r[:, 1]
        n, n1, t1 = len(r), int(g.sum()), int(w.sum())
        obs += int((g & w).sum())
        exp += n1 * t1 / n if n else 0.0
        strata.append((w, n1))
    stat = abs(obs - exp)
    hits = 0
    for _ in range(NPERM // 10_000):
        tot = np.zeros(10_000)
        for w, n1 in strata:
            keys = rng.random((10_000, len(w)))
            pick = np.argsort(keys, axis=1)[:, :n1]               # a random Bare-wrong group of the same size
            tot += w[pick].sum(1)
        hits += int((np.abs(tot - exp) >= stat - 1e-9).sum())
    return (hits + 1) / (NPERM + 1)


def fisher(a, b, c, d):
    """Two-sided Fisher's exact test (sum of tables no more likely than the observed one)."""
    r1, c1, n = a + b, a + c, a + b + c + d
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    lp = lambda x: (math.lgamma(r1 + 1) + math.lgamma(n - r1 + 1) + math.lgamma(c1 + 1) + math.lgamma(n - c1 + 1)
                    - math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(r1 - x + 1) - math.lgamma(c1 - x + 1)
                    - math.lgamma(n - r1 - c1 + x + 1))
    p0 = lp(a)
    return min(1.0, sum(math.exp(lp(x)) for x in range(lo, hi + 1) if lp(x) <= p0 + 1e-9))


def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def share(x, y):
    return f'{100 * x / (x + y):5.1f}% ({x}/{x + y})' if x + y else '  n/a'


def report(label, metric=0, sets=None, tests=True):
    rng = np.random.default_rng(SEED)
    rs = {m: tables(m, metric, sets) for m in MODELS}
    tabs = {m: counts(rs[m]) for m in MODELS}
    print(f'=== {label} ===')
    print('Text share of discordant pairs (Text right, Overlay wrong) among Bare-wrong vs Bare-right questions')
    fp = {m: fisher(*tabs[m]) for m in MODELS}
    hp = dict(zip(MODELS, holm(np.array([fp[m] for m in MODELS]))))
    for m in MODELS:
        a, b, c, d = tabs[m]
        diff = (a / (a + b) if a + b else float('nan')) - (c / (c + d) if c + d else float('nan'))
        line = (f'{SHORT[m]:9s} Bare-wrong {share(a, b)}   Bare-right {share(c, d)}   difference {100 * diff:+5.1f} pts'
                f'   direction {"as H" if diff > 0 else "against H"}')
        if tests:
            line += f'   Fisher p={fp[m]:.3f} Holm p={hp[m]:.3f}'
        print(line)
    if tests:
        p = cmh_perm([rs[m] for m in MODELS], rng)
        o = mh_or([tabs[m] for m in MODELS])
        print(f'Pooled (stratified by model): Mantel-Haenszel common odds ratio {o:.2f} (>1 = Text wins more where '
              f'Bare is wrong); exact conditional permutation p={p:.4f} (two-sided, {NPERM:,} permutations, seed {SEED})')
        print('H supported (pre-registered rule: p < 0.05 and odds ratio > 1):', 'yes' if (p < 0.05 and o > 1) else 'no')
    print('Counts [Bare-wrong & Text won, Bare-wrong & Overlay won, Bare-right & Text won, Bare-right & Overlay won]: '
          + ', '.join(f'{SHORT[m]} {list(tabs[m])}' for m in MODELS))
    print()


if __name__ == '__main__':
    report('Primary and secondary: all 444, exact correctness')
    report('Descriptive: VSTAT only (300), exact', sets={'vstat_ytnum100', 'vstat_yt100', 'vstat_selfrec100'}, tests=False)
    report('Descriptive: VI only (144), exact', sets={'vi144'}, tests=False)
    report('Descriptive: all 444, winner by MRA on numeric questions (Bare group by exact, as fixed)', metric=1,
           tests=False)
