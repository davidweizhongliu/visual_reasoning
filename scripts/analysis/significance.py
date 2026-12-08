#!/usr/bin/env python3
"""Significance tests of docs/REBUTTAL_SIGNIFICANCE_20261207.md (specification there; run once on 2026-12-07 with
rebuttal_archive/vtdev_scripts/tables/significance_20261207.py on branch rebuttal-archive-20261207, which this ports).
Same per-question scores as final_tables.py (common.py). Seeded, so the output is identical on every run.

  Confirmatory: exact two-sided McNemar on exact correctness, pooled 444: C1 Sol Text vs Overlay, C2 Argon Text vs
    Overlay, C3 DeepSeek Text vs Video plan.
  Secondary, per model: every arm vs Bare and every ablation arm vs the main arm (Text for DeepSeek and Sol, Overlay
    for Argon), pooled 444, score = MCQ exact / numeric MRA: mean paired difference, two-sided sign-flip permutation
    test (100,000 permutations, seed 0), paired bootstrap percentile 95% CI (10,000 resamples, seed 0), exact McNemar
    on exact correctness; Holm over each model's 7 permutation p-values. Per set: the same, descriptive.
The DeepSeek-plan reference columns are not tested.
   python3 scripts/analysis/significance.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ARMS, MAIN_ARM, MODELS, SHORT, Model, mcnemar, vi_capability  # noqa: E402

NPERM, NBOOT, SEED = 100_000, 10_000, 0
CONF = {('Sol', 'Text', 'Overlay'): 'C1', ('Argon', 'Text', 'Overlay'): 'C2', ('DeepSeek', 'Text', 'Video plan'): 'C3'}
cap = vi_capability()


def vectors(m):
    D = Model(m, with_ref=False)
    assert len(D.items) == 444, (m, len(D.items))
    E = {a: np.array([D.value(s, a, k, 0) for s, k in D.items]) for a in ARMS}   # exact
    M = {a: np.array([D.value(s, a, k, 1) for s, k in D.items]) for a in ARMS}   # MCQ exact, numeric MRA
    return D.items, E, M


def perm_p(d, rng):
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    obs = abs(d.sum()); n = len(d); hits = 0
    for _ in range(NPERM // 10_000):
        sg = rng.choice((-1.0, 1.0), size=(10_000, n))
        hits += int((np.abs(sg @ d) >= obs - 1e-12).sum())
    return (hits + 1) / (NPERM + 1)


def boot_ci(d, rng):
    idx = rng.integers(0, len(d), size=(NBOOT, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def discordant(ea, eb):
    b = int(((ea == 1) & (eb == 0)).sum()); c = int(((ea == 0) & (eb == 1)).sum())
    return b, c, mcnemar(b, c)


def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out


rows, setrows = [], []
SUB = [('VI (144)', lambda s, k: s == 'vi144'), ('VI perception (33)', lambda s, k: s == 'vi144' and cap[k] == 'perception'),
       ('YT numeric (100)', lambda s, k: s == 'vstat_ytnum100'), ('YT MCQ (100)', lambda s, k: s == 'vstat_yt100'),
       ('Self-recorded (100)', lambda s, k: s == 'vstat_selfrec100'), ('VSTAT pooled (300)', lambda s, k: s != 'vi144')]
for m in MODELS:
    name = SHORT[m]
    items, E, M = vectors(m)
    main = MAIN_ARM[m]
    comps = [('Bare', a) for a in ARMS if a != 'Bare'] + [(main, a) for a in ARMS if a not in ('Bare', main)]
    res = []
    for a, b in comps:   # difference = b - a
        d = M[b] - M[a]
        lo, hi = boot_ci(d, np.random.default_rng(SEED))
        p = perm_p(d, np.random.default_rng(SEED))
        n10, n01, pm = discordant(E[a], E[b])
        res.append(dict(model=name, a=a, b=b, mean_a=100 * M[a].mean(), mean_b=100 * M[b].mean(), diff=100 * d.mean(),
                        lo=100 * lo, hi=100 * hi, p_perm=p, ex_a=100 * E[a].mean(), ex_b=100 * E[b].mean(),
                        a_only=n10, b_only=n01, p_mcnemar=pm, conf=CONF.get((name, a, b)) or CONF.get((name, b, a)) or ''))
        for lab, f in SUB:
            sel = np.array([f(s, k) for s, k in items])
            ds_ = d[sel]
            lo2, hi2 = boot_ci(ds_, np.random.default_rng(SEED))
            n10s, n01s, pms = discordant(E[a][sel], E[b][sel])
            setrows.append(dict(model=name, a=a, b=b, row=lab, mean_a=100 * M[a][sel].mean(), mean_b=100 * M[b][sel].mean(),
                                diff=100 * ds_.mean(), lo=100 * lo2, hi=100 * hi2,
                                p_perm=perm_p(ds_, np.random.default_rng(SEED)), a_only=n10s, b_only=n01s, p_mcnemar=pms))
    ph = holm(np.array([r['p_perm'] for r in res]))
    for r, h in zip(res, ph):
        r['p_holm'] = h
    rows += res


def fp(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


out = ['### Confirmatory tests (exact two-sided McNemar on exact correctness, pooled 444, alpha 0.05)', '',
       '| ID | Model | Comparison | Exact A → B | Only A right | Only B right | p |', '|---|---|---|---|---|---|---|']
for r in rows:
    if r['conf']:   # shown in the pre-registered direction (C2: Text vs Overlay, although Argon's main arm is Overlay)
        sw = (r['model'], r['a'], r['b']) not in CONF
        a, b, ea, eb, na, nb = ((r['b'], r['a'], r['ex_b'], r['ex_a'], r['b_only'], r['a_only']) if sw else
                                (r['a'], r['b'], r['ex_a'], r['ex_b'], r['a_only'], r['b_only']))
        out.append(f"| {r['conf']} | {r['model']} | {a} vs {b} | {ea:.1f} → {eb:.1f} | {na} | {nb} | {fp(r['p_mcnemar'])} |")
out += ['', '### Secondary tests (pooled 444; score = MCQ exact, numeric MRA; difference = B − A)', '',
        '| Model | A | B | A | B | B − A | 95% CI | p (perm.) | p (Holm) | McNemar exact: only A / only B, p |',
        '|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    out.append(f"| {r['model']} | {r['a']} | {r['b']} | {r['mean_a']:.1f} | {r['mean_b']:.1f} | {r['diff']:+.1f} | "
               f"[{r['lo']:+.1f}, {r['hi']:+.1f}] | {fp(r['p_perm'])} | {fp(r['p_holm'])} | {r['a_only']} / {r['b_only']}, {fp(r['p_mcnemar'])} |")
out += ['', '### Per set (descriptive, no correction; same statistics)', '',
        '| Model | A vs B | Row | A | B | B − A | 95% CI | p (perm.) | McNemar exact p |', '|---|---|---|---|---|---|---|---|---|']
for r in setrows:
    out.append(f"| {r['model']} | {r['a']} vs {r['b']} | {r['row']} | {r['mean_a']:.1f} | {r['mean_b']:.1f} | {r['diff']:+.1f} | "
               f"[{r['lo']:+.1f}, {r['hi']:+.1f}] | {fp(r['p_perm'])} | {fp(r['p_mcnemar'])} |")
print('\n'.join(out))
