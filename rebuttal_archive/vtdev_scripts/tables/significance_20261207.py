"""Significance tests for the own-plan rebuttal runs, as specified in
/mnt/video/paper/significance_rebuttal_20261207_spec.md. Run once (2026-12-07). Run from this folder."""
import json
import numpy as np
from scipy.stats import binomtest
exec(open('now_tables.py').read().split('PEND={}')[0])   # loaders, keys, scoring (same as the results tables)

NPERM, NBOOT, SEED = 100_000, 10_000, 0
MAIN = {'DeepSeek': 'Text', 'Sol': 'Text', 'Argon': 'Overlay'}
ARMS = ['Bare', 'Text', 'Overlay', 'Flat tools', 'Video plan']
CONF = {('Sol', 'Text', 'Overlay'): 'C1', ('Argon', 'Text', 'Overlay'): 'C2', ('DeepSeek', 'Text', 'Video plan'): 'C3'}
LOADERS = {'DeepSeek': ds, 'Sol': sol, 'Argon': arg}


def vectors(name):
    f = LOADERS[name]
    D = {(st, a): f(st, a) for st, _ in SETS for a in ARMS}
    keys = {st: [str(k) for k in range(1, 145)] if st == 'vi144' else sorted(D[(st, 'Text')].keys(), key=int) for st, _ in SETS}
    items = [(st, k) for st, _ in SETS for k in keys[st]]
    assert len(items) == 444, (name, len(items))

    def v(st, a, k, m):
        if a == 'Bare' and st == 'vi144' and name == 'DeepSeek': return float(bare_ds[k]['bare1_correct'])
        if a == 'Bare' and st == 'vi144' and name == 'Argon': return 1.0 if off.get(k, {}).get('correct') else 0.0
        return s(D[(st, a)], k, m)
    E = {a: np.array([v(st, a, k, 0) for st, k in items]) for a in ARMS}   # exact
    M = {a: np.array([v(st, a, k, 1) for st, k in items]) for a in ARMS}   # MCQ exact, numeric MRA
    return items, E, M


def perm_p(d, rng):
    d = d[d != 0]
    if len(d) == 0: return 1.0
    obs = abs(d.sum()); n = len(d); hits = 0
    for _ in range(NPERM // 10_000):
        sg = rng.choice((-1.0, 1.0), size=(10_000, n))
        hits += int((np.abs(sg @ d) >= obs - 1e-12).sum())
    return (hits + 1) / (NPERM + 1)


def boot_ci(d, rng):
    idx = rng.integers(0, len(d), size=(NBOOT, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def mcnemar(ea, eb):
    b = int(((ea == 1) & (eb == 0)).sum()); c = int(((ea == 0) & (eb == 1)).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out


rows, setrows = [], []
SUB = [('VI (144)', lambda st, k: st == 'vi144'), ('VI perception (33)', lambda st, k: st == 'vi144' and cap[k] == 'perception'),
       ('YT numeric (100)', lambda st, k: st == 'vstat_ytnum100'), ('YT MCQ (100)', lambda st, k: st == 'vstat_yt100'),
       ('Self-recorded (100)', lambda st, k: st == 'vstat_selfrec100'), ('VSTAT pooled (300)', lambda st, k: st != 'vi144')]
for name in ('DeepSeek', 'Sol', 'Argon'):
    items, E, M = vectors(name)
    main = MAIN[name]
    comps = [('Bare', a) for a in ARMS if a != 'Bare'] + [(main, a) for a in ARMS if a not in ('Bare', main)]
    res = []
    for a, b in comps:   # difference = b - a
        rng = np.random.default_rng(SEED)
        d = M[b] - M[a]
        lo, hi = boot_ci(d, rng)
        p = perm_p(d, np.random.default_rng(SEED))
        n10, n01, pm = mcnemar(E[a], E[b])
        res.append(dict(model=name, a=a, b=b, mean_a=100 * M[a].mean(), mean_b=100 * M[b].mean(), diff=100 * d.mean(),
                        lo=100 * lo, hi=100 * hi, p_perm=p, ex_a=100 * E[a].mean(), ex_b=100 * E[b].mean(),
                        a_only=n10, b_only=n01, p_mcnemar=pm, conf=CONF.get((name, a, b)) or CONF.get((name, b, a)) or ''))
        for lab, f in SUB:
            sel = np.array([f(st, k) for st, k in items])
            ds_ = d[sel]
            lo2, hi2 = boot_ci(ds_, np.random.default_rng(SEED))
            n10s, n01s, pms = mcnemar(E[a][sel], E[b][sel])
            setrows.append(dict(model=name, a=a, b=b, row=lab, mean_a=100 * M[a][sel].mean(), mean_b=100 * M[b][sel].mean(),
                                diff=100 * ds_.mean(), lo=100 * lo2, hi=100 * hi2, p_perm=perm_p(ds_, np.random.default_rng(SEED)),
                                a_only=n10s, b_only=n01s, p_mcnemar=pms))
    ph = holm(np.array([r['p_perm'] for r in res]))
    for r, h in zip(res, ph): r['p_holm'] = h
    rows += res

json.dump(dict(pooled=rows, per_set=setrows), open('/mnt/video/vtdev/notes/significance_20261207.json', 'w'), indent=1)


def fp(p): return '<0.001' if p < 0.001 else f'{p:.3f}'


out = ['## Confirmatory tests (exact two-sided McNemar on exact correctness, pooled 444, alpha 0.05)', '',
       '| ID | Model | Comparison | Exact A → B | Only A right | Only B right | p |', '|---|---|---|---|---|---|---|']
for r in rows:
    if r['conf']:   # shown in the pre-registered direction (C2: Text vs Overlay, although Argon's main arm is Overlay)
        sw = (r['model'], r['a'], r['b']) not in CONF
        a, b, ea, eb, na, nb = (r['b'], r['a'], r['ex_b'], r['ex_a'], r['b_only'], r['a_only']) if sw else (r['a'], r['b'], r['ex_a'], r['ex_b'], r['a_only'], r['b_only'])
        out.append(f"| {r['conf']} | {r['model']} | {a} vs {b} | {ea:.1f} → {eb:.1f} | {na} | {nb} | {fp(r['p_mcnemar'])} |")
out += ['', '## Secondary tests (pooled 444; score = MCQ exact, numeric MRA; difference = B − A)', '',
        '| Model | A | B | A | B | B − A | 95% CI | p (perm.) | p (Holm) | McNemar exact: only A / only B, p |',
        '|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    out.append(f"| {r['model']} | {r['a']} | {r['b']} | {r['mean_a']:.1f} | {r['mean_b']:.1f} | {r['diff']:+.1f} | "
               f"[{r['lo']:+.1f}, {r['hi']:+.1f}] | {fp(r['p_perm'])} | {fp(r['p_holm'])} | {r['a_only']} / {r['b_only']}, {fp(r['p_mcnemar'])} |")
out += ['', '## Per set (descriptive, no correction; same statistics)', '',
        '| Model | A vs B | Row | A | B | B − A | 95% CI | p (perm.) | McNemar exact p |', '|---|---|---|---|---|---|---|---|---|']
for r in setrows:
    out.append(f"| {r['model']} | {r['a']} vs {r['b']} | {r['row']} | {r['mean_a']:.1f} | {r['mean_b']:.1f} | {r['diff']:+.1f} | "
               f"[{r['lo']:+.1f}, {r['hi']:+.1f}] | {fp(r['p_perm'])} | {fp(r['p_mcnemar'])} |")
open('/mnt/video/vtdev/notes/significance_20261207_tables.md', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out[:31]))
