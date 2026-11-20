#!/usr/bin/env python3
"""Supplementary Table 6: 95% bootstrap CIs for the rows that had none (added 2026-11-20). Each CI resamples the unit
the row's test treats as independent, from the same paired data as the existing scripts (imported, their output
suppressed):
  - perception minus other labels (main_results.py): questions resampled within each label group, differences summed
    over the eight models;
  - questions with vt (tool_use.py): question clusters (set, question) of the vt group, ratio of summed differences
    to summed model-question pairs;
  - held-out (heldout.py): videos, exact-match difference over the 393 questions;
  - overlay comparison (overlays.py, DeepSeek): questions, paired difference within each set.
   python3 scripts/analysis/table6_cis.py
"""
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
K = 20000
rng = np.random.default_rng(20261120)


def quiet_import(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return __import__(name)


def ci(stat, data, k=K):
    bs = [stat(data, rng.integers(0, len(data), len(data))) for _ in range(k)]
    return np.percentile(bs, [2.5, 97.5])


def row(label, eff, lo, hi):
    print(f'  {label:44s} {eff:+5.1f} pts   95% CI [{lo:+.1f}, {hi:+.1f}]')


print('=== Table 6: CIs for rows without one ===')

# perception minus other labels
mr = quiet_import('main_results')
d, isp, M = mr.d, mr.isp, mr.M
dp, do = d[isp], d[~isp]
bs = [dp[rng.integers(0, len(dp), len(dp))].mean() - do[rng.integers(0, len(do), len(do))].mean() for _ in range(K)]
lo, hi = np.percentile(bs, [2.5, 97.5])
row('Perception minus other labels', 100 * (dp.mean() - do.mean()) / M, 100 * lo / M, 100 * hi / M)

# questions with vt
tu = quiet_import('tool_use')
keys = list(tu.clusters[True])
X = np.array([[tu.clusters[True][q], tu.cl_n[True][q]] for q in keys], float)
gain = lambda A, s=slice(None): A[s, 0].sum() / A[s, 1].sum()  # noqa: E731
lo, hi = ci(lambda A, s: gain(A, s), X)
row(f'Questions with vt ({len(X)} question clusters)', 100 * gain(X), 100 * lo, 100 * hi)

# held-out, video-clustered
ho = quiet_import('heldout')
V = np.array([[sum(int(ho.nv[i][1]) - int(ho.nb[i][1]) for i in v), len(v)] for v in ho.vid.values()], float)
lo, hi = ci(lambda A, s: A[s, 0].sum() / A[s, 1].sum(), V)
row(f'Held-out, Argon YT numeric exact ({len(V)} videos)', 100 * gain(V), 100 * lo, 100 * hi)

# overlay comparison, DeepSeek (single model, questions)
ov = quiet_import('overlays')
for x, y, lab in [('Perception-as-Text', 'Base (no tools)', 'Text vs. base'), ('Overlays', 'Base (no tools)', 'Overlays vs. base'),
                  ('Perception-as-Text', 'Overlays', 'Text vs. overlays')]:
    for k, setlab in [('ex', 'YT numeric'), ('vi', 'VI')]:
        a, b = ov.res[x][k], ov.res[y][k]
        q = sorted(a)
        diff = np.array([int(a[i]) - int(b[i]) for i in q], float)
        lo, hi = ci(lambda A, s: A[s].mean(), diff)
        row(f'{lab}, {setlab}', 100 * diff.mean(), 100 * lo, 100 * hi)
