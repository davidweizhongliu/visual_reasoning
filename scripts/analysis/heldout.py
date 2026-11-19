#!/usr/bin/env python3
"""Sec. 5.3: the pre-registered held-out confirmation (Gemini 4 Argon, 393 VSTAT YouTube numeric questions never used
before; paper/preregistration_argon_20261116.locked.md). H1: exact match, exact two-sided McNemar. H1b: video-clustered
sign-flip test (questions from the same video flipped together), for exact match and MRA.
   python3 scripts/analysis/heldout.py
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, mcnemar, rows, score  # noqa: E402

B, V = rows('vstat_ytnum_heldout393_native_argon_bare'), rows('vstat_ytnum_heldout393_native_argon_v5')
idx = json.load(open(f'{ROOT}/scripts/evaluation/frozen_samples/vstat_youtube_numeric_heldout393.json'))['indices']
assert set(idx) <= set(B) and set(idx) <= set(V)
nb, nv = score.numeric_scores({i: B[i] for i in idx}), score.numeric_scores({i: V[i] for i in idx})
N = len(idx); eb = sum(nb[i][1] for i in idx); ev = sum(nv[i][1] for i in idx)
w = sum(nv[i][1] and not nb[i][1] for i in idx); l_ = sum(nb[i][1] and not nv[i][1] for i in idx)
print(f'H1: exact {eb}/{N} ({100 * eb / N:.2f}%) -> {ev}/{N} ({100 * ev / N:.2f}%), {100 * (ev - eb) / N:+.2f} pts; '
      f'discordant {w}/{l_}; exact McNemar p = {mcnemar(w, l_):.5f}')
un = lambda R: sum(bool(R[i].get('error')) or R[i].get('prediction') in (None, '') for i in idx)  # noqa: E731
print(f'unanswered: Perception-as-Text {un(V)}, baseline {un(B)}')
mb = np.mean([nb[i][0] for i in idx]); mv = np.mean([nv[i][0] for i in idx])
print(f'MRA {100 * mb:.1f} -> {100 * mv:.1f} ({100 * (mv - mb):+.1f})')
qs = json.load(open(f'{ROOT}/datasets/vstat/vstat_qa_clean.json'))['data']; allq = [q for r in qs.values() for q in r]
vid = collections.defaultdict(list)
for i in idx:
    vid[allq[i - 1]['video_path']].append(i)
rng = np.random.default_rng(20261117)
for name, f in [('exact', lambda i: int(nv[i][1]) - int(nb[i][1])), ('MRA', lambda i: nv[i][0] - nb[i][0])]:
    cl = np.array([sum(f(i) for i in v) for v in vid.values()]); obs = abs(cl.sum()); K = 100000
    cnt = sum(abs((rng.choice([-1, 1], len(cl)) * cl).sum()) >= obs - 1e-12 for _ in range(K))
    print(f'H1b video-clustered sign-flip ({len(cl)} videos), {name}: p = {cnt / K:.5f}')
