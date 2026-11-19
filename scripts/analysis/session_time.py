#!/usr/bin/env python3
"""Agent session wall-clock time, Perception-as-Text versus baseline, on paired questions where both runs recorded a
time. wall_seconds covers the agent session (including the check turn), not the question plan or the prepared
overview, which run before the timer starts and were cached per video. Arms ran at different worker counts and API
loads, so ratios are approximate. Video-Index baselines without our own timing (leaderboard, DeepSeek) are skipped.
   python3 scripts/analysis/session_time.py
"""
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, NAME, rows, vi_pair, vstat_pair  # noqa: E402

allo, allb = [], []
print(f'{"Model":26s} {"n":>5s} {"total ratio":>12s} {"median ratio":>13s}')
for m in MODELS:
    pairs = [vstat_pair(m, s) for s in ('ytnum100', 'yt100', 'selfrec100')]
    if m not in ('argon', 'gem38flash', 'gem36flash', 'deepseek'):
        pairs.append(vi_pair(m))
    a, b = [], []
    for o, bn in pairs:
        O, B = rows(o), rows(bn)
        for i in O:
            if i in B and O[i].get('wall_seconds') and B[i].get('wall_seconds'):
                a.append(O[i]['wall_seconds']); b.append(B[i]['wall_seconds'])
    allo += a; allb += b
    print(f'{NAME[m]:26s} {len(a):5d} {sum(a) / sum(b):11.2f}x {st.median(a) / st.median(b):12.2f}x')
print(f'{"All":26s} {len(allo):5d} {sum(allo) / sum(allb):11.2f}x {st.median(allo) / st.median(allb):12.2f}x')
