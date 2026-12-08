#!/usr/bin/env python3
"""Agent session wall-clock time, Perception-as-Text (the Text arm, own plans) versus Bare, on paired questions where
both runs recorded a time (the scored row of each question, see common.py). wall_seconds covers the agent session
(including DeepSeek's check turn), not the question plan, which runs before the timer starts. Arms ran at different
worker counts, routes and API loads, so ratios are approximate. Video-Index Bare for DeepSeek and Argon is the
leaderboard's result (no timing of ours), so their Video-Index questions are skipped.
   python3 scripts/analysis/session_time.py
"""
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, SETS, SHORT, load, run_names  # noqa: E402

allo, allb = [], []
print(f'{"Model":10s} {"n":>5s} {"total ratio":>12s} {"median ratio":>13s}')
for m in MODELS:
    a, b = [], []
    for s, _ in SETS:
        if run_names(m, s, 'Bare') is None:
            continue
        O, B = load(run_names(m, s, 'Text')), load(run_names(m, s, 'Bare'))
        for i in O:
            if i in B and O[i].get('wall_seconds') and B[i].get('wall_seconds'):
                a.append(O[i]['wall_seconds']); b.append(B[i]['wall_seconds'])
    allo += a; allb += b
    print(f'{SHORT[m]:10s} {len(a):5d} {sum(a) / sum(b):11.2f}x {st.median(a) / st.median(b):12.2f}x')
print(f'{"All":10s} {len(allo):5d} {sum(allo) / sum(allb):11.2f}x {st.median(allo) / st.median(allb):12.2f}x')
