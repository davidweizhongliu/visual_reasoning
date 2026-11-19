#!/usr/bin/env python3
"""Table 2: net questions won by Perception-as-Text over the baseline on VSTAT YouTube numeric questions (exact match),
per task, summed over the eight models.
   python3 scripts/analysis/tasks.py
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, rows, score, vstat_pair  # noqa: E402

net, n = Counter(), Counter()
for m in MODELS:
    o, b = vstat_pair(m, 'ytnum100')
    ro, rb = rows(o), rows(b)
    eo, eb = score.numeric_scores(ro), score.numeric_scores(rb)
    for i in eo:
        t = ro[i]['source_task']; n[t] += 1
        net[t] += int(eo[i][1]) - int(eb[i][1])
for t, v in sorted(net.items(), key=lambda x: -x[1]):
    print(f'{t:20s} {v:+d}   ({n[t] // len(MODELS)} questions x {len(MODELS)} models)')
