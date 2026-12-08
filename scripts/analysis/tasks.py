#!/usr/bin/env python3
"""Table 2: net questions won by Perception-as-Text (the Text arm, own plans) over Bare on VSTAT YouTube numeric
questions (exact match), per task, summed over the three models. Scoring as in final_tables.py (common.py).
   python3 scripts/analysis/tasks.py
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, Model  # noqa: E402

S = 'vstat_ytnum100'
net, n = Counter(), Counter()
for m in MODELS:
    D = Model(m, with_ref=False)
    for k in D.keys[S]:
        t = D.rows[(S, 'Text')][k]['source_task']; n[t] += 1
        net[t] += int(D.value(S, 'Text', k, 0)) - int(D.value(S, 'Bare', k, 0))
for t, v in sorted(net.items(), key=lambda x: (-x[1], x[0])):
    print(f'{t:20s} {v:+d}   ({n[t] // len(MODELS)} questions x {len(MODELS)} models)')
