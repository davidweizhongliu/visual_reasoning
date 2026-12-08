#!/usr/bin/env python3
"""Per-model accuracy tables of docs/REBUTTAL_RESULTS_20261207.md: three models x five arms (plus Sol's and Argon's
two DeepSeek-plan reference columns) on the main 444 questions. Scoring rules: common.py. The best value of each row
is in bold (ties all bold). "Answered" counts questions with a valid answer (Video-Index Bare from the leaderboard
counts as 144).
   python3 scripts/analysis/final_tables.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, NAME, VSTAT, Model, vi_capability  # noqa: E402

cap = vi_capability()
per = [k for k in range(1, 145) if cap[k] == 'perception']
assert len(per) == 33
for m in MODELS:
    D = Model(m)
    K = D.keys
    rows = [('VI (144)', [('vi144', k) for k in K['vi144']], 1),
            ('VI perception (33)', [('vi144', k) for k in per], 1),
            ('YT numeric, MRA (100)', [('vstat_ytnum100', k) for k in K['vstat_ytnum100']], 1),
            ('YT numeric, exact (100)', [('vstat_ytnum100', k) for k in K['vstat_ytnum100']], 0),
            ('YT MCQ (100)', [('vstat_yt100', k) for k in K['vstat_yt100']], 1),
            ('Self-recorded, MRA (100)', [('vstat_selfrec100', k) for k in K['vstat_selfrec100']], 1),
            ('Self-recorded, exact (100)', [('vstat_selfrec100', k) for k in K['vstat_selfrec100']], 0),
            ('VSTAT pooled (300)', [(s, k) for s in VSTAT for k in K[s]], 1),
            ('All pooled (444)', D.items, 1)]
    print(f'### {NAME[m]}\n\n| Row | ' + ' | '.join(D.arms) + ' |\n|---|' + '---|' * len(D.arms))
    for lab, items, metric in rows:
        vals = [100 * sum(D.value(s, a, k, metric) for s, k in items) / len(items) for a in D.arms]
        best = max(vals)
        print(f'| {lab} | ' + ' | '.join(('**%.1f**' if abs(x - best) < 1e-9 else '%.1f') % x for x in vals) + ' |')
    print('| Answered | ' + ' | '.join(str(D.answered(a)) for a in D.arms) + ' |\n')
