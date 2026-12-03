#!/usr/bin/env python3
"""Progress of the native-CLI Video-Index runs: accuracy over questions that finished (timeouts listed apart,
not counted, as the user asked on 2026-11-13), errors, no answers, and the latest lines.
  python3 runs/_native_status.py          (tmux window "status" runs it under `watch`)"""
import json
from pathlib import Path

RUNS = Path('/mnt/video/visual_reasoning/runs')
LB = {'argon': 59, 'haiku55': 40, 'gem38flash': 54, 'sonnet55': 53, 'opus55': 69}
for d in sorted(RUNS.glob('vi144_native_*_v5')):
    rows = {}
    p = d / 'predictions.jsonl'
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r['index'] not in rows or not r.get('error'):
                rows[r['index']] = r
    timeouts = [r for r in rows.values() if 'killed after' in (r.get('error') or '')]
    # Gemini: no-answers (provider filter rejections, empty replies) are not counted for now (the user, 2026-11-13)
    # 2026-11-13 ~23:55 the user: count by the full 144, so no-answers now count as wrong (none set apart)
    gem_none = []
    counted = [r for r in rows.values() if r not in timeouts and r not in gem_none]
    n = len(counted)
    right = sum(1 for r in counted if r.get('correct'))
    err = sum(1 for r in counted if r.get('error'))
    none = sum(1 for r in counted if not r.get('prediction') and not r.get('error'))
    key = d.name.replace('vi144_native_', '').replace('_v5', '')
    lb = f'  (leaderboard bare {LB[key]}/144 = {LB[key] / 1.44:.1f}%)' if key in LB else ''
    print(f'{d.name:32s} {n:3d} counted   {right:3d} right ({100 * right / max(n, 1):5.1f}%)   '
          f'timeouts (not counted) {len(timeouts)}   Gemini no-answers (not counted) {len(gem_none)}   other errors {err}   '
          f'no answer {none}{lb}')
print()
for log in sorted(RUNS.glob('vi144_native_*_v5.log'), key=lambda f: f.stat().st_mtime)[-2:]:
    print(f'--- {log.name}')
    for line in log.read_text(errors='replace').splitlines()[-4:]:
        print('   ', line[:150])
