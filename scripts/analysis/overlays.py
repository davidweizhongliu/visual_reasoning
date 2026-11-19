#!/usr/bin/env python3
"""Table 5: DeepSeek-V4.1-Flash-1017 without tools, with the measurements drawn onto images (overlay arm, worktree
vr_ablation, branch ablation-observation), and with Perception-as-Text, on the four evaluation sets.
   python3 scripts/analysis/overlays.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import correct, deepseek_vi_bare, mcnemar, rows, score, selfrec_official  # noqa: E402

ARMS = {'Base (no tools)': dict(vi=None, ytnum='vstat_ytnum100_bare_01', mc='vstat_yt100_bare_01', self='vstat_selfrec100_bare_01'),
        'Overlays': dict(vi='vi144_vtools_v05ovl_02', ytnum='vstat_ytnum100_v05ovl_01', mc='vstat_yt100_v05ovl_01', self='vstat_selfrec100_v05ovl_01'),
        'Perception-as-Text': dict(vi='vi144_vtools_v05', ytnum='vstat_ytnum100_vtools_v05_01', mc='vstat_yt100_vtools_v05_01', self='vstat_selfrec100_vtools_v05_01')}
res = {}
print(f'{"Arm":20s} {"VI":>6s} {"exact":>6s} {"MRA":>6s} {"YT MC":>6s} {"Self":>6s}   self-rec. numeric subset (29 q): MRA, exact')
for arm, r in ARMS.items():
    vi = deepseek_vi_bare() if r['vi'] is None else correct(rows(r['vi']))
    nu = score.numeric_scores(rows(r['ytnum'])); mc = correct(rows(r['mc'])); sr = rows(r['self']); sn = score.numeric_scores(sr)
    assert len(vi) == 144 and len(nu) == len(mc) == len(sr) == 100
    res[arm] = dict(vi=vi, ex={i: v[1] for i, v in nu.items()}, mc=mc)
    print(f'{arm:20s} {100 * sum(vi.values()) / 144:6.1f} {sum(v[1] for v in nu.values()):6d} {100 * sum(v[0] for v in nu.values()) / 100:6.1f}'
          f' {sum(mc.values()):6d} {selfrec_official(sr):6.1f}   {100 * sum(v[0] for v in sn.values()) / len(sn):.1f}, {sum(v[1] for v in sn.values())}/{len(sn)}')
print('\nPaired exact McNemar (one model; questions independent within a set):')
for x, y in [('Perception-as-Text', 'Base (no tools)'), ('Overlays', 'Base (no tools)'), ('Perception-as-Text', 'Overlays')]:
    for k, lab in [('vi', 'Video-Index'), ('ex', 'YT numeric exact'), ('mc', 'YT MC')]:
        a, b = res[x][k], res[y][k]
        w = sum(a[i] and not b[i] for i in a); l_ = sum(b[i] and not a[i] for i in a)
        print(f'  {x} vs {y:16s} {lab:18s} discordant {w}/{l_}  p={mcnemar(w, l_):.3f}')
