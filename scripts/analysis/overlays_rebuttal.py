#!/usr/bin/env python3
"""Rebuttal overlay ablation (pre-registration docs/preregistration/preregistration_rebuttal_20261125.md):
measurements as text (Perception-as-Text) vs. drawn onto images (overlays) vs. no tools, for DeepSeek-V4.1-Flash-1017,
Gemini 4 Argon and GPT-6.1 Sol on the four main sets, and Argon on the 393 held-out VSTAT YouTube numeric questions.

Scoring (amendment 2): both measurement arms are scored on their answer before the consistency check turn
(`first_answer`, recorded in every run; runs without a check turn have only one answer). Multiple-choice questions are
re-scored from that answer's letter, because the stored `correct` field belongs to the final (post-check) answer.
Numeric questions: exact match and MRA (harness/score.py). Baselines are the no-tool runs (Video-Index: Table 1's).

Tests (fixed in the pre-registration): exact two-sided McNemar on per-question correctness.
  H2  Argon, held-out 393: text vs. overlays (exact match).
  H3  Sol, the four main sets pooled (Video-Index and YouTube MC by accuracy, numeric and self-recorded numeric by
      exact match; each question once per set): text vs. overlays. Amendment 1 dropped Sol's held-out overlay run.
  Descriptive: the same pooled test for DeepSeek and Argon; overlays vs. no tools.
   python3 scripts/analysis/overlays_rebuttal.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NAME, mcnemar, rows, score, vi_capability, vi_correct  # noqa: E402

SETS = ['ytnum100', 'yt100', 'selfrec100']
RUNS = {'deepseek': dict(vi=('vi144_vtools_v05ovl_02', 'vi144_vtools_v05'),
                         vstat=('vstat_{s}_v05ovl_01', 'vstat_{s}_vtools_v05_01', 'vstat_{s}_bare_01')),
        'argon': dict(vi=('vi144_native_argon_ovl', 'vi144_native_argon_v5'),
                      vstat=('vstat_{s}_native_argon_ovl', 'vstat_{s}_native_argon_v5', 'vstat_{s}_native_argon_bare')),
        'gpt61sol': dict(vi=('vi144_native_gpt61sol_ovl', 'vi144_native_gpt61sol_v5'),
                         vstat=('vstat_{s}_native_gpt61sol_ovl', 'vstat_{s}_native_gpt61sol_v5', 'vstat_{s}_native_gpt61sol_bare'))}
HELD = ('vstat_ytnum_heldout393_native_argon_ovl', 'vstat_ytnum_heldout393_native_argon_v5',
        'vstat_ytnum_heldout393_native_argon_bare')


def letter(s):
    return str(s or '').strip()[:1].upper()


def first(rs):
    """Each question's answer before the check turn."""
    return {i: (dict(x, prediction=x['first_answer']) if x.get('first_answer') not in (None, '') else x) for i, x in rs.items()}


def scored(rs):
    """question -> (exact/correct, credit): numeric by score.py (exact, MRA), multiple choice by the answer letter."""
    num = score.numeric_scores(rs)
    out = {}
    for i, x in rs.items():
        if i in num:
            out[i] = (bool(num[i][1]), float(num[i][0]))
        else:
            c = bool(letter(x.get('prediction'))) and letter(x.get('prediction')) == letter(x.get('answer')) and not x.get('leaked')
            out[i] = (c, float(c))
    return out


def check_letter_scoring(names):
    """Letter scoring must reproduce the stored correctness on every final multiple-choice answer."""
    for n in names:
        rs = rows(n)
        num = score.numeric_scores(rs)
        s = scored(rs)
        bad = [i for i in rs if i not in num and s[i][0] != bool(rs[i].get('correct'))]
        assert not bad, (n, bad[:5])


def pct(d, qs, k=0):
    return 100 * sum(d[q][k] for q in qs) / len(qs)


def disc(a, b, qs):
    return sum(a[q][0] and not b[q][0] for q in qs), sum(b[q][0] and not a[q][0] for q in qs)


perc = [i for i, g in vi_capability().items() if g == 'perception']
print('Accuracy in % (exact match for numeric questions; MRA in brackets). Arms: no tools / overlays / text.')
pooled = {}
for m, r in RUNS.items():
    check_letter_scoring([r['vi'][0], r['vi'][1]] + [p.format(s=s) for s in SETS for p in r['vstat']])
    _, vb = vi_correct(m)
    B = {('vi', i): (v, float(v)) for i, v in vb.items()}
    O = {('vi', i): v for i, v in scored(first(rows(r['vi'][0]))).items()}
    T = {('vi', i): v for i, v in scored(first(rows(r['vi'][1]))).items()}
    for s in SETS:
        po, pt, pb = (p.format(s=s) for p in r['vstat'])
        B.update({(s, i): v for i, v in scored(rows(pb)).items()})
        O.update({(s, i): v for i, v in scored(first(rows(po))).items()})
        T.update({(s, i): v for i, v in scored(first(rows(pt))).items()})
    assert set(B) == set(O) == set(T) and len(B) == 444, (m, len(B), len(O), len(T))
    print(f'\n{NAME[m]}')
    groups = [('Video-Index 1.1 (144)', [q for q in B if q[0] == 'vi']),
              ('  perception (33)', [('vi', i) for i in perc])]
    groups += [(f'VSTAT {s}', [q for q in B if q[0] == s]) for s in SETS]
    groups += [('VSTAT pooled (300)', [q for q in B if q[0] != 'vi']), ('All four sets (444)', list(B))]
    for lab, qs in groups:
        w, l_ = disc(T, O, qs)
        mra = '' if lab.startswith(('Video', '  perc')) or 'yt100' in lab else \
            f'  [MRA {pct(B, qs, 1):.1f} / {pct(O, qs, 1):.1f} / {pct(T, qs, 1):.1f}]'
        print(f'  {lab:22s} {pct(B, qs):5.1f} / {pct(O, qs):5.1f} / {pct(T, qs):5.1f}{mra}   text vs overlays {w}/{l_} '
              f'p={mcnemar(w, l_):.3f}')
    pooled[m] = disc(T, O, list(B)), disc(O, B, list(B))

print('\nH3 (pre-registered, GPT-6.1 Sol, four main sets pooled, text vs. overlays): '
      f'{pooled["gpt61sol"][0][0]} vs {pooled["gpt61sol"][0][1]}, exact McNemar p={mcnemar(*pooled["gpt61sol"][0]):.3f}')
for m in ('deepseek', 'argon'):
    print(f'Descriptive, {NAME[m]}, same test: {pooled[m][0][0]} vs {pooled[m][0][1]}, p={mcnemar(*pooled[m][0]):.3f}')
for m in RUNS:
    print(f'Descriptive, {NAME[m]}, overlays vs. no tools, four sets pooled: {pooled[m][1][0]} vs {pooled[m][1][1]}, '
          f'p={mcnemar(*pooled[m][1]):.3f}')

# H2: Argon on the 393 held-out questions. q819 failed at key expiry in the overlay run and is retried with the next key.
po, pt, pb = HELD
O, T, B = scored(first(rows(po))), scored(first(rows(pt))), scored(rows(pb))
unanswered = sorted(i for i, x in rows(po).items() if x.get('prediction') in (None, '') or x.get('error'))
# API failures are retried, so q819 (rejected key) is pending, not wrong; q254, q1395, q1446 were over the proxy's size
# limit and count as unanswered (not rerun), as in the scoring rules.
PENDING = {819}
qs = sorted((set(O) & set(T) & set(B)) - PENDING)
w, l_ = disc(T, O, qs)
print(f'\nH2 (pre-registered, Argon, held-out, exact match): {len(qs)} questions; no tools {pct(B, qs):.1f} / overlays '
      f'{pct(O, qs):.1f} / text {pct(T, qs):.1f}; text vs overlays {w} vs {l_}, exact McNemar p={mcnemar(w, l_):.3f}')
print(f'  overlay arm without an answer: {unanswered} (pending API retry: {sorted(PENDING)}; text arm on q819: '
      f'{"right" if T[819][0] else "wrong"}, so p can only stay or fall: {mcnemar(w + T[819][0], l_):.3f} if overlays miss it)')
