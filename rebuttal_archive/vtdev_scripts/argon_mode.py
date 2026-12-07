"""Argon ablation mode (rule fixed 2026-12-05, before results): the own-plan arm (text v5 vs overlay) with the higher
all-pooled score over the main 444 (MCQ exact, numeric MRA; first answer; unanswered = 0). Prints 'overlay' or 'text'
on the last line. Kept in vtdev (hidden from agents)."""
import json, sys
sys.path.insert(0, '/mnt/video/visual_reasoning/harness')
from score import _numeric_mra, _extract_last_integer
R = '/mnt/video/visual_reasoning/runs/'
SETS = ['vi144', 'vstat_ytnum100', 'vstat_yt100', 'vstat_selfrec100']


def load1(d):
    rows = {}
    for l in open(R + d + '/predictions.jsonl'):
        r = json.loads(l); k = str(r['index'])
        ok = not r.get('error') and (r.get('prediction') or r.get('first_answer'))
        if k not in rows or (ok and not rows[k][1]):
            rows[k] = (r, bool(ok))
    return {k: v[0] for k, v in rows.items()}


def score(r):
    if not r or r.get('error'):
        return 0.0
    p = r.get('first_answer') if r.get('first_answer') is not None else r.get('prediction')
    g = r['answer']
    if r['answer_type'] == 'mcq':
        return float(str(p).strip().upper()[:1] == str(g).strip().upper()[:1]) if p else 0.0
    pi = _extract_last_integer(str(p)) if p is not None else None
    try:
        return _numeric_mra(pi, _extract_last_integer(str(g))) if pi is not None else 0.0
    except Exception:
        return 0.0


res = {}
for arm, suf in (('text', '_native_argon_v5ownplan'), ('overlay', '_native_argon_ovlownplan')):
    tot = ans = 0
    for st in SETS:
        D = load1(st + suf)
        tot += sum(score(r) for r in D.values())
        ans += sum(1 for r in D.values() if not r.get('error') and (r.get('prediction') or r.get('first_answer')))
    res[arm] = (100 * tot / 444, ans)
    print(f'{arm}: all-pooled {100 * tot / 444:.1f} ({ans}/444 answered)')
print('overlay' if res['overlay'][0] >= res['text'][0] else 'text')
