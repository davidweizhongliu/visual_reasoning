"""Compare Argon-written question plans with the cached DeepSeek plans the Argon v5 runs used (per question instance)."""
import hashlib, json, os, re, sys
from pathlib import Path
os.environ.setdefault('VT_RUNS', '/mnt/video/visual_reasoning/runs')
sys.path.insert(0, '/mnt/video/vr_native/harness')
import run_eval as rv
ds_cache = json.load(open('/mnt/video/visual_reasoning/runs/_cache/question_plan.json'))
ar = json.load(open('/mnt/video/visual_reasoning/runs/_argon_plans.json'))
S = Path('/mnt/video/visual_reasoning/scripts/evaluation/frozen_samples')
SETS = {'vi144': ('/mnt/video/visual_reasoning/datasets/video_index_v1_1', list(range(1, 145)))}
for s in ['vstat_youtube_numeric100', 'vstat_youtube100', 'vstat_selfrecorded100', 'vstat_youtube_numeric_heldout393']:
    SETS[s] = ('/mnt/video/visual_reasoning/datasets/vstat', sorted(json.load(open(S / f'{s}.json'))['indices']))
low = lambda s: (s or '').strip().lower()
words = lambda s: set(re.findall(r'[a-z0-9]+', low(s)))
def jac(a, b):
    a, b = words(a), words(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)
def tset(p, f): return frozenset(low(t['name']) for t in p.get('things', []) if t.get(f))
def passes(p):  # which overview passes run (ignoring the exact query strings)
    return (len(tset(p, 'tracked')) > 0, len(tset(p, 'handled')) > 0, bool(p.get('read')), bool(p.get('event')),
            bool(p.get('subject')), bool(p.get('contact')))
examples = []
for name, (ds, idx) in SETS.items():
    qs = rv.load_questions(Path(ds))
    r = dict(n=0, same_all=0, same_passes=0, tracked=0, handled=0, read=0, motion=0, things=0, ev=[], subj=[], nodeep=0)
    for i in idx:
        q = qs[i - 1]['question']; k = hashlib.sha1((rv.PLAN_PROMPT + q).encode()).hexdigest()
        d, a = ds_cache.get(k), ar.get(k)
        if not d: r['nodeep'] += 1; continue
        r['n'] += 1
        dd = {x: d.get(x) for x in ('things', 'event', 'subject', 'contact', 'read', 'motion')}
        r['same_all'] += dd == {x: a.get(x) for x in dd}
        r['same_passes'] += passes(d) == passes(a)
        r['tracked'] += tset(d, 'tracked') == tset(a, 'tracked')
        r['handled'] += tset(d, 'handled') == tset(a, 'handled')
        r['things'] += frozenset(low(t['name']) for t in d['things']) == frozenset(low(t['name']) for t in a['things'])
        r['read'] += bool(d.get('read')) == bool(a.get('read'))
        r['motion'] += bool(d.get('motion')) == bool(a.get('motion'))
        r['ev'].append(jac(d.get('event'), a.get('event'))); r['subj'].append(jac(d.get('subject'), a.get('subject')))
        examples.append((name, i, d, a))
    n = r['n']; pc = lambda x: f'{100 * r[x] / n:.0f}%'
    med = lambda v: sorted(v)[len(v) // 2]
    print(f"{name:34s} n={n:3d} (no DS plan {r['nodeep']}) identical {pc('same_all')} | same passes {pc('same_passes')} | "
          f"tracked set {pc('tracked')} handled set {pc('handled')} things {pc('things')} read {pc('read')} "
          f"motion {pc('motion')} | event word-overlap median {med(r['ev']):.2f} subject {med(r['subj']):.2f}")
json.dump([dict(set=s, index=i, deepseek=d, argon=a) for s, i, d, a in examples],
          open('/mnt/video/visual_reasoning/runs/_argon_plans_compare_examples.json', 'w'), indent=1, ensure_ascii=False)
