#!/usr/bin/env python3
"""2026-12-05: Argon writes the question plans itself, for comparison with the DeepSeek plans the Argon v5 runs used.
Same PLAN_PROMPT + question text (no video, no answers) and the same JSON parsing as run_eval.question_plan; only the
model differs (gemini-4-argon via the Kaggle proxy). One call per unique question across the 5 Argon v5 sets. Writes
runs/_argon_plans.json (sha1 key -> plan, same keys as the shared cache); never touches the shared cache."""
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault('VT_RUNS', '/mnt/video/visual_reasoning/runs')
sys.path.insert(0, '/mnt/video/vr_native/harness')
import run_eval as rv  # noqa: E402

P = os.environ['MODEL_PROXY_URL'].rstrip('/')
K = os.environ['MODEL_PROXY_API_KEY']
OUT = Path('/mnt/video/visual_reasoning/runs/_argon_plans.json')
S = Path('/mnt/video/visual_reasoning/scripts/evaluation/frozen_samples')
SETS = {'vi144': ('/mnt/video/visual_reasoning/datasets/video_index_v1_1', list(range(1, 145)))}
for s in ['vstat_youtube_numeric100', 'vstat_youtube100', 'vstat_selfrecorded100', 'vstat_youtube_numeric_heldout393']:
    SETS[s] = ('/mnt/video/visual_reasoning/datasets/vstat', sorted(json.load(open(S / f'{s}.json'))['indices']))
if len(sys.argv) > 1:   # smoke only: _argon_plans.py hss N -> plan for HSS question N (dev set) instead
    SETS = {'hss': ('/mnt/video/visual_reasoning/datasets/hss', [int(sys.argv[2])])}

todo = {}
for name, (ds, idx) in SETS.items():
    qs = rv.load_questions(Path(ds))
    for i in idx:
        q = qs[i - 1]['question']
        todo[hashlib.sha1((rv.PLAN_PROMPT + q).encode()).hexdigest()] = q
done = json.loads(OUT.read_text()) if OUT.exists() else {}
todo = {k: q for k, q in todo.items() if k not in done}
print(f'{len(todo)} plans to ask Argon for ({len(done)} already done)', flush=True)


def parse(text):
    j = json.loads(re.search(r'\{.*\}', text, re.S).group(0))
    things = []
    for t in (j.get('things') or [])[:3]:
        name = str(t.get('name', '')).strip()[:30] if isinstance(t, dict) else ''
        if name:
            things.append(dict(name=name, tracked=bool(t.get('tracked')), handled=bool(t.get('handled'))))
    return dict(things=things, **{k: str(j.get(k, '') or '').strip()[:90] for k in ('event', 'subject', 'contact')},
                **{k: bool(j.get(k)) for k in ('read', 'motion')})


def ask(item):
    key, q = item
    body = json.dumps({'contents': [{'role': 'user', 'parts': [{'text': rv.PLAN_PROMPT + q}]}]}).encode()
    err = None
    for attempt in range(4):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                P + '/genai/v1beta/models/gemini-4-argon:generateContent', data=body,
                headers={'x-goog-api-key': K, 'content-type': 'application/json'}), timeout=300))
            text = ''.join(p.get('text', '') for p in r['candidates'][0]['content']['parts'] if not p.get('thought'))
            return key, parse(text), r.get('usageMetadata', {}), None
        except Exception as e:
            err = f'{type(e).__name__}: {str(e)[:120]}'
            time.sleep(10 * (attempt + 1))
    return key, None, {}, err


usage = {'prompt': 0, 'out': 0}
fails = 0
with cf.ThreadPoolExecutor(16) as ex:
    for n, (key, plan, u, err) in enumerate(ex.map(ask, todo.items()), 1):
        if plan is None:
            fails += 1
            print(f'FAIL {key[:8]} {err}', flush=True)
        else:
            done[key] = plan
        usage['prompt'] += u.get('promptTokenCount', 0)
        usage['out'] += u.get('candidatesTokenCount', 0) + u.get('thoughtsTokenCount', 0)
        if n % 25 == 0 or n == len(todo):
            OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False))
            print(f'{n}/{len(todo)} fails {fails} tokens in {usage["prompt"]} out {usage["out"]} '
                  f'~${usage["prompt"] * 4e-6 + usage["out"] * 20e-6:.2f}', flush=True)
OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False))
print('ARGON_PLANS_DONE', flush=True)
