#!/usr/bin/env python3
"""2026-12-05: Sol writes its own question plans for the Sol reruns (the old Sol runs used DeepSeek's cached plans).
Copy of _argon_plans.py: same PLAN_PROMPT + question text (no video, no answers), same JSON parsing; only the model
call differs (gpt-6.1-sol, OpenAI Responses API directly with the user's own key, model-default settings, as the Argon
and DeepSeek plan calls). Main 444 only (vi144, VSTAT yt100/selfrec100/ytnum100; the user 2026-12-05: main results
only). Writes runs/_sol_plans.json (sha1 key -> plan); never touches the shared cache."""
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

K = os.environ['OPENAI_API_KEY']
OUT = Path('/mnt/video/visual_reasoning/runs/_sol_plans.json')
S = Path('/mnt/video/visual_reasoning/scripts/evaluation/frozen_samples')
SETS = {'vi144': ('/mnt/video/visual_reasoning/datasets/video_index_v1_1', list(range(1, 145)))}
for s in ['vstat_youtube_numeric100', 'vstat_youtube100', 'vstat_selfrecorded100']:
    SETS[s] = ('/mnt/video/visual_reasoning/datasets/vstat', sorted(json.load(open(S / f'{s}.json'))['indices']))
if len(sys.argv) > 1:   # smoke only: _sol_plans.py hss N -> plan for HSS question N (dev set) instead
    SETS = {'hss': ('/mnt/video/visual_reasoning/datasets/hss', [int(sys.argv[2])])}

todo = {}
for name, (ds, idx) in SETS.items():
    qs = rv.load_questions(Path(ds))
    for i in idx:
        q = qs[i - 1]['question']
        todo[hashlib.sha1((rv.PLAN_PROMPT + q).encode()).hexdigest()] = q
done = json.loads(OUT.read_text()) if OUT.exists() else {}
todo = {k: q for k, q in todo.items() if k not in done}
print(f'{len(todo)} plans to ask Sol for ({len(done)} already done)', flush=True)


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
    body = json.dumps({'model': 'gpt-6.1-sol', 'input': rv.PLAN_PROMPT + q}).encode()
    err = None
    for attempt in range(4):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                'https://api.openai.com/v1/responses', data=body,
                headers={'Authorization': 'Bearer ' + K, 'content-type': 'application/json'}), timeout=600))
            text = ''.join(c.get('text', '') for o in r.get('output', []) for c in (o.get('content') or [])
                           if c.get('type') == 'output_text')
            u = r.get('usage') or {}
            return key, parse(text), {'prompt': u.get('input_tokens', 0), 'out': u.get('output_tokens', 0)}, None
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
        usage['prompt'] += u.get('prompt', 0)
        usage['out'] += u.get('out', 0)
        if n % 25 == 0 or n == len(todo):
            OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False))
            print(f'{n}/{len(todo)} fails {fails} tokens in {usage["prompt"]} out {usage["out"]}', flush=True)
OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False))
print('SOL_PLANS_DONE', flush=True)
