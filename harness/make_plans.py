#!/usr/bin/env python3
"""Each model's own question plans for its Perception-as-Text arms (native.py --plan-file).

  python make_plans.py sol      -> plans/sol.json      (GPT-6.1 Sol, OpenAI Responses API, OPENAI_API_KEY)
  python make_plans.py argon    -> plans/argon.json    (Gemini 4 Argon, Kaggle's model proxy, MODEL_PROXY_*)

The same text-only call as DeepSeek's plans (run_eval.question_plan): PLAN_PROMPT + the question text, never the video
or the answer, the model's default settings, the same JSON parsing. Keys are sha1(PLAN_PROMPT + question), as native.py
looks them up. Questions already in the file are skipped, so the shipped files (the plans the reported runs used, made
on 2026-12-05 by the archived _argon_plans.py and _sol_plans.py) are never replaced; a missing question costs one call.
Sets: the main 444 (Video-Index 144, VSTAT YouTube numeric, YouTube multiple choice and self-recorded 100 each)."""
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_eval as rv  # noqa: E402

DATASETS = Path(os.environ.get('VT_DATASETS', HERE.parent / 'datasets'))
SAMPLES = HERE.parent / 'scripts' / 'evaluation' / 'frozen_samples'


def questions():
    sets = [(DATASETS / 'video_index_v1_1', list(range(1, 145)))]
    for s in ('vstat_youtube_numeric100', 'vstat_youtube100', 'vstat_selfrecorded100'):
        sets.append((DATASETS / 'vstat', sorted(json.load(open(SAMPLES / f'{s}.json'))['indices'])))
    out = {}
    for ds, idx in sets:
        qs = rv.load_questions(ds)
        for i in idx:
            q = qs[i - 1]['question']
            out[hashlib.sha1((rv.PLAN_PROMPT + q).encode()).hexdigest()] = q
    return out


def parse(text):
    j = json.loads(re.search(r'\{.*\}', text, re.S).group(0))
    things = []
    for t in (j.get('things') or [])[:3]:
        name = str(t.get('name', '')).strip()[:30] if isinstance(t, dict) else ''
        if name:
            things.append(dict(name=name, tracked=bool(t.get('tracked')), handled=bool(t.get('handled'))))
    return dict(things=things, **{k: str(j.get(k, '') or '').strip()[:90] for k in ('event', 'subject', 'contact')},
                **{k: bool(j.get(k)) for k in ('read', 'motion')})


def call_sol(q):
    body = json.dumps({'model': 'gpt-6.1-sol', 'input': rv.PLAN_PROMPT + q}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        'https://api.openai.com/v1/responses', data=body,
        headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY'], 'content-type': 'application/json'}),
        timeout=600))
    return ''.join(c.get('text', '') for o in r.get('output', []) for c in (o.get('content') or [])
                   if c.get('type') == 'output_text')


def call_argon(q):
    body = json.dumps({'contents': [{'role': 'user', 'parts': [{'text': rv.PLAN_PROMPT + q}]}]}).encode()
    proxy = os.environ.get('MODEL_PROXY_URL', 'https://mp-staging.kaggle.net/models').rstrip('/')
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        proxy + '/genai/v1beta/models/gemini-4-argon:generateContent', data=body,
        headers={'x-goog-api-key': os.environ['MODEL_PROXY_API_KEY'], 'content-type': 'application/json'}),
        timeout=300))
    return ''.join(p.get('text', '') for p in r['candidates'][0]['content']['parts'] if not p.get('thought'))


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ('sol', 'argon'):
        sys.exit(__doc__)
    model = sys.argv[1]
    out = HERE / 'plans' / f'{model}.json'
    done = json.loads(out.read_text()) if out.exists() else {}
    todo = {k: q for k, q in questions().items() if k not in done}
    print(f'{model}: {len(todo)} plans to make ({len(done)} already in {out.name})', flush=True)
    if not todo:
        return
    ask = call_sol if model == 'sol' else call_argon

    def one(item):
        key, q = item
        err = None
        for attempt in range(4):
            try:
                return key, parse(ask(q)), None
            except Exception as e:
                err = f'{type(e).__name__}: {str(e)[:120]}'
                time.sleep(10 * (attempt + 1))
        return key, None, err

    with cf.ThreadPoolExecutor(16) as ex:
        for key, plan, err in ex.map(one, todo.items()):
            if plan is None:
                print(f'FAIL {key[:8]} {err}', flush=True)
            else:
                done[key] = plan
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(done, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
