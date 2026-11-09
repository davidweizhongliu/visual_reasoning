"""HSS rubric grading, as the benchmark defines it: an LLM judge reads the question, the reference answer, the
rubric and the model's answer, and marks each rubric criterion met or unmet; a task counts as correct only if every
criterion is met. Reports pass rate (headline) and criterion-level rubric score, overall and per domain/subdomain.

The judge sees only the final answer (the ANSWER line), never the agent's trace. HSS_JUDGE_BACKEND picks the judge:
  kaggle (default)  google/gemini-4-argon through the Kaggle model proxy (MODEL_PROXY_URL, MODEL_PROXY_API_KEY;
                    source ~/.secrets/kaggle_proxy.env). Not the paper's judge, so not leaderboard-comparable.
  anthropic         claude-opus-5, the judge used in the HSS paper (ANTHROPIC_API_KEY), effort HSS_JUDGE_EFFORT.
HSS_JUDGE_MODEL overrides the model. A missing or empty answer fails every criterion without a call. Judgements are cached next to the predictions, keyed by task and answer, so a
rerun bills only new answers.

  python3 grading/grade_hss.py <predictions.jsonl> [--dataset datasets/hss] [--workers 8]
writes <predictions>_hss_graded.jsonl and <predictions>_hss_summary.txt next to the predictions.
The anthropic backend needs the Anthropic SDK (e.g. /scratch/gpfs/KARTHIKN/dl3533/judge_venv/bin/python)."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading

import re
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
BACKEND = os.environ.get('HSS_JUDGE_BACKEND', 'kaggle')
MODEL = os.environ.get('HSS_JUDGE_MODEL', 'google/gemini-4-argon' if BACKEND == 'kaggle' else 'claude-opus-5')
EFFORT = os.environ.get('HSS_JUDGE_EFFORT', 'high')

INSTRUCTIONS = """You are grading an answer to a visual-reasoning question about a video. You do not see the video.
You are given the question, a reference answer written by the question's author, a rubric of criteria, and the
candidate answer. For each criterion, decide whether the candidate answer meets it. Judge the substance against the
reference answer and the criterion: wording may differ, but the candidate must commit to the same conclusion; an
answer that hedges between alternatives, contradicts the criterion, or never commits does not meet it. Give a
one-sentence justification per criterion."""


def schema(n):
    return {'type': 'object', 'additionalProperties': False, 'required': ['criteria'],
            'properties': {'criteria': {'type': 'array', 'minItems': n, 'maxItems': n, 'items': {
                'type': 'object', 'additionalProperties': False, 'required': ['id', 'met', 'justification'],
                'properties': {'id': {'type': 'string'}, 'met': {'type': 'boolean'},
                               'justification': {'type': 'string'}}}}}}


def ask_anthropic(client, content, n):
    response = client.messages.create(
        model=MODEL, max_tokens=16000, output_config={'effort': EFFORT, 'format': {
            'type': 'json_schema', 'schema': schema(n)}},
        messages=[{'role': 'user', 'content': content}])
    if response.stop_reason == 'refusal':
        raise RuntimeError(f'judge refused ({response.stop_details})')
    if response.stop_reason == 'max_tokens':
        raise RuntimeError('judge hit max_tokens')
    return json.loads(next(b.text for b in response.content if b.type == 'text'))


def ask_kaggle(content, n):
    url = os.environ['MODEL_PROXY_URL'].rstrip('/') + '/openapi/chat/completions'
    content += ('\n\nReply with JSON only, no other text, in exactly this form: {"criteria": [{"id": "<criterion id>", '
                '"met": true or false, "justification": "<one sentence>"}, ...]} with one entry per criterion.')
    body = json.dumps(dict(model=MODEL, messages=[{'role': 'user', 'content': content}], max_tokens=16000)).encode()
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, data=body, headers={
                'Authorization': 'Bearer ' + os.environ['MODEL_PROXY_API_KEY'], 'Content-Type': 'application/json'})
            text = json.load(urllib.request.urlopen(request, timeout=600))['choices'][0]['message']['content']
            found = re.search(r'\{.*\}', text or '', re.S)
            if not found:
                raise ValueError('no JSON in judge reply')
            return json.loads(found.group(0))
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            if attempt == 3 or (isinstance(e, urllib.error.HTTPError) and e.code in (400, 401, 403)):
                raise
            time.sleep(10 * (attempt + 1))


def judge(client, row, answer):
    rubric = '\n'.join(f"- id {c['id']}: {c['title']}" for c in row['rubric_criteria'])
    content = (f"{INSTRUCTIONS}\n\nQUESTION:\n{row['question']}\n\nREFERENCE ANSWER:\n{row['answer']}\n\n"
               f"RUBRIC CRITERIA:\n{rubric}\n\nCANDIDATE ANSWER:\n{answer}\n\n"
               "Return one entry per criterion, using the criterion ids above.")
    n = len(row['rubric_criteria'])
    reply = ask_kaggle(content, n) if BACKEND == 'kaggle' else ask_anthropic(client, content, n)
    verdicts = {c['id']: c for c in reply['criteria']}
    missing = [c['id'] for c in row['rubric_criteria'] if c['id'] not in verdicts]
    if missing:
        raise RuntimeError(f'judge omitted criteria {missing}')
    return [dict(id=c['id'], title=c['title'], met=bool(verdicts[c['id']]['met']),
                 justification=verdicts[c['id']]['justification']) for c in row['rubric_criteria']]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('predictions', type=Path)
    p.add_argument('--dataset', type=Path, default=ROOT / 'datasets/hss')
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    rows = [q for group in json.loads((a.dataset / 'vstat_qa_clean.json').read_text())['data'].values() for q in group]
    preds = {}
    for line in a.predictions.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            preds[int(r['index'])] = (r.get('prediction') or '').strip()
    cache_path = a.predictions.with_name(a.predictions.stem + '_hss_judge_cache.jsonl')
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            c = json.loads(line)
            cache[c['cache_key']] = c['criteria']
    lock = threading.Lock()
    if BACKEND == 'kaggle':
        client = None
    else:
        import anthropic
        client = anthropic.Anthropic()

    def grade(index):
        row, answer = rows[index - 1], preds[index]
        if not answer:
            return index, [dict(id=c['id'], title=c['title'], met=False, justification='no answer')
                           for c in row['rubric_criteria']], None
        key = hashlib.sha256(json.dumps([BACKEND, MODEL, EFFORT, row['task_id'], answer]).encode()).hexdigest()
        if key in cache:
            return index, cache[key], None
        try:
            criteria = judge(client, row, answer)
        except Exception as e:   # reported, not scored as wrong
            return index, None, f'{type(e).__name__}: {e}'
        with lock, cache_path.open('a') as f:
            f.write(json.dumps(dict(cache_key=key, task_id=row['task_id'], criteria=criteria)) + '\n')
        return index, criteria, None

    with ThreadPoolExecutor(a.workers) as pool:
        results = sorted(pool.map(grade, sorted(preds)))
    graded, errors = [], []
    per = defaultdict(lambda: dict(tasks=0, passed=0, criteria=0, met=0))
    for index, criteria, error in results:
        row = rows[index - 1]
        if error:
            errors.append((index, error))
            continue
        passed = all(c['met'] for c in criteria)
        graded.append(dict(index=index, task_id=row['task_id'], domain=row['domain'], subdomain=row['source_task'],
                           prediction=preds[index], correct=passed, criteria=criteria))
        for name in ('ALL', row['domain'], '  ' + row['source_task']):
            b = per[name]
            b['tasks'] += 1; b['passed'] += passed; b['criteria'] += len(criteria); b['met'] += sum(c['met'] for c in criteria)
    out = a.predictions.with_name(a.predictions.stem + '_hss_graded.jsonl')
    out.write_text(''.join(json.dumps(g, ensure_ascii=False) + '\n' for g in graded))
    order = ['ALL'] + sorted({r['domain'] for r in rows}, key=str)
    lines = [f'HSS rubric grading ({BACKEND}: {MODEL}): {len(graded)} graded, {len(errors)} judge errors',
             f"{'group':44s} {'pass':>9s} {'pass%':>6s} {'rubric%':>8s}"]
    for d in order:
        for name in [d] + (sorted(n for n in per if n.startswith('  ') and any(
                r['domain'] == d and '  ' + r['source_task'] == n for r in rows)) if d != 'ALL' else []):
            if name in per:
                b = per[name]
                lines.append(f"{name[:44]:44s} {b['passed']:4d}/{b['tasks']:<4d} {100 * b['passed'] / b['tasks']:5.1f}% "
                             f"{100 * b['met'] / b['criteria']:7.1f}%")
    lines += [f'judge error q{i}: {e}' for i, e in errors]
    text = '\n'.join(lines)
    print(text)
    a.predictions.with_name(a.predictions.stem + '_hss_summary.txt').write_text(text + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
