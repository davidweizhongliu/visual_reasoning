#!/usr/bin/env python3
"""Combine the independent answers of a --samples run into one answer per question.

Multiple-choice questions: the most common choice (ties: the earliest sample). Open questions: a text-only model call
sees the question and the sampled answers (never the video, never the gold answer or rubric) and picks the answer that
most of the samples agree with in substance. Writes predictions_agg.jsonl next to predictions.jsonl.

  python aggregate_samples.py RUN_DIR [--route deepseek]
"""
import argparse
import json
import os
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

API = {'deepseek': ('https://api.deepseek.com/chat/completions', 'DEEPSEEK_API_KEY', 'deepseek-flash'),
       'openai': ('https://api.openai.com/v1/chat/completions', 'OPENAI_API_KEY', 'gpt-5.6-luna')}
PROMPT = ('Several independent attempts answered the same question about a video. You cannot see the video and you '
          'must not judge which answer is true. Group the answers by what they conclude (the answer to the question, '
          'not the wording or the evidence cited), and pick one answer from the largest group; if the groups are equally '
          'large, pick the answer whose conclusion follows most directly from the evidence it states. Reply with JSON '
          'only: {"groups": [[answer numbers], ...], "pick": <answer number>}.\n\nQuestion:\n{question}\n\n{answers}')
CHOICE = re.compile(r'^\s*\(?([A-Z])\)?(?:[.):\s]|$)')


def pick_open(question, answers, route):
    url, key, model = API[route]
    listed = '\n\n'.join(f'Answer {k}:\n{a}' for k, a in enumerate(answers, 1))
    body = json.dumps(dict(model=model, max_tokens=4000, messages=[{'role': 'user', 'content': PROMPT.replace(
        '{question}', question).replace('{answers}', listed)}])).encode()
    req = urllib.request.Request(url, data=body, headers={'Authorization': 'Bearer ' + os.environ[key],
                                                          'Content-Type': 'application/json'})
    text = json.load(urllib.request.urlopen(req, timeout=300))['choices'][0]['message']['content']
    j = json.loads(re.search(r'\{.*\}', text, re.S).group(0))
    k = int(j['pick'])
    if not 1 <= k <= len(answers):
        raise ValueError(f'pick {k} out of range')
    return k, j.get('groups')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--route', choices=list(API), default='deepseek')
    a = p.parse_args()
    rows = defaultdict(dict)
    for line in (a.run_dir / 'predictions.jsonl').read_text().splitlines():
        r = json.loads(line)
        if not r.get('error'):
            rows[r['index']][r.get('sample', 1)] = r            # latest attempt per sample
    out = []
    for idx in sorted(rows):
        samples = [rows[idx][k] for k in sorted(rows[idx])]
        answered = [r for r in samples if r.get('prediction')]
        base = dict(samples[0])
        base['samples_used'] = [r.get('sample', 1) for r in answered]
        base['sample_predictions'] = [r.get('prediction') for r in samples]
        if not answered:
            base.update(prediction=None, aggregation='no sample answered')
        elif len(answered) == 1:
            base.update(prediction=answered[0]['prediction'], correct=answered[0].get('correct'),
                        aggregation='one sample answered')
        elif samples[0]['answer_type'] == 'mcq':
            letters = [m.group(1) if (m := CHOICE.match(r['prediction'])) else r['prediction'].strip()[:1]
                       for r in answered]
            top = Counter(letters).most_common(1)[0][0]
            chosen = answered[letters.index(top)]
            base.update(prediction=chosen['prediction'], correct=chosen.get('correct'),
                        aggregation=f'majority {dict(Counter(letters))}')
        else:
            try:
                k, groups = pick_open(samples[0]['question'], [r['prediction'] for r in answered], a.route)
                chosen = answered[k - 1]
                base.update(prediction=chosen['prediction'], correct=chosen.get('correct'),
                            aggregation=f'picked sample {chosen.get("sample", k)}; groups {groups}')
            except Exception as e:
                chosen = answered[0]
                base.update(prediction=chosen['prediction'], correct=chosen.get('correct'),
                            aggregation=f'aggregation failed ({type(e).__name__}); first answered sample')
        out.append(base)
        print(f"q{idx}: {base['aggregation']}", flush=True)
    path = a.run_dir / 'predictions_agg.jsonl'
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out))
    print(f'{len(out)} questions -> {path}')


if __name__ == '__main__':
    main()
