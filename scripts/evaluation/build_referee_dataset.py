"""Build a 'referee' copy of a dataset from several finished runs (no grading signal is used).

For every question on which the runs gave different answers, the question text is extended with each DISTINCT answer
once (duplicates merged, so the majority is not visible), in a per-question shuffled order, together with the stated
evidence of one run that gave it. A fresh agent then answers the extended question from the video: it is told to find
the claims the answers disagree on and look at those moments itself, not to pick by majority or by confidence.
Questions on which all runs agree are left unchanged and are not selected (the referee runs only on disagreements).

Motivation (2026-11-09, Video-Index, DeepSeek): bare run 1 32/145, bare run 2 34/145, v5 31/145, majority vote of the
three 29-30/145 (wrong answers agree with each other), but at least one run was right on 54/145.

Usage:
  python3 scripts/evaluation/build_referee_dataset.py --dataset datasets/video_index_v1_1 \
      --run PRED1.jsonl --run PRED2.jsonl --run PRED3.jsonl --out datasets/video_index_v1_1_referee3
Writes <out>/vstat_qa_clean.json (all rows, same order and indices), links <out>/videos to the source videos, and
<out>/referee_indices.txt (1-based indices of the disagreement questions). The output lives under datasets/, which the
agent sandbox hides, so agents never see the other runs' files or the gold answers.
"""
import argparse
import json
import random
import re
from pathlib import Path

MAX_EVIDENCE = 1500

HEADER = """
Several independent analyses of this video were made before you. They did not agree. Each distinct answer is listed
once below with the evidence one analysis gave for it (the order is random and says nothing about how many analyses
gave each answer). Any or all of them may be wrong, including in what they say they saw.

{analyses}

Your task: identify the specific observations on which these answers disagree (what is visible, when it happens, what
is said or written, the order of events). Then look at those moments in the video yourself, at full resolution and on
several consecutive frames, and decide from what you see. Do not choose an answer because it sounds more detailed or
confident. If the video supports an option none of them chose, give that option."""


def evidence(text):
    text = re.sub(r'(?im)^\s*ANSWER:.*$', '', str(text or '')).strip()
    text = re.sub(r'\s+', ' ', text)
    return text[:MAX_EVIDENCE] + (' ...' if len(text) > MAX_EVIDENCE else '')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--run', type=Path, action='append', required=True, help='agent_predictions*.jsonl of a finished run')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if len(args.run) < 2:
        raise SystemExit('Give at least two --run files')
    source = json.loads((args.dataset / 'vstat_qa_clean.json').read_text())
    runs = []
    for path in args.run:
        rows = {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            pred = str(r.get('prediction') or '').strip()
            if pred and pred.lower() != 'none':
                rows[int(r['index'])] = (pred, evidence(r.get('raw_response')))
        runs.append(rows)
    selected, index = [], 0
    for task, items in source['data'].items():
        for row in items:
            index += 1
            answers = [r[index] for r in runs if index in r]
            distinct = {}
            for pred, ev in answers:
                if pred not in distinct or len(ev) > len(distinct[pred]):
                    distinct[pred] = ev
            if len(answers) < 2 or len(distinct) < 2:
                continue
            order = sorted(distinct)
            random.Random(index).shuffle(order)
            analyses = '\n\n'.join(f'Analysis {chr(80 + k)}: answer {pred}. Evidence: {distinct[pred] or "(none given)"}'
                                   for k, pred in enumerate(order))
            row['question'] = row['question'].rstrip() + '\n' + HEADER.format(analyses=analyses)
            selected.append(index)
    args.out.mkdir(parents=True, exist_ok=True)
    source['dataset_name'] = str(source.get('dataset_name', '')) + ' (referee)'
    (args.out / 'vstat_qa_clean.json').write_text(json.dumps(source, indent=1) + '\n')
    link = args.out / 'videos'
    if not link.exists():
        link.symlink_to((args.dataset / 'videos').resolve())
    (args.out / 'referee_indices.txt').write_text(' '.join(map(str, selected)) + '\n')
    print(f'{len(selected)} disagreement questions extended; indices in {args.out / "referee_indices.txt"}')


if __name__ == '__main__':
    main()
