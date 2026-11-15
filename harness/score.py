"""Score a run two ways: the runner's count, and the one-hour rule.

The one-hour rule counts an answer as wrong when the question took longer than 3600 s in total (the first turn ends
under the limit, then the check turn runs over). Our reported Video-Index numbers use the one-hour rule.

Numeric (free-response) questions are also scored with VSTAT's official metric, copied from the authors' evaluation code
(github.com/vision-x-nyu/vstat, lmms_eval/tasks/vstat/utils.py): the last integer in the answer is compared with the gold
by mean relative accuracy (MRA) over np.linspace(0.5, 0.95, 11); a gold of 0 needs an exact 0; no integer scores 0.
The overall VSTAT score averages per question: MCQ 0/1, numeric MRA. Under the one-hour rule a late answer scores 0.

  .venv/bin/python score.py ../runs/vi144_vtools_v05
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

LIMIT_S = 3600

# ---- VSTAT official numeric scoring (verbatim from vision-x-nyu/vstat lmms_eval/tasks/vstat/utils.py) ----
INTEGER_PATTERN = re.compile(r"-?\d+")


def _extract_last_integer(text):
    matches = [int(m) for m in INTEGER_PATTERN.findall(str(text))]
    return matches[-1] if matches else None


def abs_dist_norm(pred, target):
    if target == 0:
        return 0.0 if pred == target else float("inf")
    return abs(pred - target) / abs(target)


def mean_relative_accuracy(pred, target, start, end, interval):
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()


def _numeric_mra(parsed_prediction, target_value):
    if parsed_prediction is None:
        return 0.0
    try:
        return float(mean_relative_accuracy(parsed_prediction, target_value, 0.5, 0.95, 0.05))
    except (OverflowError, TypeError, ValueError, ZeroDivisionError):
        return 0.0
# ---- end of VSTAT code ----


def numeric_scores(rows):
    """Per-question VSTAT score for numeric rows: MRA of the last integer in the answer (0 if late or no answer)."""
    out = {}
    for i, r in rows.items():
        if r.get('answer_type') != 'numeric':
            continue
        late = (r.get('wall_seconds') or 0) > LIMIT_S
        pred = None if late else _extract_last_integer(r.get('prediction') or '')
        out[i] = (_numeric_mra(pred, int(str(r['answer']).strip())), pred is not None and pred == int(str(r['answer'])))
    return out


def main(run):
    rows = {}
    for line in (Path(run) / 'predictions.jsonl').read_text().splitlines():
        r = json.loads(line)
        i = int(r['index'])
        # first row per question, as the runner reports; a row that errored (the runner retries those on resume) is
        # replaced by a later row that did not
        if i not in rows or (rows[i].get('error') and not r.get('error')):
            rows[i] = r
    num = numeric_scores(rows)
    mcq = {i: r for i, r in rows.items() if i not in num}
    print(f'{Path(run).name}: {len(rows)} questions answered')
    if mcq:
        right = [r for r in mcq.values() if r.get('correct')]
        late = sorted(r['index'] for r in right if (r.get('wall_seconds') or 0) > LIMIT_S)
        by_bench = collections.defaultdict(lambda: [0, 0])
        for r in mcq.values():
            b = by_bench[r.get('source_task', '?')]
            b[1] += 1
            b[0] += bool(r.get('correct')) and (r.get('wall_seconds') or 0) <= LIMIT_S
        label = '' if not num else ' (multiple choice)'
        print(f'  one-hour rule{label}:  {len(right) - len(late)}/{len(mcq)}')
        print(f'  runner count{label}:   {len(right)}/{len(mcq)}' + (f'  (right but over {LIMIT_S} s: {late})' if late else ''))
        for name, (k, n) in sorted(by_bench.items(), key=lambda x: -x[1][1]):
            print(f'    {name:24s} {k}/{n}')
    if num:
        by_task = collections.defaultdict(list)
        for i, (s, _) in num.items():
            by_task[rows[i].get('source_task', '?')].append(s)
        print(f'  numeric, VSTAT MRA (one-hour rule): {sum(s for s, _ in num.values()) / len(num):.3f} over {len(num)}'
              f'  (exact {sum(e for _, e in num.values())}/{len(num)})')
        for name, v in sorted(by_task.items(), key=lambda x: -len(x[1])):
            print(f'    {name:24s} MRA {sum(v) / len(v):.3f} ({len(v)})')
    if mcq and num:
        total = sum(float(bool(r.get('correct')) and (r.get('wall_seconds') or 0) <= LIMIT_S) for r in mcq.values())
        total += sum(s for s, _ in num.values())
        print(f'  VSTAT overall (MCQ accuracy and numeric MRA, averaged per question): {total / len(rows):.3f}')


if __name__ == '__main__':
    main(sys.argv[1])
