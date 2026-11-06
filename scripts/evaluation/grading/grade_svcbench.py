"""SVCBench's own metrics for our predictions (the official eval/compute_metrics.py definitions, applied per question):
  GPA  Gaussian precision accuracy per query point: exp(-(p-g)^2 / (2 sigma^2)), sigma = 0.05 * max(g, 1)
  MoC  monotonicity consistency (O2-Unique, E1-*, E2-*): first-violation position / (n-1), 1 if never decreasing
  UDA  update direction accuracy (all but O1-Delta, O2-Gain): share of consecutive steps whose direction matches
A missing or unparseable prediction counts as 0. Also reports exact-match accuracy per point.

  grade_svcbench.py <predictions.jsonl> [--dataset datasets/svcbench]
writes <predictions>_svcbench_summary.txt next to the predictions."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
MOC = {'O2-Unique', 'E1-Action', 'E1-Transit', 'E2-Periodic', 'E2-Episode'}
UDA = {'O1-Snap', 'O2-Unique', 'E1-Action', 'E1-Transit', 'E2-Periodic', 'E2-Episode'}


def number(text):
    found = re.findall(r'-?\d+(?:\.\d+)?', str(text or ''))
    return round(float(found[-1])) if found else 0


def sign(x):
    return (x > 0) - (x < 0)


def gpa(p, g):
    sigma = 0.05 * max(g, 1)
    return math.exp(-(p - g) ** 2 / (2 * sigma ** 2))


def moc(preds):
    for i in range(len(preds) - 1):
        if preds[i + 1] < preds[i]:
            return i / (len(preds) - 1)
    return 1.0


def uda(preds, gts):
    return sum(sign(preds[i + 1] - preds[i]) == sign(gts[i + 1] - gts[i]) for i in range(len(preds) - 1)) / (len(preds) - 1)


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions', type=Path)
    p.add_argument('--dataset', type=Path, default=ROOT / 'datasets/svcbench')
    a = p.parse_args()
    rows = [q for group in json.loads((a.dataset / 'vstat_qa_clean.json').read_text())['data'].values() for q in group]
    preds = {}
    for line in a.predictions.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            preds[r['index']] = number(r.get('prediction'))
    questions = defaultdict(list)
    for index in sorted(preds):
        q = rows[index - 1]
        questions[(q['source_task'], q['svc_question_id'])].append((q['query_index'], preds[index], q['answer']))
    per = defaultdict(lambda: dict(gpa=[], exact=[], moc=[], uda=[]))
    for (subtype, _), points in questions.items():
        points.sort()
        ps, gs = [p for _, p, _ in points], [g for _, _, g in points]
        for bucket in (per[subtype], per['ALL']):
            bucket['gpa'] += [gpa(x, y) for x, y in zip(ps, gs)]
            bucket['exact'] += [x == y for x, y in zip(ps, gs)]
            if len(ps) > 1 and subtype in MOC:
                bucket['moc'].append(moc(ps))
            if len(ps) > 1 and subtype in UDA:
                bucket['uda'].append(uda(ps, gs))
    fmt = lambda v: '   -  ' if v is None else f'{100 * v:5.1f}%'
    lines = [f'SVCBench metrics: {len(preds)} query points, {len(questions)} questions',
             f"{'subtype':12s} {'points':>6s}  {'GPA':>6s}  {'exact':>6s}  {'MoC':>6s}  {'UDA':>6s}"]
    for name in [s for s in ('O1-Snap', 'O1-Delta', 'O2-Unique', 'O2-Gain', 'E1-Action', 'E1-Transit', 'E2-Periodic',
                             'E2-Episode') if s in per] + ['ALL']:
        b = per[name]
        lines.append(f"{name:12s} {len(b['gpa']):6d}  {fmt(mean(b['gpa']))}  {fmt(mean(b['exact']))}  "
                     f"{fmt(mean(b['moc']))}  {fmt(mean(b['uda']))}")
    text = '\n'.join(lines)
    print(text)
    out = a.predictions.with_name(a.predictions.stem + '_svcbench_summary.txt')
    out.write_text(text + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
