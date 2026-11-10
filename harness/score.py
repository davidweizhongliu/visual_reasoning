"""Score a multiple-choice run (Video-Index) two ways: the runner's count, and the one-hour rule.

The one-hour rule counts an answer as wrong when the question took longer than 3600 s in total (the first turn ends
under the limit, then the check turn runs over). Our reported Video-Index numbers use the one-hour rule.

  .venv/bin/python score.py ../runs/vi144_vtools_v05
"""
import collections
import json
import sys
from pathlib import Path

LIMIT_S = 3600


def main(run):
    rows = {}
    for line in (Path(run) / 'predictions.jsonl').read_text().splitlines():
        r = json.loads(line)
        rows.setdefault(int(r['index']), r)            # first row per question, as the runner reports
    right = [r for r in rows.values() if r.get('correct')]
    late = sorted(r['index'] for r in right if (r.get('wall_seconds') or 0) > LIMIT_S)
    by_bench = collections.defaultdict(lambda: [0, 0])
    for r in rows.values():
        b = by_bench[r.get('source_task', '?')]
        b[1] += 1
        b[0] += bool(r.get('correct')) and (r.get('wall_seconds') or 0) <= LIMIT_S
    print(f'{Path(run).name}: {len(rows)} questions answered')
    print(f'  one-hour rule:  {len(right) - len(late)}/{len(rows)}')
    print(f'  runner count:   {len(right)}/{len(rows)}' + (f'  (right but over {LIMIT_S} s: {late})' if late else ''))
    for name, (k, n) in sorted(by_bench.items(), key=lambda x: -x[1][1]):
        print(f'    {name:24s} {k}/{n}')


if __name__ == '__main__':
    main(sys.argv[1])
