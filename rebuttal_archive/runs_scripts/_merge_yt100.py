"""Merge VSTAT YouTube questions into one 100-question run per arm: the 14 YouTube questions of vstat_mcq50 (from the
vstat50 runs) plus the 86 of vstat_youtube86. Traces and workspaces are hard-linked (no copies); the source runs stay.
Files inside the traces still name their original run folder.
  python _merge_yt100.py
"""
import json
import os
import subprocess
from pathlib import Path

RUNS = Path(__file__).resolve().parent
REPO = RUNS.parent
ARMS = {'vstat_yt100_bare_01': ('vstat50_bare_01', 'vstat_yt86_bare_01'),
        'vstat_yt100_vtools_v05_01': ('vstat50_vtools_v05_01', 'vstat_yt86_vtools_v05_01')}

qs = [q for v in json.load(open(REPO / 'datasets/vstat/vstat_qa_clean.json'))['data'].values() for q in v]
s50 = json.load(open(REPO / 'scripts/evaluation/frozen_samples/vstat_mcq50.json'))
s86 = json.load(open(REPO / 'scripts/evaluation/frozen_samples/vstat_youtube86.json'))
yt14 = [i for i in s50['indices'] if qs[i - 1]['video_source'] == 'youtube']
assert len(yt14) == 14 and not set(yt14) & set(s86['indices'])
from_run = {**{i: 0 for i in yt14}, **{i: 1 for i in s86['indices']}}
picked = sorted(from_run)
assert len(picked) == 100

sample = dict(name='vstat_youtube100', indices=picked,
              rule='the 14 YouTube questions of vstat_mcq50 (seed 20261106) plus the 86 of vstat_youtube86 (seed 20261112); '
                   'see those two files for how each part was drawn',
              parts=dict(vstat_mcq50_youtube=yt14, vstat_youtube86=s86['indices']),
              dataset_sha256=s86['dataset_sha256'], hf_revision=s86['hf_revision'])
(REPO / 'scripts/evaluation/frozen_samples/vstat_youtube100.json').write_text(json.dumps(sample, indent=1) + '\n')

for new, sources in ARMS.items():
    out = RUNS / new
    assert not out.exists(), f'{out} exists'
    (out / 'traces').mkdir(parents=True)
    (out / 'work').mkdir()
    rows = {}
    for k, src in enumerate(sources):
        for line in (RUNS / src / 'predictions.jsonl').read_text().splitlines():
            r = json.loads(line)
            i = int(r['index'])
            if from_run.get(i) == k and i not in rows:
                r['trace'] = str(out / 'traces' / f'q{i:04d}')
                r['merged_from'] = src
                rows[i] = r
                for sub in ('traces', 'work'):
                    s = RUNS / src / sub / f'q{i:04d}'
                    if s.exists():
                        subprocess.run(['cp', '-al', str(s), str(out / sub / s.name)], check=True)
        for f in (RUNS / src).glob('vt_server_gpu*.log'):
            os.link(f, out / f'{src}.{f.name}')
    assert sorted(rows) == picked, (new, len(rows))
    with open(out / 'predictions.jsonl', 'w') as f:
        for i in picked:
            f.write(json.dumps(rows[i]) + '\n')
    cfg = [json.load(open(RUNS / s / 'run.json')) for s in sources]
    run = {k: v for k, v in cfg[1].items() if k != 'picked'}
    run.update(picked=picked, merged_from={s: dict(questions=[i for i in picked if from_run[i] == k],
                                                   code=c.get('code')) for k, (s, c) in enumerate(zip(sources, cfg))},
               sample='scripts/evaluation/frozen_samples/vstat_youtube100.json')
    (out / 'run.json').write_text(json.dumps(run, indent=1) + '\n')
    with open(RUNS / f'{new}.log', 'w') as log:
        for s in sources:
            log.write(f'===== from {s}.log (that run; in the merged run only its questions in vstat_youtube100 count) =====\n')
            log.write((RUNS / f'{s}.log').read_text())
    print(new, len(rows), 'questions')
