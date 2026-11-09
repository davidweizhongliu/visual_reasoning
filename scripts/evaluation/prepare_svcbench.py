"""SVCBench (ECCV 2026, streaming video counting) for our evaluators.

Sources, pinned: annotations from github.com/buaa-colalab/SVCBench (data/vcbench_data.jsonl, vcbench_eval.jsonl;
CC-BY-4.0) and clips from huggingface.co/datasets/buaaplay/SVCBench (chunked_videos/<q_id>.mp4: the source video from
0 s to the query time, one clip per query point). Source videos keep their own licences (research use).

Every query point becomes one numeric question on its clip, asked as the official evaluation asks it ("The video clip
ends at the exact moment being asked about. <question>"); the answer is that point's count. The streaming metrics
(GPA, MoC, UDA: grading/grade_svcbench.py) read a question's points in order, so the sample is drawn as WHOLE
questions: N per subcategory, seeded. Only the sampled clips are downloaded.

  python3 scripts/evaluation/prepare_svcbench.py            # annotations + dataset file + sample + its clips
  python3 scripts/evaluation/prepare_svcbench.py --sample   # print the frozen --index arguments
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'datasets/svcbench'
GITHUB_COMMIT = 'a171e1d8974d68211ed9166c56054cff72918a75'
HF_REPO, HF_REVISION = 'buaaplay/SVCBench', '4c9bd87ef3b0f269ca8b4503c081f5f38bc1fc9a'
SEED, PER_SUBTYPE = 20261106, 5
PREFIX = 'The video clip ends at the exact moment being asked about. '
SUBTYPES = ('O1-Snap', 'O1-Delta', 'O2-Unique', 'O2-Gain', 'E1-Action', 'E1-Transit', 'E2-Periodic', 'E2-Episode')


def annotations():
    folder = OUT / 'annotations'
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('vcbench_data.jsonl', 'vcbench_eval.jsonl'):
        path = folder / name
        if not path.exists():
            url = f'https://raw.githubusercontent.com/buaa-colalab/SVCBench/{GITHUB_COMMIT}/data/{name}'
            path.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    load = lambda name: [json.loads(line) for line in (folder / name).read_text().splitlines() if line.strip()]
    return load('vcbench_data.jsonl'), load('vcbench_eval.jsonl')


def rows(points):
    """Evaluator rows, grouped by subcategory; within one, by question then query order (fixed one-based indices)."""
    data = defaultdict(list)
    for p in sorted(points, key=lambda p: (p['id'], p['query_index'])):
        data[p['counting_subtype']].append(dict(
            video_path=f"chunked_videos/{p['q_id']}.mp4", question=PREFIX + p['question'], answer=int(p['count']),
            answer_type='numeric', choices=[], source_task=p['counting_subtype'],
            video_source='svcbench_' + p['source_dataset'], video_id=p['q_id'], q_id=p['q_id'],
            svc_question_id=p['id'], query_index=p['query_index'], query_time=p['query_time']))
    return {s: data[s] for s in SUBTYPES}


def write_frozen(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'{path} differs from what would be written; use a new folder for a new protocol')
    path.write_text(json.dumps(value, indent=1) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample', action='store_true', help='print the frozen --index arguments')
    p.add_argument('--no-download', action='store_true', help='do not download clips')
    a = p.parse_args()
    if a.sample:
        print(' '.join(f'--index {i}' for i in json.loads((OUT / 'sample.json').read_text())['indices']))
        return
    questions, points = annotations()
    data = rows(points)
    write_frozen(OUT / 'vstat_qa_clean.json', dict(dataset_name='SVCBench', version=HF_REVISION, data=data))
    flat = [r for group in data.values() for r in group]
    by_question = defaultdict(list)
    for index, r in enumerate(flat, 1):
        by_question[(r['source_task'], r['svc_question_id'])].append(index)
    rng = random.Random(SEED)
    chosen = []
    for subtype in SUBTYPES:
        ids = sorted(q for s, q in by_question if s == subtype)
        chosen += [(subtype, q) for q in sorted(rng.sample(ids, PER_SUBTYPE))]
    indices = sorted(i for key in chosen for i in by_question[key])
    sample = dict(seed=SEED, rule=f'{PER_SUBTYPE} whole questions per subcategory, all their query points',
                  github_commit=GITHUB_COMMIT, hf_revision=HF_REVISION,
                  dataset_sha256=hashlib.sha256((OUT / 'vstat_qa_clean.json').read_bytes()).hexdigest(),
                  questions=[dict(subtype=s, svc_question_id=q) for s, q in chosen], indices=indices,
                  points_by_subtype=dict(Counter(flat[i - 1]['source_task'] for i in indices)),
                  sources=dict(Counter(flat[i - 1]['video_source'] for i in indices)))
    write_frozen(OUT / 'sample.json', sample)
    (OUT / 'sample_args.txt').write_text(' '.join(f'--index {i}' for i in indices) + '\n')
    print(json.dumps({k: sample[k] for k in ('points_by_subtype', 'sources')}, indent=1), len(indices), 'query points')
    if not a.no_download:
        from huggingface_hub import hf_hub_download
        for i in indices:
            name = flat[i - 1]['video_path']
            if not (OUT / name).is_file():
                hf_hub_download(HF_REPO, name, repo_type='dataset', revision=HF_REVISION, local_dir=str(OUT))
        missing = [flat[i - 1]['video_path'] for i in indices if not (OUT / flat[i - 1]['video_path']).is_file()]
        print('clips missing:', missing or 'none')


if __name__ == '__main__':
    main()
