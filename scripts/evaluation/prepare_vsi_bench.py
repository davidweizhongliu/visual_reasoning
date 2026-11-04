"""Download VSI-Bench (nyu-visionx/VSI-Bench) and write datasets/vsi_bench/vstat_qa_clean.json in the evaluator's format.

Uses the authors' debiased set (questions answerable without the video removed): test.jsonl minus pruned_ids.txt,
2,362 questions in the order of test_debiased.parquet. Grouped by question type in a fixed order, so question numbers
match on every machine. Multiple choice: options as (A)..(D), gold a letter. Numeric: the number (scored exactly and by
closeness, MRA).

Licence: question annotations Apache-2.0; the videos are re-hosted from ScanNet, ScanNet++ and ARKitScenes, which have
their own terms (non-commercial research use was approved for this project).

  python scripts/evaluation/prepare_vsi_bench.py            # download (~5.7 GB), extract, convert
  python scripts/evaluation/prepare_vsi_bench.py --sample   # print the pre-registered 100-question --index list
"""
import argparse
import json
from pathlib import Path
import zipfile

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'datasets/vsi_bench'
ORDER = ['object_counting', 'object_size_estimation', 'room_size_estimation', 'object_abs_distance', 'object_rel_distance',
         'object_rel_direction_easy', 'object_rel_direction_medium', 'object_rel_direction_hard', 'route_planning',
         'obj_appearance_order']
# Pre-registered sample (seed 20261104, 10 per question type), fixed before any results.
SAMPLE = [6, 54, 59, 83, 95, 100, 128, 152, 162, 190, 255, 266, 289, 444, 481, 486, 529, 552, 569, 584,
          634, 646, 666, 678, 725, 745, 779, 781, 785, 804, 861, 913, 954, 968, 1059, 1062, 1086, 1154, 1199, 1225,
          1317, 1331, 1347, 1399, 1436, 1452, 1470, 1491, 1508, 1511, 1552, 1558, 1605, 1629, 1675, 1681, 1685, 1703,
          1722, 1733, 1773, 1776, 1783, 1785, 1788, 1792, 1793, 1794, 1803, 1813, 1816, 1843, 1854, 1873, 1882, 1883,
          1885, 1910, 1914, 1916, 1936, 1944, 1948, 1974, 1986, 1995, 2012, 2015, 2028, 2030, 2047, 2077, 2085, 2130,
          2177, 2204, 2233, 2235, 2319, 2358]


def download():
    from huggingface_hub import snapshot_download
    snapshot_download('nyu-visionx/VSI-Bench', repo_type='dataset', local_dir=str(OUT / 'hf'),
                      allow_patterns=['test.jsonl', 'pruned_ids.txt', 'README.md', '*.zip'])
    videos = OUT / 'videos'; videos.mkdir(parents=True, exist_ok=True)
    for z in sorted((OUT / 'hf').glob('*.zip')):
        with zipfile.ZipFile(z) as archive:
            for name in archive.namelist():
                target = (videos / name).resolve()
                if not target.is_relative_to(videos.resolve()):
                    raise ValueError(f'{z.name}: unsafe path {name}')
            archive.extractall(videos)


def convert():
    pruned = set((OUT / 'hf/pruned_ids.txt').read_text().split())
    rows = [json.loads(line) for line in open(OUT / 'hf/test.jsonl') if line.strip()]
    rows = [r for r in rows if str(r['id']) not in pruned]
    data = {qt: [] for qt in ORDER}
    for r in rows:
        item = dict(video_id=f"{r['dataset']}_{r['scene_name']}", video_path=f"videos/{r['dataset']}/{r['scene_name']}.mp4",
                    video_source='vsi_' + r['dataset'], source_task=r['question_type'], item_id=f"vsi_{r['id']}")
        if r['options']:
            letters = [o.split('.', 1)[0].strip() for o in r['options']]
            texts = [o.split('.', 1)[1].strip() for o in r['options']]
            assert letters == [chr(65 + i) for i in range(len(texts))], r['options']
            item.update(question=r['question'].strip() + '\n\n' + '\n'.join(f'({l}) {t}' for l, t in zip(letters, texts)),
                        answer_type='mcq', choices=texts, answer=r['ground_truth'], answer_index=letters.index(r['ground_truth']))
        else:
            value = float(r['ground_truth'])
            item.update(question=r['question'].strip(), answer_type='numeric', answer=int(value) if value.is_integer() else value)
        data[r['question_type']].append(item)
    missing = [x['video_path'] for g in data.values() for x in g if not (OUT / x['video_path']).exists()]
    if missing:
        raise SystemExit(f'{len(missing)} videos missing, e.g. {missing[0]}')
    out = dict(dataset_name='VSI-Bench (debiased)', version='hf nyu-visionx/VSI-Bench test_debiased', video_root='.', data=data)
    (OUT / 'vstat_qa_clean.json').write_text(json.dumps(out, indent=1))
    print('questions', sum(len(v) for v in data.values()), {k: len(v) for k, v in data.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sample', action='store_true', help='print the pre-registered --index list and exit')
    parser.add_argument('--no-download', action='store_true', help='convert files already in datasets/vsi_bench/hf')
    args = parser.parse_args()
    if args.sample:
        print(' '.join(f'--index {i}' for i in SAMPLE)); return
    if not args.no_download:
        download()
    convert()


if __name__ == '__main__':
    main()
