"""Convert VLM4D (shijiezhou/VLM4D: QA/real_mc.json, QA/synthetic_mc.json) into the vstat_qa_clean.json layout the
runner reads.

  python scripts/evaluation/convert_vlm4d.py datasets/vlm4d

Expects the Hugging Face snapshot in DATA_DIR/hf. Each item becomes an MCQ with its options inlined as "(A) ...". The
answer is given as option text in VLM4D; it is mapped to its letter and must match exactly one option. Questions are
grouped by source (real/davis, real/ego4d, real/youtube-vos, synthetic), real before synthetic, each in file order,
which fixes the --index numbering; index_map.json maps each VLM4D id to its index.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
hf = root / 'hf'
PREFIX = 'https://huggingface.co/datasets/shijiezhou/VLM4D/resolve/main/'

data = {}
for part in ('real', 'synthetic'):
    for item in json.load(open(hf / 'QA' / f'{part}_mc.json')):
        rel = item['video'].removeprefix(PREFIX)
        if not (hf / rel).is_file():
            sys.exit(f'missing video for {part} {item["id"]}: {rel}')
        letters = sorted(item['choices'])
        hits = [k for k in letters if str(item['choices'][k]).strip() == str(item['answer']).strip()]
        if len(hits) != 1:      # real validation_633 lists the same option twice, so its key is ambiguous
            print(f'skipped {part} {item["id"]}: its answer matches {len(hits)} options')
            continue
        source = f'real/{rel.split("/")[1]}' if part == 'real' else 'synthetic'
        options = '\n'.join(f'({k}) {item["choices"][k]}' for k in letters)
        data.setdefault(source, []).append(dict(
            video_id=f'{part}_{item["id"]}',
            video_path=f'hf/{rel}',
            video_source='vlm4d',
            source_task=source,
            question=f'{item["question"]}\n\n{options}',
            answer_type='mcq',
            answer=hits[0],
            choices=[item['choices'][k] for k in letters],
            answer_index=letters.index(hits[0]),
            item_id=f'{part}_{item["id"]}',
        ))

out = dict(dataset_name='VLM4D', version='9562dc8', video_root='.', data=data)
(root / 'vstat_qa_clean.json').write_text(json.dumps(out, indent=1) + '\n')
order = [q['item_id'] for rows in data.values() for q in rows]
(root / 'index_map.json').write_text(json.dumps({i: n for n, i in enumerate(order, 1)}, indent=1) + '\n')
print(f'wrote {len(order)} questions to {root / "vstat_qa_clean.json"}: '
      + ', '.join(f'{k} {len(v)}' for k, v in data.items()))
