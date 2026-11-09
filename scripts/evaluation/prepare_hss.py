"""HSS (Humanity's Sixth Sense, Scale AI; huggingface.co/datasets/ScaleAI/HSS, MIT) video items for our evaluators.

Only the 234 video tasks are used (the harness is video-only). Each becomes one open-ended question
(answer_type "open"); `answer` is the reference answer and `rubric_criteria` the judge's checklist
(grading/grade_hss.py). Both, and the evidence window, stay inside datasets/, which every agent sandbox hides.
Rows are grouped by subdomain; within one, by task_id (fixed one-based indices).

  python3 scripts/evaluation/prepare_hss.py      # expects datasets/hss/hf from the pinned snapshot
"""
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'datasets/hss'
HF_REVISION = '9add42c59783cdd0d5b871473374e59f05f2b3cb'


def main():
    tasks = [json.loads(line) for line in (OUT / 'hf/data/test.jsonl').read_text().splitlines() if line.strip()]
    data = defaultdict(list)
    for t in sorted((t for t in tasks if t['media_type'] == 'video'), key=lambda t: (t['subdomain'], t['task_id'])):
        video = Path('hf') / t['media_path']
        if not (OUT / video).is_file():
            raise FileNotFoundError(OUT / video)
        data[t['subdomain']].append(dict(
            video_path=str(video), question=t['prompt'], answer=t['golden_response'], answer_type='open', choices=[],
            source_task=t['subdomain'], domain=t['domain'], video_source='hss', video_id=t['task_id'],
            task_id=t['task_id'], rubric_criteria=t['rubric_criteria'],
            evidence_start_sec=t.get('evidence_start_sec'), evidence_end_sec=t.get('evidence_end_sec')))
    out = dict(dataset_name='HSS', version=HF_REVISION, data=dict(sorted(data.items())))
    (OUT / 'vstat_qa_clean.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    flat = [r for rows in out['data'].values() for r in rows]
    print(len(flat), 'video questions;', dict(Counter(r['source_task'] for r in flat)))


if __name__ == '__main__':
    main()
