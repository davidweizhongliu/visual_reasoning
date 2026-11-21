"""Convert Video-Index v1.1 (items/test.jsonl) into the vstat_qa_clean.json layout the
evaluators read, so every runner and grader works on it unchanged.

  python scripts/evaluation/convert_video_index.py datasets/video_index_v1_1
  python scripts/evaluation/convert_video_index.py datasets/video_index_v1_1 --no-videos   (metadata only: for
      reproducing the paper's tables from the released runs, which needs index_map.json but no video)

Each item becomes an MCQ with its options inlined as "(A) ...", grouped by source benchmark
(source_task). Dataset indices (the --index numbering) follow items/test.jsonl order, which
keeps them stable across reconversions. Video-Index fields not used by the evaluators
(item_id, capability_group, fine_category, duration, audio) are kept on each entry.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
need_videos = "--no-videos" not in sys.argv[2:]
items = [json.loads(line) for line in (root / "items" / "test.jsonl").read_text().splitlines() if line.strip()]

data = {}
for item in items:
    if need_videos and not (root / item["video"]).is_file():
        sys.exit(f"missing video for {item['item_id']}: {item['video']}")
    letters = [chr(65 + i) for i in range(len(item["options"]))]
    if item["answer"] not in letters or letters.index(item["answer"]) != item["answer_idx"]:
        sys.exit(f"answer key inconsistent for {item['item_id']}")
    options = "\n".join(f"({letter}) {text}" for letter, text in zip(letters, item["options"]))
    data.setdefault(item["benchmark"], []).append(dict(
        video_id=item["item_id"],
        video_path=item["video"],
        video_source="video_index",
        source_task=item["benchmark"],
        question=f"{item['question']}\n\n{options}",
        answer_type="mcq",
        answer=item["answer"],
        choices=item["options"],
        answer_index=item["answer_idx"],
        item_id=item["item_id"],
        capability_group=item["capability_group"],
        fine_category=item["fine_category"],
        duration_s=item["duration_s"],
        has_audio=item["audio"] is not None,
    ))

# The evaluators number questions in file order over data.values(), so keep benchmarks in the
# order they first appear in items/test.jsonl; the index list printed below maps item_id -> index.
out = dict(dataset_name="Video-Index v1.1", version="1.1", video_root=".", data=data)
(root / "vstat_qa_clean.json").write_text(json.dumps(out, indent=1) + "\n")
order = [q["item_id"] for rows in data.values() for q in rows]
(root / "index_map.json").write_text(json.dumps({item_id: i for i, item_id in enumerate(order, 1)}, indent=1) + "\n")
print(f"wrote {len(order)} questions in {len(data)} benchmarks to {root / 'vstat_qa_clean.json'}")
