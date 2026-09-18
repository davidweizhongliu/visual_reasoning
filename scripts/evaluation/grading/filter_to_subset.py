"""Restrict an older predictions file to the fable_test_data subset, rewriting
its identifiers into the subset's key space.

Needed because the LLaVA sweeps ran against the full VSTAT tree, where
video_path looks like `videos/youtube/carousel/0003_pt2.mp4`, while
fable_test_data holds the same clips flattened and hyphenated as
`carousel-0003-pt2.mp4`. The agent runs need none of this -- they read
fable_test_data's own vstat_qa_clean.json, so their records are already in
subset space. This script exists purely to drag the pre-subset files forward so
all three can be compared question-by-question.

Both `video_path` AND `key` are rewritten. Rewriting only one leaves a file that
looks fine but cannot be joined, since `key` is what every other script here
matches on.

  python grading/filter_to_subset.py results/vstat_llava_ov2_predictions_all.jsonl
"""

import json
import os
import sys

import yaml

# config.yaml sits in the evaluation/ dir, one level up from grading/, so
# this resolves from any working directory.
EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(EVAL_DIR, "config.yaml")) as f:
    config = yaml.safe_load(f)

with open(os.path.join(config["agent_dataset"], "vstat_qa_clean.json")) as f:
    subset = json.load(f)

# question text -> the flat filename(s) it belongs to. Question text is unique
# across the 77 subset questions, but keep it a set so a future subset with a
# repeated question doesn't silently mismatch.
questions = {}
for task in subset["data"].values():
    for q in task:
        questions.setdefault(q["question"], set()).add(q["video_path"])
TOTAL = sum(len(t) for t in subset["data"].values())


def candidate_names(video_path, source_task):
    """The subset was named from the video's folder, except where several tasks
    share one folder (cup_stacking_*, packing_order_*), in which case the task
    name was used. Try both."""
    stem = os.path.splitext(os.path.basename(video_path))[0].replace("_", "-")
    folder = os.path.basename(os.path.dirname(video_path)).replace("_", "-")
    return {f"{folder}-{stem}.mp4", f"{source_task.replace('_', '-')}-{stem}.mp4"}


def convert(src):
    kept, skipped = [], 0
    with open(src) as f:
        for line in f:
            record = json.loads(line)
            # These files carry no `question` field; the text lives in `key`
            # as "<video_path>::<question>".
            original_path, _, question = record["key"].partition("::")
            match = questions.get(question, set()) & candidate_names(
                original_path, record["source_task"]
            )
            if not match:
                skipped += 1
                continue
            flat = next(iter(match))
            record["video_path"] = flat
            record["key"] = f"{flat}::{question}"
            kept.append(record)

    out = src.replace(".jsonl", "_fable_subset.jsonl")
    with open(out, "w") as f:
        for record in kept:
            f.write(json.dumps(record) + "\n")

    missing = TOTAL - len(kept)
    print(f"{os.path.basename(src)}: kept {len(kept)}/{TOTAL} subset questions"
          f" ({skipped} rows outside the subset dropped)")
    if missing:
        # Usually a question whose original run failed, not a matching bug --
        # worth printing so the two are never confused.
        print(f"  NOTE: {missing} subset questions absent from this file")
    print(f"  wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for path in sys.argv[1:]:
        convert(path)
