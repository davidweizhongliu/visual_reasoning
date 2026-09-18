"""Rename existing trace directories to the indexed scheme and sort a
predictions file into dataset order.

The original naming was `<video>__<md5(question)[:8]>`, which is unique but
unreadable on the full VSTAT tree: video_path's identifying component is the
directory (videos/youtube/basketball/0001_pt1.mp4), so the basename alone is a
bare "0001_pt1" recurring under dozens of tasks, and the hash suffix carries no
meaning to a reader. Rows also land in completion order, which under WORKERS>1
does not match anything.

This rewrites both to `<index>__<task>__<video>` and sorts the predictions file
by that index, so `ls` of the trace directory and the order of the JSONL agree
with each other and with the dataset.

  python grading/renumber_traces.py results/agent_predictions_astra_full.jsonl \
      --dataset /scratch/.../datasets/vstat

Idempotent: rows already carrying an `index` and directories already in the new
form are left alone. Pass --dry-run to preview.
"""

import argparse
import json
import os
import shutil
import sys

import yaml

EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    with open(os.path.join(EVAL_DIR, "config.yaml")) as f:
        config = yaml.safe_load(f)

    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--dataset", default=config["agent_dataset"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(os.path.join(args.dataset, "vstat_qa_clean.json")) as f:
        data = json.load(f)["data"]
    questions = [q for task in data.values() for q in task]
    # Same index the runner assigns: 1-based over every question in file order,
    # before any filtering, so it is stable regardless of which videos exist.
    index = {f"{q['video_path']}::{q['question']}": i
             for i, q in enumerate(questions, 1)}
    tasks = {f"{q['video_path']}::{q['question']}": q["source_task"]
             for q in questions}

    with open(args.predictions) as f:
        records = [json.loads(line) for line in f]

    renames, updated, missing = [], [], 0
    for record in records:
        k = record["key"]
        if k not in index:
            missing += 1
            continue
        idx = index[k]
        video = os.path.splitext(os.path.basename(record["video_path"]))[0]
        new_stem = f"{idx:04d}__{tasks[k]}__{video}"

        old_dir = os.path.dirname(record.get("trace_txt", ""))
        if old_dir and os.path.basename(old_dir) != new_stem:
            new_dir = os.path.join(os.path.dirname(old_dir), new_stem)
            renames.append((old_dir, new_dir))
            # Repoint every recorded path at the new directory.
            for field in ("trace_txt", "trace_jsonl", "trace_rollout"):
                if record.get(field):
                    record[field] = os.path.join(new_dir, os.path.basename(record[field]))
        record["index"] = idx
        updated.append(record)

    if missing:
        print(f"WARNING: {missing} rows had keys absent from the dataset "
              f"(wrong --dataset?); they were dropped from the output")

    print(f"{len(updated)} rows, {len(renames)} directories to rename")
    for old, new in renames[:3]:
        print(f"  {os.path.basename(old)}  ->  {os.path.basename(new)}")
    if len(renames) > 3:
        print(f"  ... and {len(renames) - 3} more")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    collisions = [n for _, n in renames if os.path.exists(n)]
    if collisions:
        raise SystemExit(f"refusing to run: {len(collisions)} target names already "
                         f"exist, e.g. {collisions[0]}")

    for old, new in renames:
        if os.path.isdir(old):
            os.rename(old, new)
        else:
            print(f"  note: {old} not on disk, path updated anyway")

    # Sorted by index so the file order matches `ls` of the traces. Written via
    # a temp file and moved into place, so an interrupted run cannot leave a
    # half-written predictions file.
    updated.sort(key=lambda r: r["index"])
    tmp = args.predictions + ".tmp"
    with open(tmp, "w") as f:
        for record in updated:
            f.write(json.dumps(record) + "\n")
    shutil.move(tmp, args.predictions)

    print(f"\nrenamed {len(renames)} directories")
    print(f"rewrote {args.predictions} sorted by index")
    print("re-run the graders to refresh the *_graded.jsonl / *_summary.txt files")


if __name__ == "__main__":
    main()
