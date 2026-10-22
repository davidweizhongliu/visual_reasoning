#!/usr/bin/env bash
# Run the D4RT-enabled DeepSeek agent on all locally available questions in the
# selected sports categories.
#
#   bash scripts/evaluation/run_deepseek_sports.sh
#   DRY_RUN=1 bash scripts/evaluation/run_deepseek_sports.sh
#
# Optional overrides: RESULTS_SUBDIR, TAG, WORKERS, LIMIT, TIMEOUT, PYTHON_BIN,
# VR_SAM3_QUEUE_MODE, VR_D4RT_QUEUE_MODE, and the normal DeepSeek launch knobs.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
python_bin="${PYTHON_BIN:-python}"

export TASKS="basketball,boxing,hockey,horse_racing,soccer,table_tennis,tennis,volleyball"
export VIDEO=""
export LIMIT="${LIMIT:-0}"
export WORKERS="${WORKERS:-3}"
export RESULTS_SUBDIR="${RESULTS_SUBDIR:-sports}"
export TAG="${TAG:-d4rt_sports_$(date +%Y%m%d_%H%M%S)_$$}"

selection="$($python_bin - "$repo_root" "$TASKS" <<'PY'
import json
import os
import sys
import yaml

repo, raw_tasks = sys.argv[1:]
eval_dir = os.path.join(repo, "scripts", "evaluation")
with open(os.path.join(eval_dir, "config.yaml")) as stream:
    config = yaml.safe_load(stream)
dataset_root = os.environ.get("DATASET", config["agent_dataset"])
with open(os.path.join(dataset_root, "vstat_qa_clean.json")) as stream:
    dataset = json.load(stream)
tasks = set(raw_tasks.split(","))
selected = [q for rows in dataset["data"].values() for q in rows
            if q["source_task"] in tasks
            and os.path.exists(os.path.join(dataset_root, q["video_path"]))]
seen = set()
videos = []
for question in selected:
    if question["video_path"] not in seen:
        seen.add(question["video_path"])
        videos.append(question["video_path"])
print(f"{len(tasks)} categories, {len(selected)} questions, {len(videos)} unique videos")
for video in videos:
    print(f"  {video}")
PY
)"

printf 'Sports categories: %s\n' "$TASKS"
printf '%s\n' "$selection"
printf 'Results folder: %s/results/%s\n' "$script_dir" "$RESULTS_SUBDIR"
printf 'Tag: %s; workers: %s; limit: %s\n' "$TAG" "$WORKERS" "$LIMIT"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

exec bash "${DEEPSEEK_EVAL_LAUNCHER:-$script_dir/run_deepseek_d4rt.sh}"
