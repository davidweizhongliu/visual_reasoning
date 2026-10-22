#!/usr/bin/env bash
# Run the D4RT-enabled DeepSeek agent on every locally available question in
# task categories whose row in the baseline DeepSeek summary is exactly 0/N.
#
#   bash scripts/evaluation/run_deepseek_zero_categories.sh
#   DRY_RUN=1 bash scripts/evaluation/run_deepseek_zero_categories.sh
#
# Optional overrides: SUMMARY, RESULTS_SUBDIR, TAG, WORKERS, LIMIT, TIMEOUT, PYTHON_BIN,
# VR_SAM3_QUEUE_MODE, VR_D4RT_QUEUE_MODE, and the normal DeepSeek launch knobs.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
summary="${SUMMARY:-$script_dir/results/agent_predictions_deepseek_summary.txt}"
python_bin="${PYTHON_BIN:-python}"

if [[ ! -f "$summary" ]]; then
    echo "Summary file not found: $summary" >&2
    exit 1
fi

mapfile -t zero_tasks < <(
    awk '$2 ~ /^0\/[1-9][0-9]*$/ { print $1 }' "$summary"
)
if (( ${#zero_tasks[@]} == 0 )); then
    echo "No 0/N task rows found in $summary" >&2
    exit 1
fi

tasks_csv="$(IFS=,; echo "${zero_tasks[*]}")"
export TASKS="$tasks_csv"
export VIDEO=""
export LIMIT="${LIMIT:-0}"
export WORKERS="${WORKERS:-3}"
export RESULTS_SUBDIR="${RESULTS_SUBDIR:-zero_categories}"
export TAG="${TAG:-d4rt_zero_categories_$(date +%Y%m%d_%H%M%S)_$$}"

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

printf 'Summary: %s\n' "$summary"
printf 'Zero-accuracy categories: %s\n' "$TASKS"
printf '%s\n' "$selection"
printf 'Results folder: %s/results/%s\n' "$script_dir" "$RESULTS_SUBDIR"
printf 'Tag: %s; workers: %s; limit: %s\n' "$TAG" "$WORKERS" "$LIMIT"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

exec bash "$script_dir/run_deepseek_d4rt.sh"
