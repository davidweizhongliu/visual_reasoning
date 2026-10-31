#!/usr/bin/env bash
# Run optional-tracking evaluation on every locally available question in
# datasets/fable_test_data. WASB artifacts are video-specific and are not staged.
#
#   DRY_RUN=1 bash scripts/evaluation/run_deepseek_fable_all_optional_tracking.sh
#   bash scripts/evaluation/run_deepseek_fable_all_optional_tracking.sh
#
# Optional overrides: WORKERS, LIMIT, TIMEOUT, TAG, RESULTS_SUBDIR, PYTHON_BIN,
# VR_LOGIC_REVIEW, VR_EVIDENCE_MAX_REPAIRS, VR_SAM3_QUEUE_MODE,
# VR_D4RT_QUEUE_MODE, and wait budgets.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
python_bin="${PYTHON_BIN:-python}"

export DATASET="${DATASET:-$repo_root/datasets/fable_test_data}"
export VIDEO=""
export QGREP=""
export LIMIT="${LIMIT:-0}"
export WORKERS="${WORKERS:-3}"
export VR_LOGIC_REVIEW="${VR_LOGIC_REVIEW:-shadow}"
export VR_EVIDENCE_MAX_REPAIRS="${VR_EVIDENCE_MAX_REPAIRS:-0}"
export RESULTS_SUBDIR="${RESULTS_SUBDIR:-fable_all_optional_tracking}"
export TAG="${TAG:-fable_all_optional_tracking_$(date +%Y%m%d_%H%M%S)_$$}"

# Supplemental WASB files are bound to one source video. A full-dataset run must
# not inherit those variables from a previous volleyball evaluation shell.
unset DEEPSEEK_WASB_SOURCE_VIDEO DEEPSEEK_WASB_CSV DEEPSEEK_WASB_VIDEO

manifest="$DATASET/vstat_qa_clean.json"
if [[ ! -f "$manifest" ]]; then
    printf 'Dataset manifest not found: %s\n' "$manifest" >&2
    exit 1
fi

# The common launcher treats an empty TASKS value as its one-video smoke-test
# mode. Pass every manifest category explicitly to retain full-dataset scope.
export TASKS="$($python_bin - "$manifest" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    dataset = json.load(stream)
print(','.join(dataset['data']))
PY
)"

selection="$($python_bin - "$DATASET" "$LIMIT" <<'PY'
import json
import os
import sys

dataset_root, raw_limit = sys.argv[1:]
with open(os.path.join(dataset_root, "vstat_qa_clean.json")) as stream:
    dataset = json.load(stream)
indices = {int(i) for i in os.environ.get("INDICES", "").split(",") if i.strip()}
questions = [q for i, q in enumerate((q for rows in dataset["data"].values() for q in rows), 1)
             if os.path.isfile(os.path.join(dataset_root, q["video_path"]))
             and (not indices or i in indices)]
limit = int(raw_limit)
selected = questions[:limit] if limit else questions
videos = list(dict.fromkeys(q["video_path"] for q in selected))
tasks = {q["source_task"] for q in selected}
print(f"{len(selected)} questions, {len(videos)} unique videos, {len(tasks)} task categories")
print(f"dataset: {dataset_root}")
PY
)"

printf '%s\n' "$selection"
printf 'Task categories: %s\n' "$TASKS"
printf 'Indices: %s\n' "${INDICES:-all}"
printf 'Results folder: %s/results/%s\n' "$script_dir" "$RESULTS_SUBDIR"
printf 'Tag: %s; workers: %s; limit: %s; logic review: %s; automatic follow-ups: %s\n' \
    "$TAG" "$WORKERS" "$LIMIT" "$VR_LOGIC_REVIEW" "$VR_EVIDENCE_MAX_REPAIRS"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

exec bash "$script_dir/run_deepseek_optional_tracking.sh"
