#!/usr/bin/env bash
# SHEET-PROTOCOL ARM (not a bare baseline): the bare agent plus the sheet procedure prompt
# (inference/sheet_protocol.txt), run by inference/agent_evaluation_protocol.py. Otherwise as
# run_deepseek_bare_sample.sh, which it leaves untouched.
# Original description: DeepSeek-flash in its own harness (dsh: bash,
# file and image tools, web search/fetch off via dsh_noweb.yml), the plain question prompt, and
# none of our video tools, research or external models. The same evaluator and profile as the
# original bare baseline (results/deepseek_results).
#
#   bash scripts/evaluation/run_deepseek_bare_sample.sh --dataset datasets/vstat --base vstat_mcq20b_bare_01 \
#     --index 451 --index 485 ...
# --protocol adds the sheet procedure prompt (an ablation arm, not a bare baseline).
#
# Everything goes in results/expanded/agent_traces/<base>/ (traces, predictions, strict and MRA
# grades). Rerunning the same command resumes. bash keeps network egress (dsh has no sandbox
# network policy), so audit the traces for answer lookups before using the score.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
python="$repo_root/tools/video_mcp_v2/.venv/bin/python"

base="" dataset="" workers=4 extra="$script_dir/inference/sheet_protocol.txt"
picked=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --dataset) dataset="$(cd -- "$2" && pwd)"; shift 2 ;;
    --index) picked+=("$2"); shift 2 ;;
    --workers) workers="$2"; shift 2 ;;
    # Ablation arm: the bare agent plus the sheet procedure prompt (inference/sheet_protocol.txt).
    # Not a bare baseline; use a distinct --base.
    --protocol) extra="$script_dir/inference/sheet_protocol.txt"; shift ;;
    --protocol-file) extra="$(cd -- "$(dirname -- "$2")" && pwd)/$(basename -- "$2")"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$base" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "--base TAG (a safe name) is required" >&2; exit 2; }
[[ -n "$dataset" && -f "$dataset/vstat_qa_clean.json" ]] || { echo "--dataset DIR with vstat_qa_clean.json is required" >&2; exit 2; }
(( ${#picked[@]} )) || { echo "Give one or more --index" >&2; exit 2; }
[[ -n "${DEEPSEEK_API_KEY:-}" ]] || { echo "Export DEEPSEEK_API_KEY first" >&2; exit 2; }

export PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH"
unset VIDEO TASKS QGREP LIMIT DEEPSEEK_VIDEO_TOOLS VR_DEEPSEEK_PATCH VR_STAGE_OUT VR_PROMPT_EXTRA_FILE
[[ -n "$extra" ]] && export VR_PROMPT_EXTRA_FILE="$extra"
export AGENT=deepseek DATASET="$dataset" WORKERS="$workers" TAG="$base" \
       INDICES="$(IFS=,; echo "${picked[*]}")" RESULTS_SUBDIR="expanded/agent_traces/$base"
cd "$repo_root/scripts/evaluation"
"$python" -u inference/agent_evaluation_protocol.py
predictions="$repo_root/scripts/evaluation/results/expanded/agent_traces/$base/agent_predictions_deepseek_$base.jsonl"
for grader in grade.py grade_lmms_eval.py; do "$python" "$script_dir/grading/$grader" "$predictions"; done
