#!/usr/bin/env bash
# Failed10 sample with one full expanded pipeline per question, so a question whose
# model job waits in a Slurm queue blocks only itself. Each question gets its own tag
# <base>_q<index>; at most --parallel pipelines run at once (one worker each).
# Rerunning the same command resumes unfinished tags and skips completed ones.
# Afterwards: scripts/evaluation/inference/combine_question_runs.py --base <base>
#
#   bash scripts/evaluation/run_deepseek_failed10_per_question.sh --base failed10_tasks_01
#   bash scripts/evaluation/run_deepseek_failed10_per_question.sh --base failed10_tasks_01 --parallel 4 --only 8 --only 14
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"

base="" parallel=3 dry_run=""
indices=(2 8 9 14 31 32 35 60 63 75)
only=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --parallel) parallel="$2"; shift 2 ;;
    --only) only+=("$2"); shift 2 ;;
    --dry-run) dry_run="--dry-run"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$base" ]] || { echo "--base TAG is required" >&2; exit 2; }
[[ "$parallel" =~ ^[1-9][0-9]*$ ]] || { echo "--parallel must be a positive integer" >&2; exit 2; }
(( ${#only[@]} )) && indices=("${only[@]}")

logs="$repo_root/scripts/evaluation/results/expanded_pipeline/${base}_per_question"
mkdir -p "$logs"

run_one() {
  local index="$1" tag="${base}_q$1"
  local state="$repo_root/scripts/evaluation/results/expanded_pipeline/$tag/pipeline.json"
  if [[ -z "$dry_run" && -f "$state" ]] && python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("status") != "complete")' "$state"; then
    echo "[q$index] already complete ($tag)"; return 0
  fi
  echo "[q$index] started  $(date '+%F %T')  log: $logs/q$index.log"
  if bash "$script_dir/run_deepseek_failed10_expanded.sh" --tag "$tag" --workers 1 --only "$index" $dry_run \
       >> "$logs/q$index.log" 2>&1; then
    echo "[q$index] finished $(date '+%F %T')"
  else
    echo "[q$index] NEEDS ATTENTION (exit $?) $(date '+%F %T'); see $logs/q$index.log; rerun to resume"
  fi
}
export -f run_one
export base script_dir repo_root logs dry_run

echo "Per-question pipelines: ${indices[*]} (at most $parallel at once); logs in $logs"
printf '%s\n' "${indices[@]}" | xargs -P "$parallel" -I{} bash -c 'run_one "$@"' _ {}
echo "All launched questions have stopped. Combine and grade with:"
echo "  $repo_root/tools/video_mcp_v2/.venv/bin/python $repo_root/scripts/evaluation/inference/combine_question_runs.py --base $base"
