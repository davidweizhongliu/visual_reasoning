#!/usr/bin/env bash
# Full expanding pipeline (research -> download -> inference -> answer -> grading) on 3 numeric
# training questions not used in earlier tuning.
# Sampling: numeric questions in datasets/fable_test_data outside the tuned ones (failed10
# 2 8 9 14 31 32 35 60 63 75, volleyball 73-76, boxing 8, cube 14) that the fixed-tool run
# (fable_all_optional_tracking_20261019) did not answer exactly (19);
# random.Random(20261030).sample(pool, 3). Indices are 1-based over that dataset.
# No scores or answers reach any agent.
#
# Same layout and behaviour as run_deepseek_vstat_mcq20b_full.sh: everything in
# results/expanded/agent_traces/<base>/ (q<index>/{research,downloads,inference,answer}, logs/,
# combined predictions and strict + MRA grades), one pipeline per question, resumable.
#
#   bash scripts/evaluation/run_deepseek_frq3_full.sh --base frq3_full_shell_01 --shell
#
# --shell keeps DeepSeek's own shell and file tools in the answering stage
# (deepseek_shell.patch.yml); web and sub-agents stay off.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
dataset="$repo_root/datasets/fable_test_data"

# Bind indices to question/video identities (sha256 of video_path::question; no answers).
declare -A selected=(
    [13]=7b55f78fc8103609b7ff9df6badc68bbafad5259e75edc25ddc422a87930ce3b
    [27]=95d1ac27390b8a2dd15a39babbca43106c10388896e1a434998b9abeec4d90e8
    [62]=b9975d25e27c771690d1479d3b62230604487e2897c5db79994c96f4087fd20f
)

base="" parallel=3 dry_run=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --parallel) parallel="$2"; shift 2 ;;
    --shell) export VR_DEEPSEEK_PATCH="$repo_root/tools/video_mcp_v2/deepseek_shell.patch.yml"; shift ;;
    --dry-run) dry_run="--dry-run"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$base" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "--base TAG (a safe name) is required" >&2; exit 2; }
[[ "$parallel" =~ ^[1-9][0-9]*$ ]] || { echo "--parallel must be a positive integer" >&2; exit 2; }

"$repo_root/tools/video_mcp_v2/.venv/bin/python" - "$dataset/vstat_qa_clean.json" "${!selected[@]}" "${selected[@]}" <<'PY'
import hashlib
import json
import sys

path, *rest = sys.argv[1:]
indices, hashes = rest[:len(rest)//2], rest[len(rest)//2:]
questions = [q for rows in json.load(open(path))['data'].values() for q in rows]
for index, expected in zip(indices, hashes):
    q = questions[int(index)-1]
    if hashlib.sha256((q['video_path']+'::'+q['question']).encode()).hexdigest() != expected:
        sys.exit(f'Question {index} differs from the frozen sample; check dataset ordering/content')
PY

indices=($(printf '%s\n' "${!selected[@]}" | sort -n))
root="$repo_root/scripts/evaluation/results/expanded/agent_traces/$base"
logs="$root/logs"
mkdir -p "$logs"

run_one() {
  local index="$1" tag="${base}_q$1"
  local state="$root/q$index/pipeline.json"
  if [[ -z "$dry_run" && -f "$state" ]] && python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("status") != "complete")' "$state"; then
    echo "[q$index] already complete ($tag)"; return 0
  fi
  echo "[q$index] started  $(date '+%F %T')  log: $logs/q$index.log"
  if bash "$script_dir/run_deepseek_expanded_pipeline.sh" --tag "$tag" --root "$root/q$index" --workers 1 --index "$index" \
       --dataset "$dataset" --research-cache "$repo_root/scripts/evaluation/results/research_cache/training" \
       $dry_run >> "$logs/q$index.log" 2>&1; then
    echo "[q$index] finished $(date '+%F %T')"
  else
    echo "[q$index] NEEDS ATTENTION (exit $?) $(date '+%F %T'); see $logs/q$index.log; rerun to resume"
  fi
}
export -f run_one
export base script_dir repo_root dataset root logs dry_run

echo "Per-question pipelines: ${indices[*]} (at most $parallel at once); run folder $root"
printf '%s\n' "${indices[@]}" | xargs -P "$parallel" -I{} bash -c 'run_one "$@"' _ {}
[[ -n "$dry_run" ]] && exit 0
echo "All launched questions have stopped; combining and grading."
"$repo_root/tools/video_mcp_v2/.venv/bin/python" "$repo_root/scripts/evaluation/inference/combine_question_runs.py" --root "$root"
