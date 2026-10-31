#!/usr/bin/env bash
# Full expanding pipeline (research -> download -> inference -> answer -> grading) on a
# second set of 20 random VSTAT multiple-choice questions whose videos are not among the
# 77 in datasets/fable_test_data.
# Sampling: the same 502-question pool as run_deepseek_vstat_mcq20_optional_tracking.sh
# (VSTAT MCQs with a video on disk, outside the 77's videos), minus that script's 20 and
# the 6 VSTAT boxing MCQs (277 291 293 296 300 302) already used in ablations (476 left);
# random.Random(20261029).sample(pool, 20). Indices are 1-based over
# datasets/vstat/vstat_qa_clean.json.
#
# Everything goes in one folder, results/expanded/agent_traces/<base>/:
#   q<index>/            one pipeline per question: pipeline.json, stage logs, handoff.json,
#     research/ downloads/ inference/ answer/   (each stage's reports and traces)
#   logs/q<index>.log    launcher log per question
#   agent_predictions_deepseek_<base>.jsonl (+ _graded, _lmms_eval_graded, summaries)
# One pipeline per question, so a question whose model job waits in a Slurm queue blocks only
# itself; at most --parallel run at once. When all have stopped, the answered questions are
# combined and graded (strict + MRA). Rerunning the same command resumes unfinished questions,
# skips completed ones and regrades. Uses the training research cache.
#
#   bash scripts/evaluation/run_deepseek_vstat_mcq20b_full.sh --base vstat_mcq20b_full_01
#   bash scripts/evaluation/run_deepseek_vstat_mcq20b_full.sh --base vstat_mcq20b_full_01 --parallel 4 --only 451
#
# --shell keeps DeepSeek's own shell and file tools in the answering stage
# (deepseek_shell.patch.yml); web and sub-agents stay off.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
dataset="$repo_root/datasets/vstat"

# Bind indices to question/video identities (sha256 of video_path::question; no answers).
declare -A selected=(
    [451]=be542408cb2c75a4fbbde95d98ca3fa3b79903f8c2d76dde6eb8dce73a4b981f
    [485]=bc2cde843270912158362a7b7c78615e8ac389221f0e925e18113c505dee9c64
    [504]=a917b04ce74ee5d9f0a4c97ddd8175164cc9b9d0c1588bb3d16e1e524957fae7
    [539]=c76e2ef64a1d784a284edda5568a6ac482325c1395d87a2701421de6f068a047
    [566]=077831e40a4861d7f0a6f762fee1441c67f6fb06942dcae331e3401008d9b009
    [574]=b544b423b5b5a59e82dac64a769db9bc93d9f98da6625fe98eafb91634181be7
    [584]=62d77af02e615f170e554a10350ce97470acd3760e8de92c1cc6677f3cc1fb7b
    [634]=8604d233defc4a0cc5ac6742a0d3b4ac5ba80ea9a5fdab0944c1802f642eedde
    [703]=b18f045a106748a0e99892be69ae1fbbe8c8039d5413ccc475215bd3e7b57e09
    [798]=47ef3b9517968d7951483e0f77ffecf382f8ed43250464160a8985ccb02ae1c6
    [814]=296ac35a4b7560b0bb40fa4875855f22daeb414d11555f39f9d140165caa1e3f
    [815]=bd1f2ee5347b7067174bcb19cf3bf33d0c98dce3aa3a6513b33e6129bc0033e1
    [939]=0c58894808beeb2e40b7cf3a308bd5cda95fcbb96baf1e79543c96460e8229a6
    [995]=3e00b48f160734b3dd93830b3200ca165d6b098f513338368b2ab54a3ddbc332
    [1018]=f8a1cd43d42e11eddccb0429c3abf5dbeec242866ee3d769ed9f8efd3f5b6d47
    [1023]=da36047e192ac0e0293b4ddcb22ca88cc4c92a9e3647bb1c005504c0c7f3db32
    [1025]=2da376dabf0b54fc0c7ea12746b5647187b77290bf41c285af822b9ffa9931ad
    [1112]=a4ded177805d04fdaf27481456040a6fc3de6e939354521ad9f3c39ab6db31e2
    [1179]=a1233e9787ac8a38c646f56c22031657e948c65343238cac6b95b97e71679bc8
    [1322]=51b984d7b76f7ecfc2f0c29bffac05200aca587bffc056cfadebbaadede9f256
)

base="" parallel=4 dry_run=""
only=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --parallel) parallel="$2"; shift 2 ;;
    --only) only+=("$2"); shift 2 ;;
    --shell) export VR_DEEPSEEK_PATCH="$repo_root/tools/video_mcp_v2/deepseek_shell.patch.yml"; shift ;;
    --dry-run) dry_run="--dry-run"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$base" ]] || { echo "--base TAG is required" >&2; exit 2; }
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
if (( ${#only[@]} )); then
  for i in "${only[@]}"; do [[ -n "${selected[$i]+x}" ]] || { echo "--only $i is not in the sample" >&2; exit 2; }; done
  indices=("${only[@]}")
fi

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
