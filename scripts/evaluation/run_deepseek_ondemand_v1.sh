#!/usr/bin/env bash
# ondemand_v1: ONE answering stage per question. Nothing is prepared before answering; the answering agent has the v5
# answering tools (viewing tools, SAM3/D4RT, prepared-model and built-tool tools) plus capability_request/status/
# acquire/run. A per-question capability broker (inference/capability_broker_v1.py) serves those requests with the
# v5 research, download, inference and build stages, on the agent's stated NEED only (never the question or options).
# Design: tools/video_mcp_ondemand_v1/capabilities.py. Everything for a run lives in
#   results/expanded/agent_traces/<base>/q<index>/   pipeline.json, broker.log, capabilities/, answer/
#
#   bash scripts/evaluation/run_deepseek_ondemand_v1.sh --dataset datasets/fable_test_data --index 6 --index 7 \
#     --base ondemand_test_01 --shell --parallel 2
#
# --shell keeps DeepSeek's own shell and file tools (deepseek_shell.patch.yml); web and sub-agents stay off.
# --whisper as in run_deepseek_full_sample_v5.sh. Rerunning the same command resumes and skips completed questions.
# VR_RESEARCH_CACHE_DIR: research-cache folder (default results/research_cache/training).
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
python="$repo_root/tools/video_mcp_v2/.venv/bin/python"
# v4 build stage: measurement scripts run under the answering agent's own python3 (NumPy, OpenCV, SciPy,
# scikit-image). This is Della's path; scripts/setup/relocate.py rewrites it to <root>/agent_python elsewhere.
# VR_RESEARCH_CACHE_DIR: another research-cache folder (default results/research_cache/training).
export VR_MEASURE_PYTHON="${VR_MEASURE_PYTHON:-/usr/licensed/anaconda3/2026.7.1/bin/python3}"
# GPU jobs (SAM3, D4RT, model builds, specialist reruns): with Slurm, host jobs share VR_LOCAL_GPU_SLOTS (default 1,
# a login node) and fall back to Slurm. Without sbatch (e.g. a single-GPU server), every job runs on this host only
# (VR_GPU_QUEUE=local) and starts once VR_LOCAL_MIN_FREE_GPU_MIB of GPU memory is free (no count limit by default).
# Values exported before launching win.
if command -v sbatch >/dev/null 2>&1; then export VR_LOCAL_GPU_SLOTS="${VR_LOCAL_GPU_SLOTS:-1}"
else export VR_GPU_QUEUE="${VR_GPU_QUEUE:-local}" VR_LOCAL_GPU_SLOTS="${VR_LOCAL_GPU_SLOTS:-64}"; fi

base="" dataset="" parallel=4 dry_run="" all=""
unset VR_PROMPT_EXTRA_FILE  # only --whisper sets it; a stray value would change the prompt
picked=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --dataset) dataset="$(cd -- "$2" && pwd)"; shift 2 ;;
    --index) picked+=("$2"); shift 2 ;;
    --all) all=1; shift ;;
    --parallel) parallel="$2"; shift 2 ;;
    --shell) export VR_DEEPSEEK_PATCH="$repo_root/tools/video_mcp_v2/deepseek_shell.patch.yml"; shift ;;
    --whisper) export PATH="$script_dir/whisper_shim:$PATH" VR_PROMPT_EXTRA_FILE="$script_dir/inference/video_index_environment.txt"
               python3 -c 'import faster_whisper, cv2, numpy' || { echo "--whisper: the shim's python3 cannot import faster_whisper/cv2/numpy" >&2; exit 2; }
               shift ;;
    --dry-run) dry_run="--dry-run"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$base" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "--base TAG (a safe name) is required" >&2; exit 2; }
[[ -n "$dataset" && -f "$dataset/vstat_qa_clean.json" ]] || { echo "--dataset DIR with vstat_qa_clean.json is required" >&2; exit 2; }
[[ -n "$all" || ${#picked[@]} -gt 0 ]] || { echo "Give --all or one or more --index" >&2; exit 2; }
[[ "$parallel" =~ ^[1-9][0-9]*$ ]] || { echo "--parallel must be a positive integer" >&2; exit 2; }

root="$repo_root/scripts/evaluation/results/expanded/agent_traces/$base"
logs="$root/logs"
mkdir -p "$logs"
# Freeze the selection on the first run; a resume must name the same dataset and questions.
indices=($("$python" - "$dataset" "$root/sample.json" "$all" "${picked[@]}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

dataset, sample, everything, *picked = sys.argv[1:]
dataset, sample = Path(dataset), Path(sample)
questions = [q for rows in json.load(open(dataset / 'vstat_qa_clean.json'))['data'].values() for q in rows]
wanted = range(1, len(questions) + 1) if everything else sorted({int(i) for i in picked})
selected = {}
for index in wanted:
    if not 1 <= index <= len(questions):
        sys.exit(f'Question {index} is not in the dataset')
    q = questions[index - 1]
    if (dataset / q['video_path']).is_file():
        selected[str(index)] = hashlib.sha256((q['video_path'] + '::' + q['question']).encode()).hexdigest()
    elif not everything:
        sys.exit(f'Question {index} has no video on disk')
frozen = dict(dataset=str(dataset), questions=selected)
if sample.exists():
    if json.loads(sample.read_text()) != frozen:
        sys.exit('This --base was started with a different dataset or question set; use a new --base')
else:
    sample.write_text(json.dumps(frozen, indent=1) + '\n')
print(' '.join(selected))
PY
))

run_one() {
  local index="$1" tag="${base}_q$1"
  local state="$root/q$index/pipeline.json"
  if [[ -z "$dry_run" && -f "$state" ]] && python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("status") != "complete")' "$state"; then
    echo "[q$index] already complete ($tag)"; return 0
  fi
  echo "[q$index] started  $(date '+%F %T')  log: $logs/q$index.log"
  # sandboxed_npx_v5 shows the answering agent only this question folder of this run.
  [[ -n "$dry_run" ]] && { echo "[q$index] would run ondemand_v1 in $root/q$index"; return 0; }
  if VR_SANDBOX_QDIR="$root/q$index" PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH" \
       "$python" -u "$script_dir/inference/ondemand_pipeline_v1.py" --dataset "$dataset" --index "$index" \
       --root "$root/q$index" --tag "$tag" \
       --research-cache "${VR_RESEARCH_CACHE_DIR:-$repo_root/scripts/evaluation/results/research_cache/training}" \
       >> "$logs/q$index.log" 2>&1; then
    # The answering evaluator logs "<video> <secs>s: <prediction> (gold <answer>)"; show it here as the bare run does.
    echo "[q$index] finished $(date '+%F %T'): $(grep -ho "[0-9.]*s: .*(gold .*" "$root/q$index/answer/"*.log "$root/q$index/answer.log" 2>/dev/null | tail -1)"
  else
    echo "[q$index] NEEDS ATTENTION (exit $?) $(date '+%F %T'); see $logs/q$index.log; rerun to resume"
  fi
}
export -f run_one
export base script_dir repo_root dataset root logs dry_run python

echo "Per-question pipelines: ${#indices[@]} questions (at most $parallel at once), harness ondemand_v1; run folder $root"
printf '%s\n' "${indices[@]}" | xargs -P "$parallel" -I{} bash -c 'run_one "$@"' _ {}
[[ -n "$dry_run" ]] && exit 0
echo "All launched questions have stopped; combining and grading."
"$python" "$repo_root/scripts/evaluation/inference/combine_question_runs.py" --root "$root"
# Per-question predictions next to the gold answers (as the bare launcher prints them while running).
"$python" - "$root" <<'PY'
import glob, json, sys
rows = []
for f in glob.glob(f'{sys.argv[1]}/agent_predictions_*.jsonl'):
    if 'graded' in f:
        continue
    rows += [json.loads(line) for line in open(f) if line.strip()]
for r in sorted(rows, key=lambda r: r.get('index', 0)):
    print(f"Q{r.get('index')}: {str(r.get('prediction'))[:20]!r} (gold {r.get('answer')!r})" + (f"  ERROR {str(r['error'])[:80]}" if r.get('error') else ''))
PY
# Integrity audit of every session of every stage (research/download stages may use the web by design;
# answering must not touch the network, dataset or answer files) -> $root/audit.json.
"$python" "$repo_root/scripts/evaluation/audit_traces.py" "$root" --dataset "$dataset" || echo "audit failed to run" >&2
