#!/usr/bin/env bash
# v5 variant: the v4 pipeline (expanded_pipeline_v5.py) with domain-general research (tools/video_mcp_probe_ranked_v5:
# gaps may be measuring, recognising or locating; general video-understanding capabilities; neutral examples;
# free-text domains), a build stage whose tools may output spans (custom_build_v5.py, tools/video_mcp_build_v2) and
# the v5 answer stage (tools/video_mcp_expanded_v5, same tools as v4). Design: results/analysis/
# v4_custom_measurements_design.md plus the v5 notes in tools/video_mcp_probe_ranked_v5/ranked_report.py. Use a new --base.
# Full expanding pipeline (research -> download -> inference -> answer -> grading) on any set of
# questions, one pipeline per question, everything in one folder:
#   results/expanded/agent_traces/<base>/
#     sample.json          frozen selection: dataset, index -> sha256(video_path::question)
#     q<index>/            pipeline.json, stage logs, handoff.json,
#                          research/ downloads/ inference/ answer/
#     logs/q<index>.log    launcher log per question
#     agent_predictions_deepseek_<base>.jsonl (+ strict and MRA grades)
# A question whose model job waits in a Slurm queue blocks only itself; at most --parallel run
# at once. Rerunning the same command resumes unfinished questions, skips completed ones and
# regrades. Uses the training research cache. Indices are 1-based over the dataset manifest.
#
#   bash scripts/evaluation/run_deepseek_full_sample_v5.sh --dataset datasets/fable_test_data --all \
#     --base train77_full_shell_01 --shell --parallel 4
#   bash scripts/evaluation/run_deepseek_full_sample_v5.sh --dataset datasets/vstat --index 451 --index 485 \
#     --base my_sample_01
#
# --shell keeps DeepSeek's own shell and file tools in the answering stage
# (deepseek_shell.patch.yml); web and sub-agents stay off.
# --whisper gives the agents' own shell the Video-Index speech toolbox (faster-whisper, offline
# Whisper models, via whisper_shim/ first on PATH; the harness's venv tools are unaffected) and puts
# the same environment line as run_deepseek_bare_sample.sh --whisper in the answering prompt. Re-answer with another prompt profile
# from the same research/model outputs: run_deepseek_answer_from_run.sh.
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

base="" dataset="" parallel=4 dry_run="" all="" prepare=full reuse=""
unset VR_PROMPT_EXTRA_FILE  # only --whisper sets it; a stray value would change the prompt
picked=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --dataset) dataset="$(cd -- "$2" && pwd)"; shift 2 ;;
    --index) picked+=("$2"); shift 2 ;;
    --all) all=1; shift ;;
    --parallel) parallel="$2"; shift 2 ;;
    # --prepare full (default, v5) | build (research + built tools, no model downloads) | research (research and its brief only, no models or builds) | none (fixed toolset:
    # SAM3/D4RT and the viewing tools, no research brief). Use a different --base per arm.
    --prepare) prepare="$2"; shift 2 ;;
    # --reuse-research BASE: skip research and answer from the finished research of run BASE (its q<N>/research), so
    # two arms that differ only in the answering stage or the brief share the same research session.
    --reuse-research) reuse="$2"; shift 2 ;;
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
  local probe_args=()
  if [[ -n "$reuse" ]]; then
    local src="$repo_root/scripts/evaluation/results/expanded/agent_traces/$reuse/q$index/research"
    if ! grep -q '"status": "complete"' "$src/reports.jsonl" 2>/dev/null; then
      echo "[q$index] NEEDS ATTENTION: --reuse-research $reuse has no finished research for this question ($src)"; return 0
    fi
    probe_args=(--probe "$src")
  fi
  echo "[q$index] started  $(date '+%F %T')  log: $logs/q$index.log"
  # sandboxed_npx_v5 shows agents only this question folder of this run.
  if VR_SANDBOX_QDIR="$root/q$index" bash "$script_dir/run_deepseek_expanded_pipeline_v5.sh" --tag "$tag" --root "$root/q$index" --workers 1 --index "$index" \
       --dataset "$dataset" --research-cache "${VR_RESEARCH_CACHE_DIR:-$repo_root/scripts/evaluation/results/research_cache/training}" \
       --prepare "$prepare" "${probe_args[@]}" $dry_run >> "$logs/q$index.log" 2>&1; then
    # The answering evaluator logs "<video> <secs>s: <prediction> (gold <answer>)"; show it here as the bare run does.
    echo "[q$index] finished $(date '+%F %T'): $(grep -ho "[0-9.]*s: .*(gold .*" "$root/q$index/answer.log" 2>/dev/null | tail -1)"
  else
    echo "[q$index] NEEDS ATTENTION (exit $?) $(date '+%F %T'); see $logs/q$index.log; rerun to resume"
  fi
}
export -f run_one
export base script_dir repo_root dataset root logs dry_run prepare reuse

[[ "$prepare" =~ ^(full|build|research|none)$ ]] || { echo "--prepare must be full, build, research or none" >&2; exit 2; }
echo "Per-question pipelines: ${#indices[@]} questions (at most $parallel at once), preparation: $prepare; run folder $root"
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
