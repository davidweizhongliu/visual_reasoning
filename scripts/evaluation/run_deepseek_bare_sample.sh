#!/usr/bin/env bash
# Bare DeepSeek baseline on any set of questions: DeepSeek-flash in its own harness (dsh: bash,
# file and image tools, web search/fetch off via dsh_noweb.yml), the plain question prompt, and
# none of our video tools, research or external models. The same evaluator and profile as the
# original bare baseline (results/deepseek_results).
#
#   bash scripts/evaluation/run_deepseek_bare_sample.sh --dataset datasets/vstat --base vstat_mcq20b_bare_01 \
#     --index 451 --index 485 ...
# --whisper adds the Video-Index protocol's speech toolbox (faster-whisper, offline models) and
# one neutral line in the prompt describing that environment (inference/video_index_environment.txt).
#
# Everything goes in results/expanded/agent_traces/<base>/ (traces, predictions, strict and MRA
# grades). Rerunning the same command resumes. bash keeps network egress (dsh has no sandbox
# network policy), so audit the traces for answer lookups before using the score.
#
# --vtools adds the harness/ video tools (`vt`: dense frames, sweeps, zoom, every-frame timeline, measuring, depth and a
# transcript/scene index for long videos) to the agent's shell, one paragraph to the prompt (harness/prompt_vtools.txt),
# and builds the index for videos longer than 10 minutes before the agent starts. Needs harness/.venv
# (cd harness && uv venv && uv pip install -e '.[all]').
#
# Site layout: VR_ROOT (default: the folder that holds this repository) contains conda/envs/dsh, pylibs/whisper and
# hf_cache, as on Della. Point VR_ROOT, DSH_BIN_DIR, VR_WHISPER_PYLIB or HF_HOME elsewhere on another machine.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
root="${VR_ROOT:-$(dirname -- "$repo_root")}"
python="$repo_root/tools/video_mcp_v2/.venv/bin/python"

base="" dataset="" workers=4 whisper="" vtools=""
picked=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --dataset) dataset="$(cd -- "$2" && pwd)"; shift 2 ;;
    --index) picked+=("$2"); shift 2 ;;
    --workers) workers="$2"; shift 2 ;;
    # Video-Index protocol toolbox: faster-whisper importable by the agent's python3, with the
    # local large-v3 and small models served offline from the shared HF cache.
    --whisper) whisper=1; shift ;;
    --vtools) vtools=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$base" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "--base TAG (a safe name) is required" >&2; exit 2; }
[[ -n "$dataset" && -f "$dataset/vstat_qa_clean.json" ]] || { echo "--dataset DIR with vstat_qa_clean.json is required" >&2; exit 2; }
(( ${#picked[@]} )) || { echo "Give one or more --index" >&2; exit 2; }
if [[ "${VR_LLM_ROUTE:-}" == kaggle ]]; then
  [[ -n "${MODEL_PROXY_API_KEY:-}" && -n "${MODEL_PROXY_URL:-}" ]] || { echo "VR_LLM_ROUTE=kaggle: export MODEL_PROXY_URL and MODEL_PROXY_API_KEY first" >&2; exit 2; }
elif [[ "${VR_LLM_ROUTE:-}" == openai ]]; then
  [[ -n "${OPENAI_API_KEY:-}" ]] || { echo "VR_LLM_ROUTE=openai: export OPENAI_API_KEY first" >&2; exit 2; }
elif [[ "${VR_LLM_ROUTE:-}" == openrouter || ( -z "${VR_LLM_ROUTE:-}" && -n "${OPENROUTER_API_KEY:-}" && -z "${DEEPSEEK_API_KEY:-}" ) ]]; then
  [[ -n "${OPENROUTER_API_KEY:-}" ]] || { echo "VR_LLM_ROUTE=openrouter: export OPENROUTER_API_KEY first" >&2; exit 2; }
else
  [[ -n "${DEEPSEEK_API_KEY:-}" ]] || { echo "Export DEEPSEEK_API_KEY first" >&2; exit 2; }
fi

export PATH="${DSH_BIN_DIR:-$root/conda/envs/dsh/bin}:$PATH"
unset VIDEO TASKS QGREP LIMIT DEEPSEEK_VIDEO_TOOLS VR_DEEPSEEK_PATCH VR_STAGE_OUT VR_PROMPT_EXTRA_FILE
if [[ -n "$whisper" ]]; then
  export PYTHONPATH="${VR_WHISPER_PYLIB:-$root/pylibs/whisper}${PYTHONPATH:+:$PYTHONPATH}" \
         HF_HOME="${HF_HOME:-$root/hf_cache}" HF_HUB_OFFLINE=1 \
         VR_PROMPT_EXTRA_FILE="$script_dir/inference/video_index_environment.txt" \
         CUDA_VISIBLE_DEVICES=""  # Whisper on CPU: leave the login-node GPU to harness jobs.
  # Agents often transcribe with cpu_threads=os.cpu_count() (48 on the login node); report 4 so concurrent
  # transcriptions cannot take the node (2026-11-09: one took 14 cores). Speed only; results are unchanged.
  export PYTHON_CPU_COUNT=4
  python3 -c 'import faster_whisper, cv2, numpy' || { echo "--whisper: the agent's python3 cannot import faster_whisper/cv2/numpy" >&2; exit 2; }
fi
if [[ -n "$vtools" ]]; then
  [[ -x "$repo_root/harness/.venv/bin/python" ]] || { echo "--vtools: create harness/.venv first (cd harness && uv venv && uv pip install -e '.[all]')" >&2; exit 2; }
  export PATH="$repo_root/harness/bin:$PATH" VT_CACHE="${VT_CACHE:-$root/vt_cache}"
  # The bare sandbox hides every Hugging Face model except Whisper; keep the depth model vt uses.
  export VR_BARE_KEEP_MODELS="${VR_BARE_KEEP_MODELS:-models--depth-anything--Depth-Anything-V2-Small-hf}"
  # One prompt file: the environment line (when --whisper) followed by the tools paragraph.
  extra="$repo_root/scripts/evaluation/results/expanded/agent_traces/$base/prompt_extra.txt"
  mkdir -p "$(dirname -- "$extra")"
  { [[ -n "${VR_PROMPT_EXTRA_FILE:-}" ]] && { cat "$VR_PROMPT_EXTRA_FILE"; echo; }; cat "$repo_root/harness/prompt_vtools.txt"; } > "$extra"
  export VR_PROMPT_EXTRA_FILE="$extra"
  # Build the transcript/scene index for videos over 10 minutes now (GPU, minutes per film), not inside the agent's
  # time limit. Cached by file hash, so reruns skip finished videos.
  "$repo_root/harness/.venv/bin/python" - "$dataset" "${picked[@]}" <<'PY' | while IFS= read -r video; do
import json, subprocess, sys
dataset, picked = sys.argv[1], {int(i) for i in sys.argv[2:]}
rows = [q for v in json.load(open(f'{dataset}/vstat_qa_clean.json'))['data'].values() for q in v]
seen = set()
for i, q in enumerate(rows, 1):
    p = f"{dataset}/{q['video_path']}"
    if i in picked and p not in seen:
        seen.add(p)
        d = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p],
                                 capture_output=True, text=True).stdout.strip() or 0)
        if d > 600:
            print(p)
PY
    echo "vtools: indexing $video"
    env -u CUDA_VISIBLE_DEVICES "$repo_root/harness/bin/vt" index build "$video" > /dev/null \
      || echo "vtools: index build failed for $video (the agent can still build it)" >&2
  done
fi
# 3600 s per question (the Video-Index protocol's limit); config.yaml's 1200 s killed agents that were on track.
export TIMEOUT="${TIMEOUT:-3600}"
# The bare agent's sandbox hides every harness component (tools, built models, checkpoints, other checkouts),
# besides answers and results: bare has only its own shell, its video and the system/conda software.
export VR_AGENT_CMD="$script_dir/sandboxed_npx_bare"
export AGENT=deepseek DATASET="$dataset" WORKERS="$workers" TAG="$base" \
       INDICES="$(IFS=,; echo "${picked[*]}")" RESULTS_SUBDIR="expanded/agent_traces/$base"
cd "$repo_root/scripts/evaluation"
"$python" -u inference/agent_evaluation.py
predictions="$repo_root/scripts/evaluation/results/expanded/agent_traces/$base/agent_predictions_deepseek_$base.jsonl"
if grep -q '"answer_type": "open"' "$dataset/vstat_qa_clean.json"; then
  # Free-form answers (HSS) are graded by a rubric judge, not by string or number matching.
  echo "Open-ended questions: grade with  python3 $script_dir/grading/grade_hss.py $predictions  (Kaggle judge: source ~/.secrets/kaggle_proxy.env first)"
else
  for grader in grade.py grade_lmms_eval.py; do "$python" "$script_dir/grading/$grader" "$predictions"; done
fi
