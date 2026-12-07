#!/usr/bin/env bash
# Flat-tools ablation in overlay mode with the native CLIs (worktree /mnt/video/vr_native_flatovl, branch native-flatovl =
# native-overlay + the flat model commands of native-tools, drawn by vtools/observe_flat.py). Pass --tools models:
#   AGENT=gemini MODEL=... NAME=..._flatovl WORKERS=3 NO_CHECK=1 runs/_native_flatovl.sh --tools models --plan-file ... --index 1
#   AGENT=claude MODEL=claude-haiku-5-5 NAME=vi144_native_haiku55_v5 V5=1 WORKERS=3 runs/_native.sh --index 1 --index 2
# TIMEOUT: seconds per question, default 0 = no limit (overtime answers are recorded and counted wrong at grading)
set -euo pipefail
# 2026-11-14 the user dropped Haiku/Sonnet from tonight's queue; the running queue still lists them, so skip them here
# while runs/_skip_claude exists (delete that file to run Claude again).
if [[ "${AGENT:-}" == claude && -e /mnt/video/visual_reasoning/runs/_skip_claude ]]; then echo "skipping $NAME (_skip_claude)"; exit 0; fi
# the CLIs need Node from nvm; tmux windows and fresh VMs may not have it on PATH
if ! command -v node >/dev/null; then export NVM_DIR="$HOME/.nvm"; set +u; . "$NVM_DIR/nvm.sh"; set -u; fi
command -v node >/dev/null || { echo "node not found (run scripts/vm/bootstrap.sh)" >&2; exit 1; }
# 2026-11-15: cap threads per process (OpenCV, its FFmpeg decoder, BLAS/torch). Uncapped, every agent script and vt
# command grabs all cores and the machine thrashes; capped decoding was 2x faster at 1/4 the CPU. Answers don't change.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export OPENCV_FOR_THREADS_NUM=${OPENCV_FOR_THREADS_NUM:-4} OPENCV_FFMPEG_CAPTURE_OPTIONS=${OPENCV_FFMPEG_CAPTURE_OPTIONS:-threads;4}
source ~/.secrets/kaggle.env
source ~/.secrets/deepseek.env                       # only for question plans not yet cached (text-only, cheap)
# 2026-11-25: NATIVE_CODEX_ROUTE=openrouter runs Codex models through OpenRouter (native.py), with its own key
[[ "${NATIVE_CODEX_ROUTE:-}" == openrouter ]] && source ~/.secrets/openrouter.env
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home
export VT_NATIVE_CLI=${VT_NATIVE_CLI:-/mnt/video/native_cli} VT_LB_PROMPTS=${VT_LB_PROMPTS:-/mnt/video/vtdev/lbprompts}   # this VM's layout (defaults: native_cli/, datasets/lbprompts/)
export VT_SECRETS_DIR=${VT_SECRETS_DIR:-/mnt/video/vtdev/secrets:/mnt/video/cache/huggingface/token:/mnt/video/cache/huggingface/stored_tokens}   # this VM: credentials on the volume
export VT_SANDBOX_HIDE=/mnt/video/dsh_home:/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_ablation:/home/ubuntu/.cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/home/ubuntu/.cache/huggingface/hub/datasets--dl3533--vt-harness-runs:/mnt/video/vr_native_flatovl/harness/question_plans.json
[[ -n "${VT_SANDBOX_HIDE_EXTRA:-}" ]] && export VT_SANDBOX_HIDE="$VT_SANDBOX_HIDE:$VT_SANDBOX_HIDE_EXTRA"   # 2026-12-05: e.g. cached plan files
cd /mnt/video/vr_native_flatovl/harness
flags=(--observation overlay --agent "$AGENT" --model "$MODEL" --name "$NAME" --workers "${WORKERS:-4}" --runs "$VT_RUNS" --timeout "${TIMEOUT:-0}")
[[ "${NO_OVERVIEW:-0}" == 1 ]] && flags+=(--no-overview)
[[ "${NUDGE:-0}" == 1 ]] && flags+=(--nudge)
[[ "${NO_CHECK:-0}" == 1 ]] && flags+=(--no-check)   # 2026-11-25: skip the consistency check turn (cost)
V5=1; flags+=(--v5)   # overlay arm: always v5, own vt servers (never --servers)
.venv/bin/python native.py "${flags[@]}" "$@" 2>&1 | tee -a "$VT_RUNS/$NAME.log"
