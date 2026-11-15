#!/usr/bin/env bash
# Video-Index with the leaderboard's native CLIs (worktree /mnt/video/vr_native, branch native-cli).
#   AGENT=claude MODEL=claude-haiku-5-5 NAME=vi144_native_haiku55_v5 V5=1 WORKERS=3 runs/_native.sh --index 1 --index 2
# TIMEOUT: seconds per question, default 0 = no limit (overtime answers are recorded and counted wrong at grading)
set -euo pipefail
# 2026-11-14 the user dropped Haiku/Sonnet from tonight's queue; the running queue still lists them, so skip them here
# while runs/_skip_claude exists (delete that file to run Claude again).
if [[ "${AGENT:-}" == claude && -e /mnt/video/visual_reasoning/runs/_skip_claude ]]; then echo "skipping $NAME (_skip_claude)"; exit 0; fi
source ~/.secrets/kaggle.env
source ~/.secrets/deepseek.env                       # only for question plans not yet cached (text-only, cheap)
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home
export VT_SANDBOX_HIDE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_ablation:/home/ubuntu/.cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/home/ubuntu/.cache/huggingface/hub/datasets--dl3533--vt-harness-runs
cd /mnt/video/vr_native/harness
flags=(--agent "$AGENT" --model "$MODEL" --name "$NAME" --workers "${WORKERS:-4}" --runs "$VT_RUNS" --timeout "${TIMEOUT:-0}")
[[ "${V5:-0}" == 1 ]] && flags+=(--v5)
[[ "${NO_OVERVIEW:-0}" == 1 ]] && flags+=(--no-overview)
[[ "${NUDGE:-0}" == 1 ]] && flags+=(--nudge)
[[ -n "${SERVERS:-}" ]] && flags+=(--servers "$SERVERS")
.venv/bin/python native.py "${flags[@]}" "$@" 2>&1 | tee -a "$VT_RUNS/$NAME.log"
