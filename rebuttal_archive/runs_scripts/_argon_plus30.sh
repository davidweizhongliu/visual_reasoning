#!/usr/bin/env bash
# 2026-12-06 ~23:00 UTC (user: "Let's change it back to 30"): Argon back to 30 agents in total, without stopping Plan C:
# +10 video-plan agents on vt-argon3 (Plan C A has 10 -> 20, the user's cap for vt-argon3) and +5 flat agents on the
# original project (Plan C B1 has 5 -> 10). NATIVE_CLAIM=1: the instances share questions, none done twice.
# Same flags and env as _argon_planC.sh (own plans, NO_CHECK=1, no time limit, overlay, error guards). Waits for the
# DeepSeek netleak7 rerun to free its 4 vt servers; then 2 servers each (GPUs 0,1 and 2,3) -> 12 servers total.
set -u
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
FW=/mnt/video/visual_reasoning/scripts/runs/_native_flatovl.sh
cd $R
log() { echo "[plus30 $(date -u +%H:%M:%S)] $*"; }
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export NATIVE_GEMINI_ROUTE=vertex VT_SCREEN_MODEL=gemini-4-argon AGENT=gemini MODEL=gemini-4-argon
export VT_SANDBOX_HIDE_EXTRA=$(grep -o '^export VT_SANDBOX_HIDE_EXTRA=[^ ]*' $R/_argon_planC.sh | cut -d= -f2-)
export VT_SERVERS_PER_GPU=1 NATIVE_CLAIM=1
unset TIMEOUT
[ -n "$VT_SANDBOX_HIDE_EXTRA" ] || { log "hide list empty: stop"; exit 1; }
while pgrep -f "vr_ablation/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 30; done
log "DeepSeek vt servers gone; launching +10 vplan (vt-argon3) and +5 flat (original)"
( VERTEX_RELAY=http://127.0.0.1:47901 VT_GPUS=0,1 NAME=_argon_vplan_ovl_v4b WORKERS=10 bash $SO --plan-agent --jobs $R/_argon_vplan_ovl_jobs.json
  log "vplan +10 done" ) &
( VERTEX_RELAY=http://127.0.0.1:47900 VT_GPUS=2,3 NAME=_argon_flat_ovl_c1b WORKERS=5 bash $FW --plan-file $R/_argon_plans.json --tools models --jobs $R/_argon_flat_ovl_jobs.json
  log "flat +5 done" ) &
wait; log "PLUS30 DONE"
