#!/usr/bin/env bash
# 2026-12-06 ~23:50 UTC (user: new Google account glass-flux-517023-m8, "AIMD type of gradual load"): +10 Argon video-plan
# agents on the new project via relay :47902 (tmux vertexrelay4, VERTEX_AIMD=1: requests in flight start at 4, +1/w per
# success, halved on 429/403/503/timeout at most every 30 s, max 40; agents beyond the limit wait in the relay).
# One new vt server on GPU 0 (only GPU with room: ~14 GB free, a server uses ~11.6 GB) -> 13 servers in total.
# NATIVE_CLAIM=1: shares questions with Plan C and plus30, none done twice. Same flags/env as _argon_planC.sh.
set -u
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
log() { echo "[orphan9 $(date -u +%H:%M:%S)] $*"; }
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export NATIVE_GEMINI_ROUTE=vertex VT_SCREEN_MODEL=gemini-4-argon AGENT=gemini MODEL=gemini-4-argon
export VT_SANDBOX_HIDE_EXTRA=$(grep -o '^export VT_SANDBOX_HIDE_EXTRA=[^ ]*' $R/_argon_planC.sh | cut -d= -f2-)
export VT_SERVERS_PER_GPU=1 NATIVE_CLAIM=1
unset TIMEOUT
[ -n "$VT_SANDBOX_HIDE_EXTRA" ] || { log "hide list empty: stop"; exit 1; }
log "launch 9 orphaned vplan questions (dead Plan C claims) on glass-flux, 1 vt server on GPU 1"
VERTEX_RELAY=http://127.0.0.1:47902 VT_GPUS=1 NAME=_argon_vplan_ovl_v4e WORKERS=9 bash $SO --plan-agent --jobs $R/_argon_vplan_ovl_jobs.json
log "ORPHAN vplan instance done"
