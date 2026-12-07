#!/usr/bin/env bash
# 2026-12-07 ~00:10 UTC (user: "move more of the load onto glass-flux"): replaces the plus30 add-ons on the throttled old projects (_argon_vplan_ovl_v4b 10 on vt-argon3, _argon_flat_ovl_c1b 5 on original; stopped by PID) with +10 vplan and +10 flat on glass-flux (relay :47902, AIMD). Their 4 vt servers are reused: vplan GPUs 0,1; flat GPUs 2,3.
# agents on the new project via relay :47902 (tmux vertexrelay4, VERTEX_AIMD=1: requests in flight start at 4, +1/w per
# success, halved on 429/403/503/timeout at most every 30 s, max 40; agents beyond the limit wait in the relay).
# One new vt server on GPU 0 (only GPU with room: ~14 GB free, a server uses ~11.6 GB) -> 13 servers in total.
# NATIVE_CLAIM=1: shares questions with Plan C and plus30, none done twice. Same flags/env as _argon_planC.sh.
set -u
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
log() { echo "[newacct $(date -u +%H:%M:%S)] $*"; }
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export NATIVE_GEMINI_ROUTE=vertex VT_SCREEN_MODEL=gemini-4-argon AGENT=gemini MODEL=gemini-4-argon
export VT_SANDBOX_HIDE_EXTRA=$(grep -o '^export VT_SANDBOX_HIDE_EXTRA=[^ ]*' $R/_argon_planC.sh | cut -d= -f2-)
export VT_SERVERS_PER_GPU=1 NATIVE_CLAIM=1
unset TIMEOUT
[ -n "$VT_SANDBOX_HIDE_EXTRA" ] || { log "hide list empty: stop"; exit 1; }
log "launch +10 vplan and +10 flat on glass-flux (relay :47902, AIMD)"
FW=/mnt/video/visual_reasoning/scripts/runs/_native_flatovl.sh
( VERTEX_RELAY=http://127.0.0.1:47902 VT_GPUS=2,3 NAME=_argon_flat_ovl_c1g WORKERS=10 bash $FW --plan-file $R/_argon_plans.json --tools models --jobs $R/_argon_flat_ovl_jobs.json; log "flat +10 done" ) &
VERTEX_RELAY=http://127.0.0.1:47902 VT_GPUS=0,1 NAME=_argon_vplan_ovl_v4d WORKERS=10 bash $SO --plan-agent --jobs $R/_argon_vplan_ovl_jobs.json
log "vplan +10 done"; wait; log "NEWACCT2 DONE"
