#!/usr/bin/env bash
# One extra Argon flat-tools instance on glass-flux (started by _argon_flat_fill.py): 5 agents, vt server on GPU $1,
# relay :47902 (AIMD). Same flags/env as _argon_planC.sh (own plans, NO_CHECK=1, no time limit, overlay, guards).
set -u
R=/mnt/video/visual_reasoning/runs; FW=/mnt/video/visual_reasoning/scripts/runs/_native_flatovl.sh; cd $R
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export NATIVE_GEMINI_ROUTE=vertex VT_SCREEN_MODEL=gemini-4-argon AGENT=gemini MODEL=gemini-4-argon
export VT_SANDBOX_HIDE_EXTRA=$(grep -o '^export VT_SANDBOX_HIDE_EXTRA=[^ ]*' $R/_argon_planC.sh | cut -d= -f2-)
export VT_SERVERS_PER_GPU=1 NATIVE_CLAIM=1
unset TIMEOUT
[ -n "$VT_SANDBOX_HIDE_EXTRA" ] || { echo "hide list empty: stop"; exit 1; }
VERTEX_RELAY=http://127.0.0.1:47902 VT_GPUS=$1 NAME=_argon_flat_ovl_fill$1 WORKERS=5 bash $FW --plan-file $R/_argon_plans.json --tools models --jobs $R/_argon_flat_ovl_jobs.json
echo "flat fill $1 done $(date -u)"
