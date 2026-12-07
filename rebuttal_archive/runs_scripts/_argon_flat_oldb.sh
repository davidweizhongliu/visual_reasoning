#!/usr/bin/env bash
# 2026-12-07 ~02:35 UTC (user: "Sure" to adding 4 flat agents per old project; they had 0 relay wait, ~0 429s): +4 each.
# project, behind their relays now restarted with AIMD v2 (:47900 original, :47901 vt-argon3; start 4, max 20).
# vt server: GPU 3 (original), GPU 2 (vt-argon3). Same flags/env as _argon_planC.sh. NATIVE_CLAIM=1 shares questions.
set -u
R=/mnt/video/visual_reasoning/runs; FW=/mnt/video/visual_reasoning/scripts/runs/_native_flatovl.sh; cd $R
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export NATIVE_GEMINI_ROUTE=vertex VT_SCREEN_MODEL=gemini-4-argon AGENT=gemini MODEL=gemini-4-argon
export VT_SANDBOX_HIDE_EXTRA=$(grep -o '^export VT_SANDBOX_HIDE_EXTRA=[^ ]*' $R/_argon_planC.sh | cut -d= -f2-)
export VT_SERVERS_PER_GPU=1 NATIVE_CLAIM=1
unset TIMEOUT
[ -n "$VT_SANDBOX_HIDE_EXTRA" ] || { echo "hide list empty: stop"; exit 1; }
FLAT="--plan-file $R/_argon_plans.json --tools models --jobs $R/_argon_flat_ovl_jobs.json"
( VERTEX_RELAY=http://127.0.0.1:47900 VT_GPUS=0 NAME=_argon_flat_ovl_old1b WORKERS=4 bash $FW $FLAT; echo "old1b done $(date -u)" ) &
( VERTEX_RELAY=http://127.0.0.1:47901 VT_GPUS=1 NAME=_argon_flat_ovl_old3b WORKERS=4 bash $FW $FLAT; echo "old3b done $(date -u)" ) &
wait; echo "FLAT OLD B DONE $(date -u)"
