#!/usr/bin/env bash
# Diagnose the DeepSeek TRANSPORT failures (2026-11-12): bare on a question v5 fails (276), v5 on a question v5 passed
# earlier (20). Separate run names; the real runs are untouched.
cd /home/ubuntu/video/visual_reasoning/harness
set -a; . ~/.secrets/deepseek.env; set +a
export VT_SANDBOX_HIDE=/mnt/video/vtdev VT_DSH_HOME=/mnt/video/dsh_home
.venv/bin/python run_eval.py --dataset ../datasets/vstat --runs ../runs --name diag_bare_q276 --workers 1 --index 276 \
  2>&1 | tee ../runs/diag_bare_q276.log &
.venv/bin/python run_eval.py --dataset ../datasets/vstat --runs ../runs --name diag_v5_q20 --workers 1 --index 20 \
  --vtools --overview --origins --reconcile --speech-overview 2>&1 | tee ../runs/diag_v5_q20.log &
wait
echo DIAGDONE
