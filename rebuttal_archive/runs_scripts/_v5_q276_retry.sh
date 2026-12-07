#!/usr/bin/env bash
# Retry only question 276 of vstat_ytnum100_vtools_v05_01 (failed on DeepSeek TRANSPORT errors), to see if it passes now.
cd /home/ubuntu/video/visual_reasoning/harness
set -a; . ~/.secrets/deepseek.env; set +a
export VT_SANDBOX_HIDE=/mnt/video/vtdev VT_DSH_HOME=/mnt/video/dsh_home
.venv/bin/python run_eval.py --dataset ../datasets/vstat --runs ../runs --name vstat_ytnum100_vtools_v05_01 --workers 1 \
  --vtools --overview --origins --reconcile --speech-overview --index 276 2>&1 | tee -a ../runs/vstat_ytnum100_vtools_v05_01.log
