#!/usr/bin/env bash
# vstat_mcq50: bare, then v5 (same flags as the reported Video-Index run), one after the other.
cd /home/ubuntu/video/visual_reasoning/harness
set -a; . ~/.secrets/deepseek.env; set +a
export VT_SANDBOX_HIDE=/mnt/video/vtdev
.venv/bin/python run_eval.py --dataset ../datasets/vstat --runs ../runs --name vstat50_bare_01 --workers 12 --index 293 --index 296 --index 300 --index 340 --index 348 --index 363 --index 375 --index 378 --index 384 --index 452 --index 463 --index 465 --index 476 --index 482 --index 498 --index 506 --index 515 --index 521 --index 526 --index 550 --index 554 --index 578 --index 590 --index 601 --index 620 --index 652 --index 661 --index 679 --index 810 --index 836 --index 838 --index 886 --index 928 --index 943 --index 946 --index 966 --index 983 --index 994 --index 999 --index 1005 --index 1006 --index 1016 --index 1018 --index 1024 --index 1025 --index 1246 --index 1253 --index 1261 --index 1489 --index 1497 \
  2>&1 | tee -a ../runs/vstat50_bare_01.log
.venv/bin/python score.py ../runs/vstat50_bare_01 2>&1 | tee -a ../runs/vstat50_bare_01.log
echo "starting v5 at $(date -u)"
.venv/bin/python run_eval.py --dataset ../datasets/vstat --runs ../runs --name vstat50_vtools_v05_01 --workers 12 \
  --vtools --overview --origins --reconcile --speech-overview --index 293 --index 296 --index 300 --index 340 --index 348 --index 363 --index 375 --index 378 --index 384 --index 452 --index 463 --index 465 --index 476 --index 482 --index 498 --index 506 --index 515 --index 521 --index 526 --index 550 --index 554 --index 578 --index 590 --index 601 --index 620 --index 652 --index 661 --index 679 --index 810 --index 836 --index 838 --index 886 --index 928 --index 943 --index 946 --index 966 --index 983 --index 994 --index 999 --index 1005 --index 1006 --index 1016 --index 1018 --index 1024 --index 1025 --index 1246 --index 1253 --index 1261 --index 1489 --index 1497 2>&1 | tee -a ../runs/vstat50_vtools_v05_01.log
.venv/bin/python score.py ../runs/vstat50_vtools_v05_01 2>&1 | tee -a ../runs/vstat50_vtools_v05_01.log
