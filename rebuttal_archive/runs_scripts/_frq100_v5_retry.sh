#!/usr/bin/env bash
# Rerun the vstat_ytnum100_vtools_v05_01 questions that failed on DeepSeek TRANSPORT errors. Cause (found 2026-11-12):
# dsh reused cached DeepSeek file IDs (dsh_home/llm-deepseek/files-v3.json) for overview images identical to ones uploaded
# in the YouTube-86 run; DeepSeek no longer had those files. The cache was moved aside at 06:17 UTC.
# Waits for the single-question rerun of 276 to end, then resumes v5 (only questions without a completed answer).
cd /home/ubuntu/video/visual_reasoning/harness
while pgrep -f "run_eval.py.*vstat_ytnum100_vtools_v05_01.*--index 276$" >/dev/null; do sleep 30; done
set -a; . ~/.secrets/deepseek.env; set +a
export VT_SANDBOX_HIDE=/mnt/video/vtdev VT_DSH_HOME=/mnt/video/dsh_home
.venv/bin/python run_eval.py --dataset ../datasets/vstat --runs ../runs --name vstat_ytnum100_vtools_v05_01 --workers 12 \
  --vtools --overview --origins --reconcile --speech-overview --index 20 --index 30 --index 34 --index 38 --index 39 --index 42 --index 43 --index 45 --index 77 --index 83 --index 141 --index 253 --index 256 --index 267 --index 270 --index 276 --index 288 --index 290 --index 297 --index 299 --index 301 --index 303 --index 304 --index 306 --index 312 --index 323 --index 326 --index 330 --index 338 --index 343 --index 444 --index 446 --index 448 --index 449 --index 673 --index 697 --index 700 --index 715 --index 717 --index 722 --index 782 --index 796 --index 799 --index 801 --index 818 --index 830 --index 845 --index 851 --index 854 --index 880 --index 885 --index 895 --index 1027 --index 1028 --index 1029 --index 1030 --index 1033 --index 1035 --index 1038 --index 1042 --index 1044 --index 1049 --index 1053 --index 1057 --index 1061 --index 1063 --index 1066 --index 1084 --index 1085 --index 1087 --index 1090 --index 1092 --index 1093 --index 1094 --index 1096 --index 1098 --index 1100 --index 1103 --index 1105 --index 1108 --index 1110 --index 1113 --index 1119 --index 1169 --index 1204 --index 1221 --index 1244 --index 1248 --index 1252 --index 1256 --index 1260 --index 1377 --index 1385 --index 1389 --index 1399 --index 1417 --index 1419 --index 1434 --index 1440 --index 1455 2>&1 | tee -a ../runs/vstat_ytnum100_vtools_v05_01.log
.venv/bin/python score.py ../runs/vstat_ytnum100_vtools_v05_01 2>&1 | tee -a ../runs/vstat_ytnum100_vtools_v05_01.log
