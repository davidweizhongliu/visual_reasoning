#!/usr/bin/env bash
# Video-Index v1.1, all 144: v5 with the overlay observation format (ablation copy /mnt/video/vr_ablation, branch
# ablation-observation). Same flags as runs/vi144_vtools_v05 plus --observation overlay.
cd /mnt/video/vr_ablation/harness
set -a; . ~/.secrets/deepseek.env; set +a
export VT_DSH_HOME=/mnt/video/dsh_home
# the ablation copy's repo has no datasets/ folder of its own: hide the real one (all answer keys) and the old copy
export VT_SANDBOX_HIDE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets
.venv/bin/python run_eval.py --dataset /mnt/video/visual_reasoning/datasets/video_index_v1_1 \
  --runs /mnt/video/visual_reasoning/runs --name vi144_vtools_v05ovl_01 --workers 12 \
  --vtools --overview --origins --reconcile --speech-overview --observation overlay --all \
  2>&1 | tee -a /mnt/video/visual_reasoning/runs/vi144_vtools_v05ovl_01.log
/mnt/video/visual_reasoning/harness/.venv/bin/python /mnt/video/visual_reasoning/harness/score.py \
  /mnt/video/visual_reasoning/runs/vi144_vtools_v05ovl_01 2>&1 | tee -a /mnt/video/visual_reasoning/runs/vi144_vtools_v05ovl_01.log
