#!/usr/bin/env bash
# Tool-menu ablation smoke test: DeepSeek, v5 flags + --tools models (flat model commands), 2 Video-Index questions.
cd /mnt/video/vr_ablation_tools/harness
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home
export VT_SANDBOX_HIDE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_ablation:/mnt/video/vr_native
.venv/bin/python run_eval.py --dataset /mnt/video/visual_reasoning/datasets/video_index_v1_1 --runs "$VT_RUNS" \
  --name dev_vi_models_smoke --workers 2 --vtools --overview --origins --reconcile --speech-overview --tools models \
  --index 63 --index 10 2>&1 | tee -a "$VT_RUNS/dev_vi_models_smoke.log"
