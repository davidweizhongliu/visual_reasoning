#!/usr/bin/env bash
# v5 (frozen harness/) on Video-Index v1.1 with a model served through the Kaggle model proxy.
#   MODEL=anthropic/claude-haiku-5-5 NAME=vi144_v05_haiku55 [INDEX="--index 1"] runs/_vi_kaggle_model.sh
# Same flags as runs/vi144_vtools_v05 (DeepSeek), plus --route kaggle; question plans come from the shared cache.
cd /mnt/video/visual_reasoning/harness
set -a; . ~/.secrets/kaggle.env; set +a
export VR_LLM_MODEL="$MODEL" VT_DSH_HOME=/mnt/video/dsh_home VT_SANDBOX_HIDE=/mnt/video/vtdev
.venv/bin/python run_eval.py --dataset ../datasets/video_index_v1_1 --runs ../runs --name "$NAME" \
  --workers "${WORKERS:-12}" --route kaggle --vtools --overview --origins --reconcile --speech-overview ${INDEX:---all} \
  2>&1 | tee -a "../runs/$NAME.log"
.venv/bin/python score.py "../runs/$NAME" 2>&1 | tee -a "../runs/$NAME.log"
