#!/usr/bin/env bash
# 2026-11-27 (the user): a new sealed flat-tools (Claim A) run on Video-Index 144 with DeepSeek, to be the reported one.
# Same arm and flags as vi144_vtools_v05models_02 (runs/_ablations_sealed.sh); only speed settings differ: 2 L40s with
# 3 vt servers each (VT_SERVERS_PER_GPU, ported to ablation-actions) and 36 agents. Idle server: ~7 GB RAM, 11.5 GB VRAM.
export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh"   # Node 26.13.0 (npx runs the DeepSeek CLI)
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home VT_SERVERS_PER_GPU=3 VT_SERVER_MEMORY_MAX=20G
HIDE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_native:/mnt/video/vr_native_ovl:/mnt/video/paper
R=/mnt/video/visual_reasoning/runs; SC=/mnt/video/visual_reasoning/harness; N=vi144_vtools_v05models_03
cd /mnt/video/vr_ablation_tools/harness && VT_SANDBOX_HIDE=$HIDE .venv/bin/python run_eval.py \
  --dataset /mnt/video/visual_reasoning/datasets/video_index_v1_1 --runs $R --name $N --workers 36 \
  --vtools --overview --origins --reconcile --speech-overview --tools models --all 2>&1 | tee -a $R/$N.log
$SC/.venv/bin/python $SC/score.py $R/$N 2>&1 | tee -a $R/$N.log
echo "$N done $(date -u)"
