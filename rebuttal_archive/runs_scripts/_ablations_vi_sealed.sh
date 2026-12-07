#!/usr/bin/env bash
# Sealed ablations (2026-11-13): agents reach vt / the models only through their arm's commands (no vtools code, no
# model environment in the sandbox). DeepSeek, v5 flags, 12 workers per run, 2 runs at a time:
#   1. VSTAT YouTube numeric 100: overlays (Claim B) + flat model tools (Claim A)
#   2. Video-Index 144:          overlays + flat model tools
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home
BASE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_native   # run_eval adds vtools/.venv/other worktrees
R=/mnt/video/visual_reasoning/runs; SC=/mnt/video/visual_reasoning/harness
FLAGS="--workers 24 --vtools --overview --origins --reconcile --speech-overview"
ovl()    { ( cd /mnt/video/vr_ablation/harness && VT_SANDBOX_HIDE=$BASE .venv/bin/python run_eval.py --dataset $1 --runs $R --name $2 $FLAGS --observation overlay "${@:3}" 2>&1 | tee -a $R/$2.log; $SC/.venv/bin/python $SC/score.py $R/$2 2>&1 | tee -a $R/$2.log ); }
models() { ( cd /mnt/video/vr_ablation_tools/harness && VT_SANDBOX_HIDE=$BASE .venv/bin/python run_eval.py --dataset $1 --runs $R --name $2 $FLAGS --tools models "${@:3}" 2>&1 | tee -a $R/$2.log; $SC/.venv/bin/python $SC/score.py $R/$2 2>&1 | tee -a $R/$2.log ); }
VS=/mnt/video/visual_reasoning/datasets/vstat; VI=/mnt/video/visual_reasoning/datasets/video_index_v1_1
ovl $VI vi144_vtools_v05ovl_02 --all & models $VI vi144_vtools_v05models_02 --all & wait
echo "VI sealed ablations done at $(date -u)"
