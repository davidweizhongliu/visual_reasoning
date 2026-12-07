#!/usr/bin/env bash
# Redo the errored questions of the DeepSeek YouTube MCQ ablations (flat tools: q512, q515; overlays: q514).
# Rerunning a run by name skips finished questions and retries errored ones, so --index limits it to those.
cd /mnt/video/visual_reasoning/runs
export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh"; command -v npx >/dev/null || { echo "npx not found"; exit 1; }
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home
BASE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_native
R=/mnt/video/visual_reasoning/runs; SC=/mnt/video/visual_reasoning/harness; VS=/mnt/video/visual_reasoning/datasets/vstat
FLAGS="--workers 2 --vtools --overview --origins --reconcile --speech-overview"
( cd /mnt/video/vr_ablation_tools/harness && VT_SANDBOX_HIDE=$BASE .venv/bin/python run_eval.py --dataset $VS --runs $R --name vstat_yt100_v05models_01 $FLAGS --tools models --index 512 --index 515 2>&1 | tee -a $R/vstat_yt100_v05models_01.log ) &
( cd /mnt/video/vr_ablation/harness && VT_SANDBOX_HIDE=$BASE .venv/bin/python run_eval.py --dataset $VS --runs $R --name vstat_yt100_v05ovl_01 $FLAGS --observation overlay --index 514 2>&1 | tee -a $R/vstat_yt100_v05ovl_01.log ) &
wait
for r in vstat_yt100_v05models_01 vstat_yt100_v05ovl_01; do $SC/.venv/bin/python $SC/score.py $R/$r 2>&1 | tee -a $R/$r.log; done
echo "error redo done $(date -u)"
