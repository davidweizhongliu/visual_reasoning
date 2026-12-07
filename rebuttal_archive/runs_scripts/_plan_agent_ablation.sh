#!/usr/bin/env bash
# 2026-12-04: plan ablation (pre-registered: /mnt/video/paper/preregistration_planagent_20261204.md, sha256 35f56784...).
# The question plan is made by a DeepSeek agent that watches the video (--plan-agent) instead of a text-only call.
# Sealed worktree /mnt/video/vr_ablation (ea4ee5a + runs/_plan_agent_ablation.diff). One run per set, one L40 each,
# 3 vt servers per GPU, 12 agents per run. No check turn (no --reconcile; pre-registration). Usage: _plan_agent_ablation.sh <vi|ytnum|yt|selfrec>
export PATH=$HOME/.nvm/versions/node/v26.13.0/bin:$HOME/.local/bin:$PATH     # Node 26.13.0 (npx runs dsh)
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home VT_SERVERS_PER_GPU=3 VT_SERVER_MEMORY_MAX=20G
# 12 vt servers: cap torch/BLAS/OpenCV threads (uncapped, each server took ~124 threads and load hit ~600); speed only.
# Agents keep run_eval's own cap (OMP/BLAS 1); OpenCV in agents is capped at 8 by this too.
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 OPENCV_FOR_THREADS_NUM=8
HIDE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_native:/mnt/video/vr_native_ovl:/mnt/video/paper:/mnt/video/smoke_runs:/mnt/video/vr_repo_cleanup
R=/mnt/video/visual_reasoning/runs; SC=/mnt/video/visual_reasoning/harness; DS=/mnt/video/visual_reasoning/datasets
FZ=/mnt/video/visual_reasoning/scripts/evaluation/frozen_samples
sample() { python3 -c "import json; print(' '.join(f'--index {i}' for i in sorted(json.load(open('$FZ/$1.json'))['indices'])))"; }
case "$1" in
  vi)      GPU=0; N=vi144_vtools_v05planagent_01;      D=$DS/video_index_v1_1; SEL="--all" ;;
  ytnum)   GPU=1; N=vstat_ytnum100_v05planagent_01;    D=$DS/vstat; SEL=$(sample vstat_youtube_numeric100) ;;
  yt)      GPU=2; N=vstat_yt100_v05planagent_01;       D=$DS/vstat; SEL=$(sample vstat_youtube100) ;;
  selfrec) GPU=3; N=vstat_selfrec100_v05planagent_01;  D=$DS/vstat; SEL=$(sample vstat_selfrecorded100) ;;
  *) echo "usage: $0 vi|ytnum|yt|selfrec"; exit 2 ;;
esac
cd /mnt/video/vr_ablation/harness && VT_GPUS=$GPU VT_SANDBOX_HIDE=$HIDE .venv/bin/python run_eval.py \
  --dataset $D --runs $R --name $N --workers 12 \
  --vtools --overview --origins --speech-overview --plan-agent $SEL 2>&1 | tee -a $R/$N.log
$SC/.venv/bin/python $SC/score.py $R/$N 2>&1 | tee -a $R/$N.log
echo "$N finished $(date -u)" | tee -a $R/$N.log
