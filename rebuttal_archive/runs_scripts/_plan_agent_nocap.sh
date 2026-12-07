#!/usr/bin/env bash
# 2026-12-06 (user: "Just rerun the 50"): rerun the 49 DeepSeek video-plan questions whose planner was cut by the old 900 s
# planner cap (cap removed in vr_ablation run_eval.py; rows + traces moved aside as *_plancap900_20261206). Same flags,
# no time limit (--timeout 999999), 12 workers, 4 vt servers (1 per L40, beside the Argon run).
# (from _plan_agent_shared.sh:)
# all four runs, longest video first, 48 workers over 12 vt servers (3 per L40). Same flags and run folders as
# _plan_agent_ablation.sh (finished questions are kept); speed only. Pre-registration: amendment of 2026-12-05.
export PATH=$HOME/.nvm/versions/node/v26.13.0/bin:$HOME/.local/bin:$PATH
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home VT_SERVERS_PER_GPU=1 VT_SERVER_MEMORY_MAX=20G VT_GPUS=0,1,2,3
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 OPENCV_FOR_THREADS_NUM=8
HIDE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_native:/mnt/video/vr_native_ovl:/mnt/video/paper:/mnt/video/smoke_runs:/mnt/video/vr_repo_cleanup:/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs   # 2026-12-05: + every cached text-plan copy and the volume HF dataset caches (planners read the plan caches)
R=/mnt/video/visual_reasoning/runs; SC=/mnt/video/visual_reasoning/harness
cd /mnt/video/vr_ablation/harness && VT_SANDBOX_HIDE=$HIDE .venv/bin/python run_eval.py --jobs $R/_plan_agent_nocap_jobs.json \
  --runs $R --workers 12 --timeout 999999 --vtools --overview --origins --speech-overview --plan-agent 2>&1 | tee -a $R/_plan_agent_nocap.log
for N in vi144_vtools_v05planagent_01 vstat_ytnum100_v05planagent_01 vstat_yt100_v05planagent_01 vstat_selfrec100_v05planagent_01; do
  $SC/.venv/bin/python $SC/score.py $R/$N 2>&1 | tee -a $R/$N.log
done
echo "no-cap planner rerun finished $(date -u)" | tee -a $R/_plan_agent_nocap.log
