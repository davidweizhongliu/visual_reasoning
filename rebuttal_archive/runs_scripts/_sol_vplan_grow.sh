#!/usr/bin/env bash
# 2026-12-06 (the user: Sol should take the other slots once Argon is done): when the Argon overlay launcher has ended
# and its vt servers are gone, add 30 OpenRouter agents to Sol's video-plan run on the SAME job file
# (_sol_vplan_jobs_or.json). NATIVE_CLAIM=1 in both launches: a question is run by exactly one process. 8 more vt
# servers (2 per GPU) from vr_native. Only starts if the main Sol launch is running (smokes passed). Scheduling only:
# same flags as the main launch (own video-watching plans, no check turn, no time limit).
R=/mnt/video/visual_reasoning/runs; H=/mnt/video/vr_native/harness; S=/mnt/video/visual_reasoning/scripts/runs/_native.sh
cd $R
until [ -e $R/_sol_vplan_main_started ]; do sleep 60; done
while pgrep -f "native.py .*--name _argon_ovl_vertex_shared30b" >/dev/null; do sleep 60; done
while pgrep -f "/mnt/video/vr_native_ovl/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 10; done
pgrep -f "native.py .*--name _sol_vplan_or_shared" >/dev/null || { echo "main Sol OpenRouter launch not running: nothing to grow $(date -u)"; exit 0; }
echo "Argon done, growing Sol video-plan by 30 OpenRouter agents $(date -u)"
source ~/.secrets/openrouter.env; export OPENROUTER_API_KEY
export VT_GPUS=0,1,2,3 VT_RUNS=$R VT_SERVERS_PER_GPU=2 NATIVE_CLAIM=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/vr_native_tools/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs
rm -f $R/_vt_servers_solvplan_grow.json
(cd $H && .venv/bin/python vt_shared_servers.py $R/_vt_servers_solvplan_grow.json > $R/_vt_servers_solvplan_grow.log 2>&1) &
until [ -s $R/_vt_servers_solvplan_grow.json ]; do sleep 5; done
NATIVE_CODEX_ROUTE=openrouter AGENT=codex MODEL=gpt-6.1-sol V5=1 SERVERS=$R/_vt_servers_solvplan_grow.json NAME=_sol_vplan_or_grow WORKERS=30 \
  bash $S --plan-agent --no-check --jobs $R/_sol_vplan_jobs_or.json
echo "SOL VPLAN GROW DONE $(date -u)"
P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_solvplan_grow.json"); [ -n "$P" ] && kill $P
