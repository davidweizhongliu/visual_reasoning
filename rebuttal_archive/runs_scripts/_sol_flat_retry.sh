#!/usr/bin/env bash
# 2026-12-06 03:05 UTC: Sol flat-tools - rerun the questions of the direct-key share that ended in API errors (q12, q42, q54:
# OpenAI org TPM cap 1M hit by 8 long VI sessions, Codex gave up after 100 reconnects; no answer was recorded, so these
# are first answers). Same settings as _sol_flat.sh (own plans, --tools models, no check turn, no time limit), direct key,
# 3 agents (well under the TPM cap), own vt servers from the native-tools worktree. Runs after _sol_flat.sh, before Argon.
R=/mnt/video/visual_reasoning/runs; H=/mnt/video/vr_native_tools/harness; S=/mnt/video/visual_reasoning/scripts/runs/_native_tools.sh
cd $R
while ps -eo args | grep -qE "^bash $R/_sol_flat\.sh"; do sleep 30; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = 0 ]; do sleep 10; done
echo "starting Sol flat retry $(date -u)"
source ~/.secrets/openai.env; export OPENAI_API_KEY
export VT_GPUS=0,1,2 VT_RUNS=$R VT_SERVERS_PER_GPU=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/vr_native_tools/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs
rm -f $R/_vt_servers_solflat_retry.json
(cd $H && .venv/bin/python vt_shared_servers.py $R/_vt_servers_solflat_retry.json > $R/_vt_servers_solflat_retry.log 2>&1) &
until [ -s $R/_vt_servers_solflat_retry.json ]; do sleep 5; done
AGENT=codex MODEL=gpt-6.1-sol V5=1 SERVERS=$R/_vt_servers_solflat_retry.json NAME=_sol_flat_direct_retry WORKERS=3 \
  bash $S --plan-file $R/_sol_plans.json --no-check --tools models --openai-direct --jobs $R/_sol_flat_jobs_direct.json
# 2026-12-06 04:00: plus YT-numeric q854 of the OpenRouter share (its Codex session retried one OpenRouter request with
# doubling waits from 02:18, no progress after 02:34; stopped by PID at the user's OK -> API error row, no answer), same
# route as its share so the folder's run.json stays right
source ~/.secrets/openrouter.env; export OPENROUTER_API_KEY
NATIVE_CODEX_ROUTE=openrouter AGENT=codex MODEL=gpt-6.1-sol V5=1 SERVERS=$R/_vt_servers_solflat_retry.json NAME=_sol_flat_or_retry WORKERS=1 \
  bash $S --plan-file $R/_sol_plans.json --no-check --tools models --jobs $R/_sol_flat_jobs_or.json
echo "SOL FLAT RETRY DONE $(date -u)"
P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_solflat_retry.json"); [ -n "$P" ] && kill $P
