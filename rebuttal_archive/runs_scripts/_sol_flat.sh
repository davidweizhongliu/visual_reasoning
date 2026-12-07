#!/usr/bin/env bash
# 2026-12-06 (the user): Sol (gpt-6.1-sol) tool-menu ablation (flat model commands instead of vt), in TEXT mode - Sol's
# best own-plan arm (pooled MRA text 74.3 vs overlay 73.4; per-model rule fixed before results). Worktree
# /mnt/video/vr_native_tools (branch native-tools = native-cli + ablation-actions 2fe188b flat tools; native.py --tools
# models). Identical to Sol's text own-plan run otherwise: own plans (_sol_plans.json), v5 overview, no check turn, no
# time limit, main 444, 12 shared vt servers (started from this worktree, so they serve the flat commands).
# Routes as before: OpenRouter 40 agents (5 of every 6 questions, *_flatown_or) + OpenAI key 8 agents (1 of 6, *_flatown).
R=/mnt/video/visual_reasoning/runs; H=/mnt/video/vr_native_tools/harness; S=/mnt/video/visual_reasoning/scripts/runs/_native_tools.sh
cd $R
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = 0 ]; do sleep 10; done
echo "GPUs free, starting Sol flat tools $(date -u)"
source ~/.secrets/openai.env; export OPENAI_API_KEY
source ~/.secrets/openrouter.env; export OPENROUTER_API_KEY
export VT_GPUS=0,1,2,3 VT_RUNS=$R VT_SERVERS_PER_GPU=3
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/vr_native_tools/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs

smoke_ok() {   # $1 smoke name prefix, $2 expected route text in run.json
  for n in a b; do
    d=$R/${1}_$n
    grep -q "${1}_$n: .* 0 errors" $R/$1.log || { echo "smoke $n: errors: stop"; return 1; }
    grep -q '"plan_source": "own (--plan-file)"' $d/run.json || { echo "smoke $n: not own plan: stop"; return 1; }
    grep -qF "$2" $d/run.json || { echo "smoke $n: not the expected route: stop"; return 1; }
    grep -q '"tools": "models"' $d/run.json || { echo "smoke $n: not the flat-tools arm: stop"; return 1; }
    grep -q 'sam3-video' $d/traces/q*/prompt.txt && ! grep -q 'vt --help' $d/traces/q*/prompt.txt || { echo "smoke $n: prompt is not the flat-tools prompt: stop"; return 1; }
    c=$(cat $d/traces/q*/stdout.jsonl 2>/dev/null | grep -c '"type":"command_execution"')
    [ "$c" -gt 0 ] || { echo "smoke $n: no tool calls (blind answer): stop"; return 1; }
    echo "smoke $n: $c tool-call events"
  done
}

rm -f $R/_vt_servers_solflat.json
(cd $H && .venv/bin/python vt_shared_servers.py $R/_vt_servers_solflat.json > $R/_vt_servers_solflat.log 2>&1) &
until [ -s $R/_vt_servers_solflat.json ]; do sleep 5; done
echo "shared vt servers (native-tools worktree): $(cat $R/_vt_servers_solflat.json)"
runF() { AGENT=codex MODEL=gpt-6.1-sol V5=1 SERVERS=$R/_vt_servers_solflat.json bash $S --plan-file $R/_sol_plans.json --no-check --tools models "$@"; }
NATIVE_CODEX_ROUTE=openrouter NAME=dev_native_sol_flat_or_smoke WORKERS=2 runF --jobs $R/_sol_flat_or_smoke_jobs.json
smoke_ok dev_native_sol_flat_or_smoke '(NATIVE_CODEX_ROUTE=openrouter)' || exit 1
NAME=dev_native_sol_flat_smoke WORKERS=2 runF --openai-direct --jobs $R/_sol_flat_smoke_jobs.json
smoke_ok dev_native_sol_flat_smoke 'api.openai.com/v1 (--openai-direct)' || exit 1
echo "Sol flat-tools smokes OK $(date -u)"
[ "${SMOKE_ONLY:-0}" = 1 ] && { P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_solflat.json"); [ -n "$P" ] && kill $P; echo "SMOKE ONLY: stop"; exit 0; }
NATIVE_CODEX_ROUTE=openrouter NAME=_sol_flat_or_shared WORKERS=40 runF --jobs $R/_sol_flat_jobs_or.json &
ORPID=$!
NAME=_sol_flat_direct_shared WORKERS=8 runF --openai-direct --jobs $R/_sol_flat_jobs_direct.json
wait $ORPID
echo "SOL FLAT DONE $(date -u)"
P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_solflat.json"); [ -n "$P" ] && kill $P
