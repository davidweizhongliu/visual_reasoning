#!/usr/bin/env bash
# 2026-12-05 ~13:05 UTC: Sol (gpt-6.1-sol) reruns with Sol's OWN text-only plans (runs/_sol_plans.json), main 444, no
# check turn, first run only. Replaces _sol_chain.sh / _sol_chain2.sh. Order (the user): after the Argon overlay finish via
# Vertex, which gets the whole machine first. Then each arm is split across two routes, run concurrently, 48 agents total:
#   - OpenRouter (NATIVE_CODEX_ROUTE=openrouter: openai/gpt-6.1-sol, the same catalog entry but for the slug, Responses API;
#     tested 13:00: no rate-limit headers, a 162 MB request accepted): 40 agents, 5 of every 6 unanswered questions per
#     set, into *_or run folders;
#   - the user's OpenAI key (--openai-direct; org cap 1M TPM, the account max): 8 agents, 1 of every 6, into the
#     original folders. Same model, plans, harness, flags; scoring merges each pair of folders.
# Job files: _sol_{T,ovl}_jobs_{direct,or}.json (from the questions unanswered at 13:05). Codex request/stream retries
# 100 on both routes (transport only). Each smoke must show 0 errors, own plans, the right route and real tool use.
# OpenRouter credit guard: _sol_or_guard.sh (tmux solorguard) stops the OpenRouter process by PID below $3 credit.
R=/mnt/video/visual_reasoning/runs; H=/mnt/video/vr_native/harness
S=/mnt/video/visual_reasoning/scripts/runs/_native.sh; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
while ps -eo args | grep -qE "^bash $R/_(argon_ovl_vertex|plan_agent_finish|plan_agent_shared_nolimit)\.sh"; do sleep 60; done
while pgrep -f "run_eval.py --jobs" >/dev/null || ps -eo args | grep -qE "/mnt/video/vr_(native|native_ovl|ablation)/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
echo "GPUs free, starting Sol $(date -u)"

source ~/.secrets/openai.env; export OPENAI_API_KEY
source ~/.secrets/openrouter.env; export OPENROUTER_API_KEY
export VT_RUNS=$R VT_SERVERS_PER_GPU=3
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs

smoke_ok() {   # $1 smoke name prefix, $2 expected route text in run.json
  for n in a b; do
    grep -q "${1}_$n: .* 0 errors" $R/$1.log || { echo "smoke $n: errors: stop"; return 1; }
    grep -q '"plan_source": "own (--plan-file)"' $R/${1}_$n/run.json || { echo "smoke $n: not own plan: stop"; return 1; }
    grep -qF "$2" $R/${1}_$n/run.json || { echo "smoke $n: not the expected route: stop"; return 1; }
    c=$(cat $R/${1}_$n/traces/q*/stdout.jsonl 2>/dev/null | grep -c '"type":"command_execution"')
    [ "$c" -gt 0 ] || { echo "smoke $n: no tool calls (blind answer): stop"; return 1; }
    echo "smoke $n: $c tool-call events"
  done
}

# 1. text arm (vr_native): one set of shared JSON vt servers on all 4 GPUs (12), used by both routes
export VT_GPUS=0,1,2,3
rm -f $R/_vt_servers_sol.json
(cd $H && .venv/bin/python vt_shared_servers.py $R/_vt_servers_sol.json > $R/_vt_servers_sol.log 2>&1) &
until [ -s $R/_vt_servers_sol.json ]; do sleep 5; done
echo "shared vt servers: $(cat $R/_vt_servers_sol.json)"
runT() { AGENT=codex MODEL=gpt-6.1-sol V5=1 SERVERS=$R/_vt_servers_sol.json bash $S --plan-file $R/_sol_plans.json --no-check "$@"; }
NATIVE_CODEX_ROUTE=openrouter NAME=dev_native_sol_ownplan_or_smoke WORKERS=2 runT --jobs $R/_sol_T_or_smoke_jobs.json
smoke_ok dev_native_sol_ownplan_or_smoke 'openrouter.ai/api/v1 (NATIVE_CODEX_ROUTE=openrouter)' || exit 1
echo "text OpenRouter smoke OK $(date -u)"     # the direct-key text smoke passed at 11:22 (dev_native_sol_ownplan_smoke)
NATIVE_CODEX_ROUTE=openrouter NAME=_sol_T_or_shared WORKERS=40 runT --jobs $R/_sol_T_jobs_or.json &
ORPID=$!
NAME=_sol_T_direct_shared WORKERS=8 runT --openai-direct --jobs $R/_sol_T_jobs_direct.json
wait $ORPID
echo "SOL T DONE $(date -u)"
P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_sol.json"); [ -n "$P" ] && kill $P
while ps -eo args | grep -qE "/mnt/video/vr_native/harness/\.venv/bin/python -m vtools\.server"; do sleep 5; done

# 2. overlay arm (vr_native_ovl): each process starts its own overlay vt servers, so the GPUs are split:
#    OpenRouter GPUs 0-2 (9 servers, 40 agents), direct key GPU 3 (3 servers, 8 agents)
export NO_CHECK=1
runO() { AGENT=codex MODEL=gpt-6.1-sol bash $SO --plan-file $R/_sol_plans.json "$@"; }
VT_GPUS=0,1,2 NATIVE_CODEX_ROUTE=openrouter NAME=dev_native_sol_ovlown_or_smoke WORKERS=2 runO --jobs $R/_sol_ovl_or_smoke_jobs.json
smoke_ok dev_native_sol_ovlown_or_smoke '"codex_route": "openrouter"' || exit 1
VT_GPUS=3 NAME=dev_native_sol_ovlown_smoke WORKERS=2 runO --openai-direct --jobs $R/_sol_ovl_smoke_jobs.json
smoke_ok dev_native_sol_ovlown_smoke '"codex_route": "openai-direct"' || exit 1
for n in dev_native_sol_ovlown_or_smoke_a dev_native_sol_ovlown_or_smoke_b dev_native_sol_ovlown_smoke_a dev_native_sol_ovlown_smoke_b; do
  grep -q '"observation": "overlay"' $R/$n/run.json || { echo "$n: not overlay: stop"; exit 1; }; done
echo "overlay smokes OK $(date -u)"
VT_GPUS=0,1,2 NATIVE_CODEX_ROUTE=openrouter NAME=_sol_ovl_or_shared WORKERS=40 runO --jobs $R/_sol_ovl_jobs_or.json &
ORPID=$!
VT_GPUS=3 NAME=_sol_ovl_direct_shared WORKERS=8 runO --openai-direct --jobs $R/_sol_ovl_jobs_direct.json
wait $ORPID
echo "SOL OVERLAY DONE $(date -u)"
