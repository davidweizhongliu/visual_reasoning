#!/usr/bin/env bash
# 2026-12-05 ~18:50 UTC (the user): Vertex caps gemini-4-argon at 5M input tokens/min for this project; 48 Argon agents
# need ~6.3M/min (measured over 1,112 sessions), so Vertex throttled from 18:30. The user: drop Argon to 36 agents and let
# Sol take the other 12.
# GPU memory decides the split (a vt server holds ~11.5 GB; 3 per L40 is the most that fits):
#   Argon overlay:  GPUs 0-2, 9 servers, 36 agents (same settings as _argon_ovl_vertex.sh; its smoke passed 18:06)
#   Sol overlay now: GPU 3, 3 servers: 8 agents on the OpenAI key (2 servers) + 4 on OpenRouter (1 server)
#   when Argon ends: 36 more Sol OpenRouter agents on GPUs 0-2 -> Sol at 40 OpenRouter + 8 direct, as planned.
# The two Sol OpenRouter processes share one job file through NATIVE_CLAIM=1 (native.py _claim: a question is run by
# exactly one process). Scheduling only; answers unaffected. Each step waits only for GPUs, never for another model's
# success. No time limit, own plans, no check turn.
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs

# --- Argon, 36 agents, GPUs 0-2
curl -s -o /dev/null http://127.0.0.1:47900/v1beta/models/x || { echo "Vertex relay not running"; }
( NATIVE_GEMINI_ROUTE=vertex VT_GPUS=0,1,2 VT_SERVERS_PER_GPU=3 VT_SCREEN_MODEL=gemini-4-argon \
  AGENT=gemini MODEL=gemini-4-argon NAME=_argon_ovl_vertex_shared36 WORKERS=36 \
  bash $SO --plan-file $R/_argon_plans.json --jobs $R/_argon_ovl_jobs.json
  echo "ARGON OVERLAY DONE $(date -u)" ) &
APID=$!
echo "Argon started (36 agents, GPUs 0-2) $(date -u)"

# --- Sol, GPU 3
source ~/.secrets/openai.env; export OPENAI_API_KEY
source ~/.secrets/openrouter.env; export OPENROUTER_API_KEY
runO() { AGENT=codex MODEL=gpt-6.1-sol bash $SO --plan-file $R/_sol_plans.json "$@"; }
smoke_ok() {   # $1 smoke name prefix, $2 expected route text in run.json
  for n in a b; do
    grep -q "${1}_$n: .* 0 errors" $R/$1.log || { echo "smoke $n: errors: stop"; return 1; }
    grep -q '"plan_source": "own (--plan-file)"' $R/${1}_$n/run.json || { echo "smoke $n: not own plan: stop"; return 1; }
    grep -qF "$2" $R/${1}_$n/run.json || { echo "smoke $n: not the expected route: stop"; return 1; }
    grep -q '"observation": "overlay"' $R/${1}_$n/run.json || { echo "smoke $n: not overlay: stop"; return 1; }
    c=$(cat $R/${1}_$n/traces/q*/stdout.jsonl 2>/dev/null | grep -c '"type":"command_execution"')
    [ "$c" -gt 0 ] || { echo "smoke $n: no tool calls (blind answer): stop"; return 1; }
    echo "smoke $n: $c tool-call events"
  done
}
[ -e _sol_ovl_or_smoke_jobs.json ] || mv _sol_ovl_or_smoke_jobs.json.hold _sol_ovl_or_smoke_jobs.json
VT_GPUS=3 VT_SERVERS_PER_GPU=1 NATIVE_CODEX_ROUTE=openrouter NAME=dev_native_sol_ovlown_or_smoke WORKERS=2 runO --jobs $R/_sol_ovl_or_smoke_jobs.json
smoke_ok dev_native_sol_ovlown_or_smoke '"codex_route": "openrouter"' || { echo "SOL OR SMOKE FAILED"; wait $APID; exit 1; }
VT_GPUS=3 VT_SERVERS_PER_GPU=1 NAME=dev_native_sol_ovlown_smoke WORKERS=2 runO --openai-direct --jobs $R/_sol_ovl_smoke_jobs.json
smoke_ok dev_native_sol_ovlown_smoke '"codex_route": "openai-direct"' || { echo "SOL DIRECT SMOKE FAILED"; wait $APID; exit 1; }
echo "Sol overlay smokes OK $(date -u)"
NATIVE_CLAIM=1 VT_GPUS=3 VT_SERVERS_PER_GPU=2 NAME=_sol_ovl_direct_shared WORKERS=8 runO --openai-direct --jobs $R/_sol_ovl_jobs_direct.json &
DPID=$!
NATIVE_CLAIM=1 VT_GPUS=3 VT_SERVERS_PER_GPU=1 NATIVE_CODEX_ROUTE=openrouter NAME=_sol_ovl_or_shared WORKERS=4 runO --jobs $R/_sol_ovl_jobs_or.json &
OPID=$!
echo "Sol started: 8 direct + 4 OpenRouter on GPU 3 $(date -u)"

# --- when Argon ends and GPUs 0-2 are free: 36 more Sol OpenRouter agents
wait $APID
until [ "$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1<3 && $2>2000' | wc -l)" = 0 ]; do sleep 10; done
echo "GPUs 0-2 free, Sol OpenRouter +36 $(date -u)"
NATIVE_CLAIM=1 VT_GPUS=0,1,2 VT_SERVERS_PER_GPU=3 NATIVE_CODEX_ROUTE=openrouter NAME=_sol_ovl_or_shared_b WORKERS=36 runO --jobs $R/_sol_ovl_jobs_or.json
wait $OPID $DPID
echo "SOL OVERLAY DONE $(date -u)"
