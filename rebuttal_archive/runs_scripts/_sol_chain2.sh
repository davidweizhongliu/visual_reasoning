#!/usr/bin/env bash
# 2026-12-05: Sol (gpt-6.1-sol) reruns with Sol's OWN text-only plans (runs/_sol_plans.json; the old Sol runs used
# DeepSeek's cached plans), through the OpenAI API directly with the user's own key (native.py --openai-direct; the
# Kaggle key expires 10:25 UTC). Main 444 only, no check turn, first run only. Chained (the user: chaining for now):
#   waits for the Argon overlay launcher, the DeepSeek plan-agent resume and the Argon overlay finish (OpenRouter) to end and their vt servers to stop, then
#   1. text arm: smoke (HSS q2, q3) -> *_native_gpt61sol_v5ownplan (4 sets, one queue, 48 agents, 12 shared vt servers)
#   2. overlay arm: smoke -> *_native_gpt61sol_ovlownplan (4 sets, one queue, 48 agents, 12 overlay vt servers)
# 2026-12-05 12:30 UTC (_sol_chain2.sh, copy of _sol_chain.sh): the first launch (11:22) failed on OpenAI's org rate limit
# (1,000,000 TPM for gpt-6.1-sol, the account's max): 48 agents x 0.3-1M tokens/question; Codex gave up after 5 reconnects,
# 17 rows = rate-limit API failures, moved to predictions_ratelimit_20261205.jsonl and redone. Changes: Sol runs 8 agents
# (the TPM cap sets throughput either way), Codex request/stream retries 100 on the direct route (native.py), and the
# chain waits for the DeepSeek plan-agent finish and the Argon overlay finish via Vertex (the user: Argon first). The
# text smoke already passed (11:22, kept). 12:40 UTC: runs CONCURRENTLY with Argon (user): Sol on GPU 3 only
# (3 vt servers, 8 agents), Argon on GPUs 0-2 (9 servers, 40 agents); waits for the DeepSeek finish only.
# Each smoke must show 0 errors, own plans, the direct OpenAI route, and real tool use (a broken Codex catalog entry
# makes the model answer blind with no tools).
R=/mnt/video/visual_reasoning/runs; H=/mnt/video/vr_native/harness
S=/mnt/video/visual_reasoning/scripts/runs/_native.sh; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
while ps -eo args | grep -qE "^bash $R/_(plan_agent_finish|plan_agent_shared_nolimit)\.sh"; do sleep 60; done
while pgrep -f "run_eval.py --jobs" >/dev/null || ps -eo args | grep -qE "/mnt/video/vr_ablation/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
sleep 120   # let Argon start its servers on GPUs 0-2 first
echo "GPUs free, starting Sol $(date -u)"

source ~/.secrets/openai.env; export OPENAI_API_KEY      # the wrappers keep it; native.py hands it to Codex only
export VT_GPUS=3 VT_RUNS=$R VT_SERVERS_PER_GPU=3
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs

smoke_ok() {   # $1 smoke name prefix, $2 expected route text in run.json
  for n in a b; do
    grep -q "${1}_$n: .* 0 errors" $R/$1.log || { echo "smoke $n: errors: stop"; return 1; }
    grep -q '"plan_source": "own (--plan-file)"' $R/${1}_$n/run.json || { echo "smoke $n: not own plan: stop"; return 1; }
    grep -q "$2" $R/${1}_$n/run.json || { echo "smoke $n: not the direct OpenAI route: stop"; return 1; }
    c=$(cat $R/${1}_$n/traces/q*/stdout.jsonl 2>/dev/null | grep -c '"type":"command_execution"')
    [ "$c" -gt 0 ] || { echo "smoke $n: no tool calls (blind answer): stop"; return 1; }
    echo "smoke $n: $c tool-call events"
  done
}

# 1. text arm (vr_native), shared JSON vt servers
rm -f $R/_vt_servers_sol.json
(cd $H && .venv/bin/python vt_shared_servers.py $R/_vt_servers_sol.json > $R/_vt_servers_sol.log 2>&1) &
until [ -s $R/_vt_servers_sol.json ]; do sleep 5; done
echo "shared vt servers: $(cat $R/_vt_servers_sol.json)"
runT() { AGENT=codex MODEL=gpt-6.1-sol V5=1 SERVERS=$R/_vt_servers_sol.json bash $S --openai-direct --plan-file $R/_sol_plans.json --no-check "$@"; }
NAME=dev_native_sol_ownplan_smoke WORKERS=2 runT --jobs $R/_sol_T_smoke_jobs.json
smoke_ok dev_native_sol_ownplan_smoke 'api.openai.com/v1 (--openai-direct)' || exit 1
echo "text smoke OK $(date -u)"
NAME=_sol_T_shared WORKERS=8 runT --jobs $R/_sol_T_jobs.json
echo "SOL T DONE $(date -u)"
P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_sol.json"); [ -n "$P" ] && kill $P
while ps -eo args | grep -qE "/mnt/video/vr_native/harness/\.venv/bin/python -m vtools\.server"; do sleep 5; done

# 2. overlay arm (vr_native_ovl), its own overlay vt servers
export NO_CHECK=1
runO() { AGENT=codex MODEL=gpt-6.1-sol bash $SO --openai-direct --plan-file $R/_sol_plans.json "$@"; }
NAME=dev_native_sol_ovlown_smoke WORKERS=2 runO --jobs $R/_sol_ovl_smoke_jobs.json
smoke_ok dev_native_sol_ovlown_smoke '"codex_route": "openai-direct"' || exit 1
for n in a b; do grep -q '"observation": "overlay"' $R/dev_native_sol_ovlown_smoke_$n/run.json || { echo "smoke $n: not overlay: stop"; exit 1; }; done
echo "overlay smoke OK $(date -u)"
NAME=_sol_ovl_shared WORKERS=8 runO --jobs $R/_sol_ovl_jobs.json
echo "SOL OVERLAY DONE $(date -u)"
