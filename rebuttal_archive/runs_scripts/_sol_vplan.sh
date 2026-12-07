#!/usr/bin/env bash
# 2026-12-06 ~05:40 UTC (the user: "yes please"): Sol (gpt-6.1-sol) video-watching-plan ablation, TEXT mode (Sol's best
# own-plan arm). vr_native native.py --plan-agent (Codex planner added 04:40: a Codex session of Sol that may watch the
# video writes the question plan; no vt for the planner; never DeepSeek's plan). Otherwise identical to Sol's text
# own-plan run: v5 overview, no check turn, no time limit (--timeout 0, planner too), main 444.
# Capacity now: Argon overlay holds 8 of 12 vt server slots -> 4 shared servers here (1 per GPU), 16 agents:
# OpenRouter 10 (5/6 of questions, *_vplanown_or) + OpenAI key 6 (1/6, *_vplanown; 1M TPM cap).
# NATIVE_CLAIM=1 so a second OpenRouter launch can join when Argon ends (runs/_sol_vplan_grow.sh).
# Smoke first (HSS q2/q3 on each route); stops unless: 0 errors, plan_source = --plan-agent, a plan came from the
# planner and is the plan the overview used, the planner ran commands, the answer session made tool calls, right route.
R=/mnt/video/visual_reasoning/runs; H=/mnt/video/vr_native/harness; S=/mnt/video/visual_reasoning/scripts/runs/_native.sh
cd $R
source ~/.secrets/openai.env; export OPENAI_API_KEY
source ~/.secrets/openrouter.env; export OPENROUTER_API_KEY
export VT_GPUS=0,1,2,3 VT_RUNS=$R VT_SERVERS_PER_GPU=1 NATIVE_CLAIM=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/vr_native_tools/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs

smoke_ok() {   # $1 smoke name prefix, $2 expected route text in run.json
  for n in a b; do
    d=$R/${1}_$n
    grep -q "${1}_$n: .* 0 errors" $R/$1.log || { echo "smoke $n: errors: stop"; return 1; }
    grep -q '"plan_source": "own agent that may watch the video (--plan-agent)"' $d/run.json || { echo "smoke $n: not --plan-agent: stop"; return 1; }
    grep -q '"no_check": true' $d/run.json || { echo "smoke $n: check turn on: stop"; return 1; }
    grep -qF "$2" $d/run.json || { echo "smoke $n: not the expected route: stop"; return 1; }
    pj=$(ls $d/traces/q*/plan/plan.json 2>/dev/null | head -1)
    [ -n "$pj" ] || { echo "smoke $n: no planner trace: stop"; return 1; }
    python3 - "$pj" "$(dirname $(dirname $pj))/overview_log.txt" <<'PY' || { echo "smoke $n: planner plan missing or not used: stop"; return 1; }
import json, sys
p = json.load(open(sys.argv[1]))['plan']
l = open(sys.argv[2]).readline()
assert p and p.get('things') is not None, 'planner gave no plan'
assert l.startswith('plan: ') and json.loads(l[6:]) == p, 'overview used another plan'
print('  plan:', json.dumps(p)[:160])
PY
    pc=$(cat $d/traces/q*/plan/stdout*.jsonl 2>/dev/null | grep -c '"type":"command_execution"')
    [ "$pc" -gt 0 ] || { echo "smoke $n: planner ran no commands (did not watch): stop"; return 1; }
    c=$(cat $d/traces/q*/stdout.jsonl 2>/dev/null | grep -c '"type":"command_execution"')
    [ "$c" -gt 0 ] || { echo "smoke $n: no tool calls in the answer session: stop"; return 1; }
    echo "smoke $n: planner $pc command events, answer $c tool-call events"
  done
}

rm -f $R/_vt_servers_solvplan.json
(cd $H && .venv/bin/python vt_shared_servers.py $R/_vt_servers_solvplan.json > $R/_vt_servers_solvplan.log 2>&1) &
until [ -s $R/_vt_servers_solvplan.json ]; do sleep 5; done
echo "shared vt servers: $(cat $R/_vt_servers_solvplan.json)"
runV() { AGENT=codex MODEL=gpt-6.1-sol V5=1 SERVERS=$R/_vt_servers_solvplan.json bash $S --plan-agent --no-check "$@"; }
c0=$(curl -s https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" | python3 -c "import json,sys; d=json.load(sys.stdin)['data']; print(round(d['total_credits']-d['total_usage'],2))")
NATIVE_CODEX_ROUTE=openrouter NAME=dev_native_sol_vplan_or_smoke WORKERS=2 runV --jobs $R/_sol_vplan_or_smoke_jobs.json
smoke_ok dev_native_sol_vplan_or_smoke '(NATIVE_CODEX_ROUTE=openrouter)' || exit 1
sleep 60
c1=$(curl -s https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" | python3 -c "import json,sys; d=json.load(sys.stdin)['data']; print(round(d['total_credits']-d['total_usage'],2))")
echo "OpenRouter smoke cost: \$$(python3 -c "print(round($c0-$c1,2))") for 2 HSS questions (credit left \$$c1)"
NAME=dev_native_sol_vplan_smoke WORKERS=2 runV --openai-direct --jobs $R/_sol_vplan_smoke_jobs.json
smoke_ok dev_native_sol_vplan_smoke 'api.openai.com/v1 (--openai-direct)' || exit 1
echo "Sol video-plan smokes OK $(date -u)"
[ "${SMOKE_ONLY:-0}" = 1 ] && { P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_solvplan.json"); [ -n "$P" ] && kill $P; echo "SMOKE ONLY: stop"; exit 0; }
touch $R/_sol_vplan_main_started
NATIVE_CODEX_ROUTE=openrouter NAME=_sol_vplan_or_shared WORKERS=10 runV --jobs $R/_sol_vplan_jobs_or.json &
ORPID=$!
NAME=_sol_vplan_direct_shared WORKERS=6 runV --openai-direct --jobs $R/_sol_vplan_jobs_direct.json
wait $ORPID
echo "SOL VPLAN DONE $(date -u)"
# servers stay up while a grow launch still uses them
while pgrep -f "native.py .*--name _sol_vplan_or_grow" >/dev/null; do sleep 60; done
P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_solvplan.json"); [ -n "$P" ] && kill $P
