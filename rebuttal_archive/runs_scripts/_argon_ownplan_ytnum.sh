#!/usr/bin/env bash
# 2026-12-05: does the plan source matter? Argon v5 on VSTAT YouTube numeric 100 with Argon's OWN question plans
# (runs/_argon_plans.json, same PLAN_PROMPT, text only) instead of the cached DeepSeek plans. Everything else as
# vstat_ytnum100_native_argon_v5 (vr_native harness, shared vt servers; 48 agents, the user 2026-12-05 - speed only), except no check turn (the user,
# 2026-12-04); compare against that run's first (pre-check) answers. One pass, first run only.
# The user stopped the DeepSeek plan-agent runs for this (2026-12-05 ~01:10 UTC): all 4 GPUs, one vt server each.
R=/mnt/video/visual_reasoning/runs; H=/mnt/video/vr_native/harness; S=/mnt/video/visual_reasoning/scripts/runs/_native.sh
cd $R
export VT_GPUS=0,1,2,3 VT_RUNS=$R
# 12 vt servers (3 per GPU), started by the run itself (the user, 2026-12-05: 4 shared servers stalled 48 agents)
export VT_SERVERS_PER_GPU=3
run() { AGENT=gemini MODEL=gemini-4-argon V5=1 bash $S --plan-file $R/_argon_plans.json --no-check "$@"; }
[ "${SKIP_SMOKE:-0}" = 1 ] || NAME=dev_native_argon_ownplan_smoke WORKERS=1 run --bench hss --index 2
line=$(grep -E 'correct; [0-9]+ errors' $R/dev_native_argon_ownplan_smoke.log | tail -1); echo "smoke: $line"
grep -q '"plan_source": "own' $R/dev_native_argon_ownplan_smoke/run.json || { echo "smoke run.json lacks own plan: stop"; exit 1; }
[[ "$line" == *"; 0 errors"* ]] || { echo "smoke had errors: not starting"; exit 1; }
NAME=vstat_ytnum100_native_argon_v5ownplan WORKERS=${WORKERS_MAIN:-48} run --bench vstat --sample vstat_youtube_numeric100
echo "ARGON OWN-PLAN YTNUM100 DONE $(date -u): $(tail -1 $R/vstat_ytnum100_native_argon_v5ownplan.log)"
