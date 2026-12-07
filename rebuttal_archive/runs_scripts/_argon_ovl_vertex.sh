#!/usr/bin/env bash
# 2026-12-05 ~12:05 UTC: finish the Argon overlay rerun (own plans, no check turn) through Vertex AI. The Kaggle run stopped
# at the user's $450 budget at 250/444; the OpenRouter finish failed its smoke on OpenRouter's 8 MB request cap; the
# Gemini API key cannot use gemini-4-argon. Vertex AI (user's project, service-account key) serves gemini-4-argon and took
# a 94 MB request in a test. Route: NATIVE_GEMINI_ROUTE=vertex -> local relay runs/_vertex_relay.py (tmux vertexrelay,
# 127.0.0.1:47900; adds the OAuth token; logs request sizes). Same harness (vr_native_ovl), model id, Gemini CLI 0.57.0,
# settings; only the route differs (recorded in run.json "proxy"). Resumes the 4 *_native_argon_ovlownplan runs (194
# unanswered). Order (the user, "set up Argon first"): right after the DeepSeek plan-agent finish, before Sol.
# 13:05 UTC (the user): Argon gets the whole machine first (48 agents, 12 overlay vt servers on GPUs 0-3); Sol runs after it.
# Waits for the DeepSeek plan-agent finish only. No time limit (native.py default).
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
while ps -eo args | grep -qE "^bash $R/_(plan_agent_finish|plan_agent_shared_nolimit)\.sh"; do sleep 60; done
while pgrep -f "run_eval.py --jobs" >/dev/null || ps -eo args | grep -qE "/mnt/video/vr_ablation/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
echo "GPUs free, starting Argon overlay finish via Vertex $(date -u)"
curl -s -o /dev/null http://127.0.0.1:47900/v1beta/models/x || { echo "Vertex relay not running: stop"; exit 1; }
export NATIVE_GEMINI_ROUTE=vertex
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs
export VT_GPUS=0,1,2,3 VT_SERVERS_PER_GPU=3 VT_SCREEN_MODEL=gemini-4-argon NO_CHECK=1
run() { AGENT=gemini MODEL=gemini-4-argon bash $SO --plan-file $R/_argon_plans.json "$@"; }
NAME=dev_native_argon_ovlown_vx_smoke WORKERS=2 run --jobs $R/_argon_ovl_vx_smoke_jobs.json
for n in a b; do
  d=$R/dev_native_argon_ovlown_vx_smoke_$n
  grep -q "dev_native_argon_ovlown_vx_smoke_$n: .* 0 errors" $R/dev_native_argon_ovlown_vx_smoke.log || { echo "smoke $n: errors: stop"; exit 1; }
  grep -q '"plan_source": "own (--plan-file)"' $d/run.json || { echo "smoke $n: not own plan: stop"; exit 1; }
  grep -q '"observation": "overlay"' $d/run.json || { echo "smoke $n: not overlay: stop"; exit 1; }
  grep -q '(NATIVE_GEMINI_ROUTE=vertex)' $d/run.json || { echo "smoke $n: not the Vertex route: stop"; exit 1; }
  c=$(cat $d/traces/q*/stdout.jsonl | grep -c '"type":"tool_use"'); [ "$c" -gt 0 ] || { echo "smoke $n: no tool calls: stop"; exit 1; }
  echo "smoke $n: $c tool calls"
done
echo "smoke OK $(date -u)"
NAME=_argon_ovl_vertex_shared WORKERS=48 run --jobs $R/_argon_ovl_jobs.json
echo "ARGON OVERLAY VERTEX FINISH DONE $(date -u)"
