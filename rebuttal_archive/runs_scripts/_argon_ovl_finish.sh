#!/usr/bin/env bash
# 2026-12-05: finish the Argon overlay rerun (own plans, no check turn) through OpenRouter (the Kaggle run stopped at the
# user's $450 budget at 250/444; the user's Gemini key cannot use gemini-4-argon; the user added $100 OpenRouter credit).
# Same harness (vr_native_ovl), same model id, same Gemini CLI, same settings; only the route differs
# (NATIVE_GEMINI_ROUTE=openrouter: Gemini CLI + overview screening -> https://openrouter.ai/api, OpenRouter's
# Gemini-format API; recorded in run.json "proxy"). Resumes the 4 *_native_argon_ovlownplan runs: 194 unanswered
# (incl. 2 API-error rows moved aside for retry) + 1 no-answer row redone by the harness's v5 resume rule.
# Order (the user): after the DeepSeek plan-agent resume and the DeepSeek no-overview run, before the Sol chain. Spend cap $110 on OpenRouter:
# runs/_argon_or_guard.sh. 48 agents, 12 overlay vt servers.
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
while ps -eo args | grep -qE "^bash $R/_(argon_ovl|plan_agent_after_argon|plan_agent_shared|ds_noov)\.sh"; do sleep 60; done
while ps -eo args | grep -qE "/mnt/video/vr_(native|native_ovl|ablation)/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
echo "GPUs free, starting Argon overlay finish via OpenRouter $(date -u)"
source ~/.secrets/openrouter.env; export OPENROUTER_API_KEY NATIVE_GEMINI_ROUTE=openrouter
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs
export VT_GPUS=0,1,2,3 VT_SERVERS_PER_GPU=3 VT_SCREEN_MODEL=gemini-4-argon NO_CHECK=1
run() { AGENT=gemini MODEL=gemini-4-argon bash $SO --plan-file $R/_argon_plans.json "$@"; }
NAME=dev_native_argon_ovlown_or_smoke WORKERS=2 run --jobs $R/_argon_ovl_or_smoke_jobs.json
for n in a b; do
  d=$R/dev_native_argon_ovlown_or_smoke_$n
  grep -q "dev_native_argon_ovlown_or_smoke_$n: .* 0 errors" $R/dev_native_argon_ovlown_or_smoke.log || { echo "smoke $n: errors: stop"; exit 1; }
  grep -q '"plan_source": "own (--plan-file)"' $d/run.json || { echo "smoke $n: not own plan: stop"; exit 1; }
  grep -q '"observation": "overlay"' $d/run.json || { echo "smoke $n: not overlay: stop"; exit 1; }
  grep -q 'openrouter.ai/api (NATIVE_GEMINI_ROUTE=openrouter)' $d/run.json || { echo "smoke $n: not the OpenRouter route: stop"; exit 1; }
  c=$(cat $d/traces/q*/stdout.jsonl | grep -c '"type":"tool_use"'); [ "$c" -gt 0 ] || { echo "smoke $n: no tool calls: stop"; exit 1; }
  echo "smoke $n: $c tool calls"
done
echo "smoke OK $(date -u)"
NAME=_argon_ovl_finish_shared WORKERS=48 run --jobs $R/_argon_ovl_jobs.json
echo "ARGON OVERLAY FINISH DONE $(date -u)"
