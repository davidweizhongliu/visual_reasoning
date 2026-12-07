#!/usr/bin/env bash
# 2026-12-05: Argon overlay ablation rerun on Argon's OWN text-only plans (runs/_argon_plans.json, the same plans as the
# Argon text-plan runs *_native_argon_v5ownplan), no check turn, overview screening by Argon itself (VT_SCREEN_MODEL).
# Overlay harness /mnt/video/vr_native_ovl with tonight's native.py changes merged (own plans, --jobs shared queue).
# One queue over the 4 main sets, longest video first, 48 agents, 12 overlay vt servers (3 per L40). The user: overlays
# after the text-plan run, last Kaggle run (own Gemini/OpenAI keys afterwards).
R=/mnt/video/visual_reasoning/runs; S=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
until grep -q "ARGON T DONE" $R/_argon_T.log; do sleep 30; done
# the text-plan run's shared JSON vt servers (started by _argon_T.sh) must go: overlay starts its own
P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_argon.json"); [ -n "$P" ] && kill $P
while pgrep -f "/mnt/video/vr_native/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 5; done
echo "GPUs free $(date -u)"
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs
export VT_GPUS=0,1,2,3 VT_SERVERS_PER_GPU=3 VT_SCREEN_MODEL=gemini-4-argon NO_CHECK=1
run() { AGENT=gemini MODEL=gemini-4-argon bash $S --plan-file $R/_argon_plans.json "$@"; }
NAME=dev_native_argon_ovlown_smoke WORKERS=2 run --jobs $R/_argon_ovl_smoke_jobs.json
for n in a b; do
  grep -q "dev_native_argon_ovlown_smoke_$n: .* 0 errors" $R/dev_native_argon_ovlown_smoke.log || { echo "smoke $n failed: stop"; exit 1; }
  grep -q '"plan_source": "own (--plan-file)"' $R/dev_native_argon_ovlown_smoke_$n/run.json || { echo "smoke $n: not own plan: stop"; exit 1; }
  grep -q '"observation": "overlay"' $R/dev_native_argon_ovlown_smoke_$n/run.json || { echo "smoke $n: not overlay: stop"; exit 1; }
done
echo "smoke OK $(date -u)"
NAME=_argon_ovl_shared WORKERS=48 run --jobs $R/_argon_ovl_jobs.json
echo "ARGON OVERLAY DONE $(date -u)"
