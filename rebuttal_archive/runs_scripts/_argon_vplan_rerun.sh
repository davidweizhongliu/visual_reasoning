#!/usr/bin/env bash
# 2026-12-06 ~19:20 UTC (user: switch to the original Vertex project; no plan reuse): after the Argon
# video-plan main run ends, rerun its failed questions (API/429 failures) with a new planner for every question (user, 19:3x: no plan reuse;
# the reuse code was removed), then restore the flat-tools marker so the queue
# (argonqueue2) goes on to Argon flat tools. Same settings as the main run: own plans, no check turn, no time limit.
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh; cd $R
while pgrep -f "native.py .*--name _argon_vplan_ovl_main" >/dev/null; do sleep 60; done
while pgrep -f "vr_native_ovl/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 10; done   # 20:05: only the Argon servers (DeepSeek rerun keeps 1 server/GPU)
echo "video-plan main ended $(date -u); rerunning failed questions"
/usr/bin/python3 $R/_argon_vplan_planner_api_aside.py || { echo "move-aside failed: stop"; exit 1; }   # rows answered after a planner API failure -> rerun
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export NATIVE_GEMINI_ROUTE=vertex VT_GPUS=0,1,2,3 VT_SCREEN_MODEL=gemini-4-argon AGENT=gemini MODEL=gemini-4-argon
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/vr_native_tools/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs:/mnt/video/vr_native_flatovl/harness/question_plans.json
[ -n "$VT_SANDBOX_HIDE_EXTRA" ] || { echo "no hide list: stop"; exit 1; }
export VT_SERVERS_PER_GPU=2
# 20:05 user: fewer Argon agents (429s at 30) -> 15
NAME=_argon_vplan_ovl_rerun WORKERS=15 bash $SO --plan-agent --jobs $R/_argon_vplan_ovl_jobs.json || { echo "rerun launch failed: marker kept held"; exit 1; }
echo "ARGON VIDEO PLAN RERUN DONE $(date -u)"
mv /mnt/video/vtdev/flat_ovl_ready.held /mnt/video/vtdev/flat_ovl_ready && echo "flat-tools marker restored $(date -u)"
