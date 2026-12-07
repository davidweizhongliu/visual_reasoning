#!/usr/bin/env bash
# 2026-12-06 04:10 UTC: Argon own-plan overlay remainder (148 q), started NOW beside the 3-4 question Sol flat reruns
# instead of after them (the user: only 4 of 48 slots were busy). Same settings as _argon_after_sol.sh: project vt-argon-2
# via the relay, 30 agents (the user), own plans, overlay, no check turn, no time limit. vt servers: 2 per GPU on GPUs
# 0-3 = 8 (the reruns hold 1 on each of GPUs 0-2; 3 fit per L40). Server count changes no answer.
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
code=$(curl -s -m 300 -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:47900/v1beta/models/gemini-4-argon:generateContent \
  -H 'content-type: application/json' -d '{"contents":[{"role":"user","parts":[{"text":"Say OK"}]}],"generationConfig":{"maxOutputTokens":5}}')
[ "$code" = 200 ] || { echo "Vertex probe failed ($code): stop"; exit 1; }
echo "Vertex answers Argon, starting $(date -u)"
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/vr_native_tools/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs
NATIVE_GEMINI_ROUTE=vertex VT_GPUS=0,1,2,3 VT_SERVERS_PER_GPU=2 VT_SCREEN_MODEL=gemini-4-argon \
  AGENT=gemini MODEL=gemini-4-argon NAME=_argon_ovl_vertex_shared30b WORKERS=30 \
  bash $SO --plan-file $R/_argon_plans.json --jobs $R/_argon_ovl_jobs.json
echo "ARGON OVERLAY REMAINDER DONE $(date -u)"
