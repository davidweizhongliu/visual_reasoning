#!/usr/bin/env bash
# 2026-12-05 ~22:55 UTC: Argon own-plan overlay remainder (148 of 444: unanswered + 87 rows that failed on Vertex 429s).
# Vertex has refused gemini-4-argon since ~19:15 although the project's quotas now read Unlimited (the user's quota page,
# 22:50): a tiny request gets 429 on the global endpoint (the only one serving Argon), so this is Google's shared capacity.
# Runs when (1) the Sol overlay launcher has ended and the GPUs are free, and (2) Vertex answers a one-line Argon request
# (probed every 5 min; the probe is needed for the run to work, it waits for no other model's result).
# Then the same settings as before; 30 agents on 12 servers (the user, 2026-12-06 03:10; 36 at 03:05: new project vt-argon-2, 5M tokens/min quota). No time limit, own plans, no check turn.
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
cd $R
# 2026-12-06: also behind the Sol flat-tools ablation (_sol_flat.sh), which took the idle GPUs while Vertex refused Argon
while ps -eo args | grep -qE "^bash $R/_(argon36_sol12|sol_flat|sol_flat_retry)\.sh"; do sleep 60; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = 0 ]; do sleep 10; done
echo "GPUs free $(date -u)"
until [ "$(curl -s -m 300 -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:47900/v1beta/models/gemini-4-argon:generateContent \
  -H 'content-type: application/json' -d '{"contents":[{"role":"user","parts":[{"text":"Say OK"}]}],"generationConfig":{"maxOutputTokens":5}}')" = 200 ]; do
  echo "Vertex still refusing Argon $(date -u)"; sleep 300; done
while ps -eo args | grep -qE "^bash $R/_sol_flat(_retry)?\.sh"; do sleep 60; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = 0 ]; do sleep 10; done
echo "Vertex answers Argon, starting $(date -u)"
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs
NATIVE_GEMINI_ROUTE=vertex VT_GPUS=0,1,2,3 VT_SERVERS_PER_GPU=3 VT_SCREEN_MODEL=gemini-4-argon \
  AGENT=gemini MODEL=gemini-4-argon NAME=_argon_ovl_vertex_shared30b WORKERS=30 \
  bash $SO --plan-file $R/_argon_plans.json --jobs $R/_argon_ovl_jobs.json
echo "ARGON OVERLAY REMAINDER DONE $(date -u)"
