#!/usr/bin/env bash
# 2026-12-05: DeepSeek v5 WITHOUT the prepared overview and question plan (vt commands only), main 444, to see whether
# the overview + plan add anything over vt alone before more money goes into plan runs (the user). Same sealed harness
# (vr_ablation), model, route, workers, servers, sandbox and timeout as the plan-agent resume; only --overview,
# --origins, --speech-overview and --plan-agent are left out (no overview => no plan). No check turn (no --reconcile).
# Compare with DeepSeek's v5 text-plan runs (first answers) and the official bare baseline. First run only.
# Order (the user): right after the DeepSeek plan-agent resume, before the Argon overlay finish and Sol.
export PATH=$HOME/.nvm/versions/node/v26.13.0/bin:$HOME/.local/bin:$PATH
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home VT_SERVERS_PER_GPU=3 VT_SERVER_MEMORY_MAX=20G VT_GPUS=0,1,2,3
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 OPENCV_FOR_THREADS_NUM=8
HIDE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_native:/mnt/video/vr_native_ovl:/mnt/video/paper:/mnt/video/smoke_runs:/mnt/video/vr_repo_cleanup:/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs
R=/mnt/video/visual_reasoning/runs; SC=/mnt/video/visual_reasoning/harness
cd $R
while ps -eo args | grep -qE "^bash $R/_(plan_agent_after_argon|plan_agent_shared)\.sh"; do sleep 60; done
while ps -eo args | grep -qE "/mnt/video/vr_(native|native_ovl|ablation)/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
echo "GPUs free, starting DeepSeek no-overview $(date -u)"
cd /mnt/video/vr_ablation/harness
VT_SANDBOX_HIDE=$HIDE .venv/bin/python run_eval.py --jobs $R/_ds_noov_smoke_jobs.json --runs $R --workers 2 --vtools 2>&1 | tee -a $R/_ds_noov_smoke.log
n=$(wc -l < $R/dev_v05noov_smoke/predictions.jsonl); e=$(grep -c '"error": "' $R/dev_v05noov_smoke/predictions.jsonl)
grep -q '"overview": false' $R/dev_v05noov_smoke/run.json || { echo "smoke: overview not off: stop"; exit 1; }
[ "$n" = 2 ] && [ "$e" = 0 ] || { echo "smoke: $n rows, $e errors: stop"; exit 1; }
echo "smoke OK $(date -u)"
VT_SANDBOX_HIDE=$HIDE .venv/bin/python run_eval.py --jobs $R/_ds_noov_jobs.json --runs $R --workers 48 --vtools 2>&1 | tee -a $R/_ds_noov_shared.log
for N in vi144_vtools_v05noov_01 vstat_yt100_v05noov_01 vstat_selfrec100_v05noov_01 vstat_ytnum100_v05noov_01; do
  $SC/.venv/bin/python $SC/score.py $R/$N 2>&1 | tee -a $R/$N.log
done
echo "DS NOOV DONE $(date -u)"
