#!/usr/bin/env bash
# 2026-12-05: Argon arm T (own text-only plans, v5, no check turn) on the 3 main sets not yet run that way; VSTAT numeric
# 100 is vstat_ytnum100_native_argon_v5ownplan (its last question, q818, joins this queue: it hung there). One shared queue (native.py --jobs), longest video first, 48 agents,
# 12 shared vt servers (3 per L40) that arm V (Argon video-watching plans) can join later. The user, ~$500 budget.
R=/mnt/video/visual_reasoning/runs; H=/mnt/video/vr_native/harness; S=/mnt/video/visual_reasoning/scripts/runs/_native.sh
cd $R
while pgrep -f "/mnt/video/vr_native/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 5; done
echo "GPUs free $(date -u)"
export VT_GPUS=0,1,2,3 VT_RUNS=$R VT_SERVERS_PER_GPU=3
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
rm -f $R/_vt_servers_argon.json
(cd $H && .venv/bin/python vt_shared_servers.py $R/_vt_servers_argon.json > $R/_vt_servers_argon.log 2>&1) &
until [ -s $R/_vt_servers_argon.json ]; do sleep 5; done
echo "shared vt servers: $(cat $R/_vt_servers_argon.json)"
run() { AGENT=gemini MODEL=gemini-4-argon V5=1 SERVERS=$R/_vt_servers_argon.json bash $S --plan-file $R/_argon_plans.json --no-check "$@"; }
NAME=dev_native_argon_jobs_smoke WORKERS=2 run --jobs $R/_argon_T_smoke_jobs.json
for n in a b; do
  grep -q "dev_native_argon_jobs_smoke_$n: .* 0 errors" $R/dev_native_argon_jobs_smoke.log || { echo "smoke $n failed: stop"; exit 1; }
  grep -q '"plan_source": "own' $R/dev_native_argon_jobs_smoke_$n/run.json || { echo "smoke $n: not own plan: stop"; exit 1; }
done
echo "smoke OK $(date -u)"
NAME=_argon_T_shared WORKERS=48 run --jobs $R/_argon_T_jobs.json
echo "ARGON T DONE $(date -u)"
