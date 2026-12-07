#!/usr/bin/env bash
# 2026-12-07 (user: "Yes please"): rerun Argon Text (own plans) VI q14 only. Its Dec-5 session ended with no answer and
# the resume turn failed on an API error ("Model stream ended without a finish reason") -> API-failure rule: rerun.
# Same settings as _argon_T.sh (v5, own plan file, --no-check, no time limit) except the route: the Kaggle key has
# expired, so Gemini goes through the local Vertex relay :47900 (original project; same model gemini-4-argon), via the
# new NATIVE_GEMINI_ROUTE=vertex switch in vr_native/harness/native.py (backup vtdev/vr_native_native.py.before_vertex_20261207).
# Separate run dir vi144_native_argon_v5ownplan_vertex so the original run's files and run.json stay untouched.
# Hide list: _native.sh default + the current planC extra list (plan caches etc.).
set -u
R=/mnt/video/visual_reasoning/runs; S=/mnt/video/visual_reasoning/scripts/runs/_native.sh; cd $R
export VT_RUNS=$R NATIVE_GEMINI_ROUTE=vertex VERTEX_RELAY=http://127.0.0.1:47900 NATIVE_CLAIM=1
export VT_GPUS=1 VT_SERVERS_PER_GPU=1
export VT_SANDBOX_HIDE_EXTRA=$(grep -o '^export VT_SANDBOX_HIDE_EXTRA=[^ ]*' $R/_argon_planC.sh | cut -d= -f2-)
[ -n "$VT_SANDBOX_HIDE_EXTRA" ] || { echo "hide list empty: stop"; exit 1; }
unset TIMEOUT
AGENT=gemini MODEL=gemini-4-argon V5=1 NAME=_argon_T_q14 WORKERS=1 bash $S --plan-file $R/_argon_plans.json --no-check --jobs $R/_argon_T_q14_jobs.json
echo "ARGON T q14 DONE $(date -u)"
