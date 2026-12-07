#!/usr/bin/env bash
# 2026-12-05 18:15 UTC: if the Argon step of _argon_then_sol_ovl.sh fails, start Sol overlay at once instead of idling
# (15:23-18:05 the machine sat idle because Sol overlay ran only after a successful Argon step). The user: a failure in
# one model's run must not block the others.
R=/mnt/video/visual_reasoning/runs; cd $R
while ps -eo args | grep -qE "^bash $R/_argon_then_sol_ovl\.sh"; do sleep 30; done
if tail -3 $R/_argon_then_sol_ovl.log | grep -q "Argon step failed"; then
  echo "Argon step failed; starting Sol overlay now $(date -u)"
  while ps -eo args | grep -qE "/mnt/video/vr_(native|native_ovl|ablation)/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
  [ -f $R/_sol_ovl_or_smoke_jobs.json.hold ] && mv $R/_sol_ovl_or_smoke_jobs.json.hold $R/_sol_ovl_or_smoke_jobs.json
  bash $R/_sol_ovl_part.sh
  echo "SOL OVERLAY (fallback) DONE $(date -u)"
else
  echo "Argon step did not fail; Sol overlay ran in _argon_then_sol_ovl.sh $(date -u)"
fi
