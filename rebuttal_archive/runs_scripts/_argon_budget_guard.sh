#!/usr/bin/env bash
# 2026-12-05: the user: stop the Argon overlay rerun at $450 total Kaggle spend tonight.
# Spend = $252.95 already logged (Argon plans + text-plan run + smokes) + overlay sessions logged so far
# + ~$16 for the ~48 sessions in flight (Gemini CLI logs tokens only when a session ends; ~half of $0.66 each).
# Stops when that reaches $450: kills the overlay native.py (exact PID) and then its vt servers (exact PIDs).
R=/mnt/video/visual_reasoning/runs
PID=3101688   # native.py --observation overlay --name _argon_ovl_shared
LIMIT=450; FIXED=252.95; INFLIGHT=16
cost() { python3 - <<'EOF'
import json,glob,re
c=0
for f in glob.glob('/mnt/video/visual_reasoning/runs/*_native_argon_ovlownplan/traces/q*/**/stdout.jsonl',recursive=True):
    for l in open(f,errors='ignore'):
        m=re.search(r'"stats":(\{"total_tokens".*?),"models"',l)
        if m: s=json.loads(m.group(1)+'}'); c+=s['input']*4e-6+s['cached']*0.4e-6+s['output_tokens']*20e-6
print(f"{c:.2f}")
EOF
}
while ps -p $PID >/dev/null; do
  c=$(cost); t=$(python3 -c "print(round($FIXED+$c+$INFLIGHT,2))")
  echo "$(date -u +%T) overlay \$$c, total est \$$t"
  if python3 -c "import sys; sys.exit(0 if $t >= $LIMIT else 1)"; then
    echo "BUDGET REACHED $(date -u): stopping overlay native.py $PID"
    kill $PID; sleep 30
    for p in $(pgrep -f "/mnt/video/vr_native_ovl/harness/.venv/bin/python -m vtools.server"); do kill $p; done
    echo "ARGON OVERLAY STOPPED AT BUDGET $(date -u)"; exit 0
  fi
  sleep 60
done
echo "overlay finished on its own before the budget $(date -u)"
