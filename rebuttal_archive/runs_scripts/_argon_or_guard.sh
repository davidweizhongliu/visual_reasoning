#!/usr/bin/env bash
# 2026-12-05: the user's cap for the Argon overlay finish via OpenRouter: $110 of OpenRouter spend, measured from
# OpenRouter's own usage counter (near real time, includes requests still in flight once billed) against the value
# before the finish run. Waits for the finish run's native.py to appear, then checks every minute; at the cap it kills
# that native.py (exact PID) and then the overlay vt servers (exact PIDs).
R=/mnt/video/visual_reasoning/runs; CAP=110; BASE=433.3911   # usage 2026-12-05 ~06:55 UTC, before smoke + finish
# (restarted 07:45 behind the DeepSeek no-overview run; BASE unchanged: nothing else uses OpenRouter meanwhile)
source ~/.secrets/openrouter.env
usage() { curl -s https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" | python3 -c "import sys,json;print(json.load(sys.stdin)['data']['total_usage'])"; }
until PID=$(pgrep -f "native.py --observation overlay .*--name _argon_ovl_finish_shared"); do
  ps -eo args | grep -qE "^bash $R/_argon_ovl_finish\.sh" || { echo "finish launcher gone before the main run started $(date -u)"; exit 0; }
  sleep 30; done
echo "watching native.py $PID from $(date -u)"
while ps -p $PID >/dev/null; do
  u=$(usage); spent=$(python3 -c "print(round($u-$BASE,2))")
  echo "$(date -u +%T) OpenRouter spent since start \$$spent"
  if python3 -c "import sys; sys.exit(0 if $spent >= $CAP else 1)"; then
    echo "CAP REACHED $(date -u): stopping native.py $PID"; kill $PID; sleep 30
    for p in $(pgrep -f "/mnt/video/vr_native_ovl/harness/.venv/bin/python -m vtools.server"); do kill $p; done
    echo "ARGON OVERLAY FINISH STOPPED AT CAP $(date -u)"; exit 0
  fi
  sleep 60
done
echo "finish run ended on its own $(date -u)"
