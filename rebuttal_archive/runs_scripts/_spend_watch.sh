#!/usr/bin/env bash
# Every 5 minutes: spend of today's rebuttal runs (runs/_spend_today.py); marks ALERT when it first crosses 100/150/180/200.
R=/mnt/video/visual_reasoning/runs; crossed=""
while true; do
  line=$(python3 $R/_spend_today.py 2>&1); usd=$(echo "$line" | sed -E 's/^\$([0-9]+).*/\1/')
  echo "$(date -u +%H:%M) $line"
  for t in 100 150 180 200; do
    if [[ "$usd" =~ ^[0-9]+$ ]] && (( usd >= t )) && [[ " $crossed " != *" $t "* ]]; then crossed="$crossed $t"; echo "ALERT spend crossed \$$t at $(date -u +%H:%M): $line"; fi
  done
  sleep 300
done
