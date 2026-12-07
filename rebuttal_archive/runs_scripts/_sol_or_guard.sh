#!/usr/bin/env bash
# Stop the Sol OpenRouter native.py run (by PID) when OpenRouter credit drops below $3 (2026-12-05).
source ~/.secrets/openrouter.env
while true; do
  left=$(curl -s https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" | python3 -c "import json,sys; d=json.load(sys.stdin)['data']; print(round(d['total_credits']-d['total_usage'],2))" 2>/dev/null)
  echo "$(date -u +%H:%M) OpenRouter credit left: \$$left"
  if [ -n "$left" ] && python3 -c "import sys; sys.exit(0 if float('$left') < 3 else 1)"; then
    P=$(pgrep -f "native.py .*--name _sol_(T|ovl)_or_shared"); [ -n "$P" ] && kill $P && echo "credit low: stopped OpenRouter Sol run PID $P"
  fi
  sleep 120
done
