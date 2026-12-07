#!/usr/bin/env bash
# Terra bare (leaderboard protocol, no vt) - the user 2026-11-14: start as a third run once Sol's index build load has
# dropped (1-min load < 40 on 60 cores for 3 checks in a row), or as soon as Terra v5 / Sol v5 finishes.
cd /mnt/video/visual_reasoning/runs
ok=0
while [ -e /proc/3838055 ] && [ -e /proc/593968 ]; do
  l=$(cut -d' ' -f1 /proc/loadavg); if awk "BEGIN{exit !($l < 40)}"; then ok=$((ok+1)); else ok=0; fi
  [ $ok -ge 3 ] && break
  sleep 30
done
echo "start terra bare $(date -u) (load $(cut -d' ' -f1 /proc/loadavg))"
AGENT=codex MODEL=gpt-6.1-terra NAME=vi144_native_gpt61terra_bare V5=0 WORKERS=8 ./_native.sh --all
echo "done $(date -u)"
