#!/usr/bin/env bash
# Gemini family v5 on Video-Index (the user, 2026-11-14): starts when the sealed YouTube ablations finish (RAM/GPU), then
# one run at a time, 8 agents: Gemini 3.5 Flash-Lite (leaderboard 22/144), then Gemini 3.6 Flash (42/144).
cd /mnt/video/visual_reasoning/runs
for p in 2494612 2494614 ; do while [ -e /proc/$p ]; do sleep 60; done; done
echo "ablations finished $(date -u)"
for spec in "gemini-3.5-flash-lite vi144_native_gem35flashlite_v5" "gemini-3.6-flash vi144_native_gem36flash_v5"; do
  set -- $spec
  [ -f _vt_servers.json ] || { echo "no shared vt servers (_vt_servers.json): stopping"; exit 1; }
  echo "start $2 $(date -u)"
  AGENT=gemini MODEL=$1 NAME=$2 V5=1 WORKERS=8 SERVERS=/mnt/video/visual_reasoning/runs/_vt_servers.json ./_native.sh --all
  echo "done $2 $(date -u): $(tail -1 $2.log)"
done
