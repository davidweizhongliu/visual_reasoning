#!/usr/bin/env bash
# 2026-11-25: GPT-6.1 Sol overlay arm on the four main sets, no check turn (pre-registration amendments 1-2); two lanes.
S=/mnt/video/visual_reasoning/scripts/runs
ovl() { echo "== $1 start $(date -u)"; AGENT=codex MODEL=gpt-6.1-sol NAME=$1 NO_CHECK=1 WORKERS=24 bash $S/_native_ovl.sh "${@:2}"; echo "== $1 end $(date -u)"; }
( ovl vstat_ytnum100_native_gpt61sol_ovl --bench vstat --sample vstat_youtube_numeric100
  ovl vstat_yt100_native_gpt61sol_ovl --bench vstat --sample vstat_youtube100 ) &
( ovl vi144_native_gpt61sol_ovl --all
  ovl vstat_selfrec100_native_gpt61sol_ovl --bench vstat --sample vstat_selfrecorded100 ) &
wait; echo "SOL OVERLAY NO-CHECK DONE $(date -u)"
