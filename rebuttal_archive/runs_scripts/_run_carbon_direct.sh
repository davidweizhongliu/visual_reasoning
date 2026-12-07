#!/usr/bin/env bash
# 2026-11-16: the three remaining Carbon VSTAT runs, run directly (16 questions at a time) instead of through the queue,
# which fixes WORKERS=8. Same settings as the queue: Gemini CLI 0.64, nudge, shared vt servers. Resumes finished answers.
cd /mnt/video/visual_reasoning/runs
run() { AGENT=gemini MODEL=gemini-4-carbon NAME=$1 V5=$2 WORKERS=16 SERVERS=$PWD/_vt_servers.json NUDGE=1 NATIVE_GEMINI_CLI=064 \
        ./_native.sh --bench vstat --sample $3 > /dev/null 2>&1; echo "$(date -u +%H:%M) UTC done $1: $(tail -1 $1.log)"; }
run vstat_selfrec100_native_carbon_v5 1 vstat_selfrecorded100 &
run vstat_yt100_native_carbon_bare 0 vstat_youtube100 &
run vstat_yt100_native_carbon_v5 1 vstat_youtube100 &
wait
