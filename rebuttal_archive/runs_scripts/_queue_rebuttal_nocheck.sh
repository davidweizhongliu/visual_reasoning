#!/usr/bin/env bash
# 2026-11-25 (the user): overlay arms without the check turn (pre-registration amendment 2). Starts after the no-check
# smoke test finished with 0 errors. Argon held-out 393 and Sol's four main sets (two at a time); every run resumes.
R=/mnt/video/visual_reasoning/runs; S=/mnt/video/visual_reasoning/scripts/runs; SMOKE=$R/dev_native_argon_ovl_nocheck_smoke.log
until grep -qE '^dev_native_argon_ovl_nocheck_smoke: [0-9]+/[0-9]+ correct; [0-9]+ errors' "$SMOKE" 2>/dev/null; do sleep 15; done
line=$(grep -E 'correct; [0-9]+ errors' "$SMOKE" | tail -1); echo "smoke: $line"; [[ "$line" == *"; 0 errors"* ]] || { echo "smoke had errors"; exit 1; }
ovl() { echo "== $3 start $(date -u)"; AGENT=$1 MODEL=$2 NAME=$3 NO_CHECK=1 WORKERS=$4 bash $S/_native_ovl.sh "${@:5}"; echo "== $3 end $(date -u)"; }
ovl gemini gemini-4-argon vstat_ytnum_heldout393_native_argon_ovl 32 --bench vstat --sample vstat_youtube_numeric_heldout393 &
( ovl codex gpt-6.1-sol vstat_ytnum100_native_gpt61sol_ovl 24 --bench vstat --sample vstat_youtube_numeric100
  ovl codex gpt-6.1-sol vstat_yt100_native_gpt61sol_ovl 24 --bench vstat --sample vstat_youtube100 ) &
( ovl codex gpt-6.1-sol vi144_native_gpt61sol_ovl 24 --all
  ovl codex gpt-6.1-sol vstat_selfrec100_native_gpt61sol_ovl 24 --bench vstat --sample vstat_selfrecorded100 ) &
wait; echo "REBUTTAL NO-CHECK QUEUE DONE $(date -u)"
