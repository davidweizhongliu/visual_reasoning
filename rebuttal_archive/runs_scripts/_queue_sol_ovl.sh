#!/usr/bin/env bash
# 2026-11-25 (the user): GPT-6.1 Sol overlay arm on every set (pre-registered: paper/preregistration_rebuttal_20261125.locked.md).
# Waits for the 2-question smoke test; continues only if it finished with 0 errors. One overlay run at a time (each starts
# its own vt servers on all 4 GPUs). Order: YT numeric, Video-Index, held-out 393, YT MC, self-recorded.
R=/mnt/video/visual_reasoning/runs; S=/mnt/video/visual_reasoning/scripts/runs; SMOKE=$R/dev_native_gpt61sol_ovl_smoke.log
until grep -qE '^dev_native_gpt61sol_ovl_smoke: [0-9]+/[0-9]+ correct; [0-9]+ errors' "$SMOKE" 2>/dev/null; do sleep 30; done
line=$(grep -E '^dev_native_gpt61sol_ovl_smoke: [0-9]+/[0-9]+ correct; [0-9]+ errors' "$SMOKE" | tail -1); echo "smoke: $line"
[[ "$line" == *"; 0 errors"* ]] || { echo "smoke had errors: not starting"; exit 1; }
run() { NAME=$1; shift; echo "== $NAME start $(date -u)"; AGENT=codex MODEL=gpt-6.1-sol NAME=$NAME WORKERS=${WORKERS:-24} bash $S/_native_ovl.sh "$@"; echo "== $NAME end $(date -u)"; }
run vstat_ytnum100_native_gpt61sol_ovl --bench vstat --sample vstat_youtube_numeric100
run vi144_native_gpt61sol_ovl --all
run vstat_ytnum_heldout393_native_gpt61sol_ovl --bench vstat --sample vstat_youtube_numeric_heldout393
run vstat_yt100_native_gpt61sol_ovl --bench vstat --sample vstat_youtube100
run vstat_selfrec100_native_gpt61sol_ovl --bench vstat --sample vstat_selfrecorded100
echo "SOL OVERLAY QUEUE DONE $(date -u)"
