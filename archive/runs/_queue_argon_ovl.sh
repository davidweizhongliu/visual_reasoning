#!/usr/bin/env bash
# Gemini 4 Argon overlay ablation (the user, 2026-11-19): YouTube numeric 100, then Video-Index 144, one at a time.
# Starts only after the 2-question HSS smoke run finishes with 0 errors. Runs resume if this script is restarted.
#   tmux window queue_argon_ovl:  bash runs/_queue_argon_ovl.sh
cd /mnt/video/visual_reasoning
SMOKE=runs/dev_native_argon_ovl_smoke.log
echo "$(date -u) waiting for the smoke run to finish"
until grep -qE '^dev_native_argon_ovl_smoke: [0-9]+/[0-9]+ correct; [0-9]+ errors' "$SMOKE" 2>/dev/null; do sleep 30; done
line=$(grep -E '^dev_native_argon_ovl_smoke: [0-9]+/[0-9]+ correct; [0-9]+ errors' "$SMOKE" | tail -1)
echo "$(date -u) smoke: $line"
if ! grep -qE '; 0 errors' <<<"$line"; then echo "smoke run had errors: not starting the full runs"; exit 1; fi
AGENT=gemini MODEL=gemini-4-argon NAME=vstat_ytnum100_native_argon_ovl WORKERS=6 runs/_native_ovl.sh --bench vstat --sample vstat_youtube_numeric100
AGENT=gemini MODEL=gemini-4-argon NAME=vi144_native_argon_ovl WORKERS=6 runs/_native_ovl.sh --all
echo "$(date -u) all done"
