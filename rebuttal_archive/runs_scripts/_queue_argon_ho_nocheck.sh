#!/usr/bin/env bash
# 2026-11-25: Argon held-out 393 overlay arm, no check turn, overview screening by gemini-4-argon (amendment 3).
# Gate: a 1-question smoke with the same settings must finish with 0 errors.
R=/mnt/video/visual_reasoning/runs; S=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
export VT_SCREEN_MODEL=gemini-4-argon NO_CHECK=1
AGENT=gemini MODEL=gemini-4-argon NAME=dev_native_argon_ovl_nocheck_smoke2 WORKERS=1 bash $S --bench hss --index 2
line=$(grep -E 'correct; [0-9]+ errors' $R/dev_native_argon_ovl_nocheck_smoke2.log | tail -1); echo "smoke: $line"
[[ "$line" == *"; 0 errors"* ]] || { echo "smoke had errors: not starting"; exit 1; }
AGENT=gemini MODEL=gemini-4-argon NAME=vstat_ytnum_heldout393_native_argon_ovl WORKERS=32 bash $S --bench vstat --sample vstat_youtube_numeric_heldout393
echo "ARGON HELD-OUT OVERLAY DONE $(date -u)"
