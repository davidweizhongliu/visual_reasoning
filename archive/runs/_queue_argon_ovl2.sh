#!/usr/bin/env bash
# Gemini 4 Argon overlay ablation, part 2 (the user, 2026-11-20 ~00:15 UTC): self-recorded 100, then YouTube MCQ 100,
# 8 workers (6 left ~42 GB free). Starts after runs/_queue_argon_ovl.sh logs "all done". No key guard: at key expiry
# (06:06 UTC) stop by exact PID; native resume redoes 401 rows.
cd /mnt/video/visual_reasoning
echo "$(date -u) waiting for _queue_argon_ovl.sh to finish"
until grep -q 'all done' runs/_queue_argon_ovl.log 2>/dev/null; do sleep 30; done
AGENT=gemini MODEL=gemini-4-argon NAME=vstat_selfrec100_native_argon_ovl WORKERS=8 runs/_native_ovl.sh --bench vstat --sample vstat_selfrecorded100
AGENT=gemini MODEL=gemini-4-argon NAME=vstat_yt100_native_argon_ovl WORKERS=8 runs/_native_ovl.sh --bench vstat --sample vstat_youtube100
echo "$(date -u) all done (part 2)"
