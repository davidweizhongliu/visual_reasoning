#!/usr/bin/env bash
# Resume of the pre-registered held-out MeasureAgent run at 72 workers (bare arm finished); same settings otherwise.
R=/mnt/video/visual_reasoning/runs
AGENT=gemini MODEL=gemini-4-argon NAME=vstat_ytnum_heldout393_native_argon_v5 V5=1 WORKERS=72 SERVERS=$R/_vt_servers.json \
  $R/_native.sh --bench vstat --sample vstat_youtube_numeric_heldout393
echo "held-out MeasureAgent done $(date -u)"
