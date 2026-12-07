#!/usr/bin/env bash
# 2026-11-17: batch8 after redacting an expired Kaggle key in 2 staged trace files (gem38flash MCQ q0507; the agent
# printed its environment) and tightening the GitHub-token pattern (10 false hits inside Codex encrypted blobs).
# No re-staging (that would restore the unredacted hard links). Rescan, then upload only if clean.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python
cd $R
parts=(); roots=()
for RUN in $(cat _hf_push_batch8.list); do parts+=("vstat/$RUN" "vstat/$RUN.log"); roots+=("_hf_stage/vstat/$RUN" "_hf_stage/vstat/$RUN.log"); done
$PY _hf_scan_stage.py "${roots[@]}"
$PY _hf_upload_parts.py "${parts[@]}"
echo "batch8 upload finished $(date -u)"
