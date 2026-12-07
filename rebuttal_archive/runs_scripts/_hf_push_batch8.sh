#!/usr/bin/env bash
# 2026-11-17: push the 4 missing self-recorded runs and 13 native YouTube MCQ runs (list in _hf_push_batch8.list).
# Stage answers, settings, traces, logs (hard links; never work/); scan for credentials; upload only if the scan is clean.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python
cd $R
parts=(); roots=()
for RUN in $(cat _hf_push_batch8.list); do
  D=vstat
  rm -rf _hf_stage/$D/$RUN; mkdir -p _hf_stage/$D/$RUN
  for f in predictions.jsonl run.json predictions.redo_answers_20261116.jsonl predictions.before_unredo_20261116.jsonl predictions.keyexpiry_errors_20261116.jsonl; do
    [[ -f $RUN/$f ]] && cp -al $RUN/$f _hf_stage/$D/$RUN/
  done
  cp -al $RUN/traces _hf_stage/$D/$RUN/
  cp $RUN.log _hf_stage/$D/$RUN.log
  parts+=("$D/$RUN" "$D/$RUN.log"); roots+=("_hf_stage/$D/$RUN" "_hf_stage/$D/$RUN.log")
done
echo "staged ${#parts[@]} parts at $(date -u)"
$PY _hf_scan_stage.py "${roots[@]}"
$PY _hf_upload_parts.py "${parts[@]}"
echo "batch8 upload finished $(date -u)"
