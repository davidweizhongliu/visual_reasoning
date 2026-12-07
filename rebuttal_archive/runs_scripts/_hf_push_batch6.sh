#!/usr/bin/env bash
# 2026-11-16: push 28 finished runs (list in _hf_push_batch6.list; scanned for credentials, one key redacted in
# vstat_ytnum100_native_gem38flash_bare/traces/q1049). Video-Index runs -> video_index_native/, VSTAT -> vstat/.
# Stages answers, run settings, traces, logs and the rerun side files (hard links); never work/ folders.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python
cd $R
parts=()
for RUN in $(cat _hf_push_batch6.list); do
  case $RUN in vi144_*) D=video_index_native ;; *) D=vstat ;; esac
  rm -rf _hf_stage/$D/$RUN; mkdir -p _hf_stage/$D/$RUN
  for f in predictions.jsonl run.json predictions.redo_answers_20261116.jsonl predictions.before_unredo_20261116.jsonl; do
    [[ -f $RUN/$f ]] && cp -al $RUN/$f _hf_stage/$D/$RUN/
  done
  [[ -d $RUN/traces ]] && cp -al $RUN/traces _hf_stage/$D/$RUN/
  [[ -f $RUN.log ]] && { cp $RUN.log _hf_stage/$D/$RUN.log; parts+=("$D/$RUN.log"); }
  parts+=("$D/$RUN")
done
cp _redo_errors_NOTE.txt _hf_stage/vstat/_rerun_answers_set_aside_NOTE.txt; parts+=("vstat/_rerun_answers_set_aside_NOTE.txt")
echo "staged ${#parts[@]} parts at $(date -u)"
$PY _hf_upload_parts.py "${parts[@]}"
echo "batch6 upload finished $(date -u)"
