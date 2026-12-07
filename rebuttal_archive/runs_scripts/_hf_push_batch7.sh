#!/usr/bin/env bash
# 2026-11-16: push finished runs (list in _hf_push_batch7.list; scanned for credentials, none found;
# Video-Index runs -> video_index_native/, VSTAT -> vstat/
# Stages answers, run settings, traces, logs and the rerun side files (hard links); never work/ folders.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python
cd $R
parts=()
for RUN in $(cat _hf_push_batch7.list); do
  case $RUN in vi144_*) D=video_index_native ;; *) D=vstat ;; esac
  rm -rf _hf_stage/$D/$RUN; mkdir -p _hf_stage/$D/$RUN
  for f in predictions.jsonl run.json predictions.redo_answers_20261116.jsonl predictions.before_unredo_20261116.jsonl; do
    [[ -f $RUN/$f ]] && cp -al $RUN/$f _hf_stage/$D/$RUN/
  done
  [[ -d $RUN/traces ]] && cp -al $RUN/traces _hf_stage/$D/$RUN/
  [[ -f $RUN.log ]] && { cp $RUN.log _hf_stage/$D/$RUN.log; parts+=("$D/$RUN.log"); }
  parts+=("$D/$RUN")
done
cp vstat_selfrec100_native_gpt61sol_v5.log _hf_stage/vstat/ && parts+=("vstat/vstat_selfrec100_native_gpt61sol_v5.log")
echo "staged ${#parts[@]} parts at $(date -u)"
$PY _hf_upload_parts.py "${parts[@]}"
echo "batch7 upload finished $(date -u)"
