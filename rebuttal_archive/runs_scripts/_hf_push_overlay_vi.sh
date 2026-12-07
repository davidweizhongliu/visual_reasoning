#!/usr/bin/env bash
# 2026-11-17: push the sealed DeepSeek overlay Video-Index run (scanned for credentials: 6612 files, 0 hits)
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python
cd $R
$PY _hf_upload_parts.py video_index/vi144_vtools_v05ovl_02 video_index/vi144_vtools_v05ovl_02.log
echo "overlay VI upload finished $(date -u)"
