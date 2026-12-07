#!/usr/bin/env bash
# 2026-11-17: re-push vi144_native_gem38flash_v5. The HF copy was the pre-redo predictions (the 11-15 taint redo
# happened after the push): HF scored 55, local 56 = Table 1. Restage (hard links, no work/), scan, upload.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python; cd $R
RUN=vi144_native_gem38flash_v5; S=_hf_stage/video_index_native
mkdir -p _hf_stage_old/video_index_native
[ -e $S/$RUN ] && mv $S/$RUN _hf_stage_old/video_index_native/$RUN.$(date +%s)
cp -al $RUN $S/$RUN && rm -rf $S/$RUN/work
cp -f $RUN.log $S/$RUN.log 2>/dev/null || true
$PY _hf_scan_stage.py $S/$RUN $S/$RUN.log
$PY - <<'PY'
import os
if not os.environ.get('HF_TOKEN'): os.environ['HF_TOKEN']=open(os.path.expanduser('~/.secrets/hf.env')).read().split("'")[1]
from huggingface_hub import HfApi
api=HfApi(); repo='dl3533/vt-harness-runs'
i=api.repo_info(repo,repo_type='dataset'); assert i.private or i.gated
p='video_index_native/vi144_native_gem38flash_v5'
api.upload_folder(repo_id=repo,repo_type='dataset',folder_path='_hf_stage/'+p,path_in_repo=p,commit_message='update '+p+': predictions after the 11-15 redo (pre-redo copy in _taint_20261115/)')
api.upload_file(repo_id=repo,repo_type='dataset',path_or_fileobj='_hf_stage/'+p+'.log',path_in_repo=p+'.log',commit_message='update '+p+'.log')
print('UPLOAD DONE',flush=True)
PY
echo "gem38 VI fix finished $(date -u)"
