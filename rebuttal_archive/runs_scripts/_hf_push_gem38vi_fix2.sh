#!/usr/bin/env bash
# 2026-11-17: the staged _taint_20261115 trace of q0086 holds an old Kaggle key the agent printed from its environment.
# Redact it in the staged copies only (copy first so the hard links to the originals break), rescan, upload.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python; cd $R
S=_hf_stage/video_index_native/vi144_native_gem38flash_v5
for f in $S/_taint_20261115/traces/q0086/session.jsonl $S/_taint_20261115/traces/q0086/stdout.jsonl; do
  cp --remove-destination "$(readlink -f $f)" $f.tmp && mv $f.tmp $f
  $PY -c "import re,sys;p=sys.argv[1];s=open(p,'rb').read();s=re.sub(rb'kaggleweb:[A-Za-z0-9+/=]{20,}',b'kaggleweb:[REDACTED]',s);open(p,'wb').write(s)" $f
done
$PY _hf_scan_stage.py $S $S.log
$PY - <<'PY'
import os
if not os.environ.get('HF_TOKEN'): os.environ['HF_TOKEN']=open(os.path.expanduser('~/.secrets/hf.env')).read().split("'")[1]
from huggingface_hub import HfApi
api=HfApi(); repo='dl3533/vt-harness-runs'
i=api.repo_info(repo,repo_type='dataset'); assert i.private or i.gated
p='video_index_native/vi144_native_gem38flash_v5'
api.upload_folder(repo_id=repo,repo_type='dataset',folder_path='_hf_stage/'+p,path_in_repo=p,commit_message='update '+p+': predictions after the 11-15 redo (pre-redo copy in _taint_20261115/, old key redacted)')
api.upload_file(repo_id=repo,repo_type='dataset',path_or_fileobj='_hf_stage/'+p+'.log',path_in_repo=p+'.log',commit_message='update '+p+'.log')
print('UPLOAD DONE',flush=True)
PY
echo "gem38 VI fix finished $(date -u)"
