#!/usr/bin/env bash
# 2026-11-25: push today's rebuttal runs (Argon held-out overlays; Sol held-out partials; Sol Video-Index overlay partial).
# Stage as hard links without work/, scan for credentials (stop on any hit), upload, then compare file sizes.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python; cd $R
PARTS=(vstat/vstat_ytnum_heldout393_native_argon_ovl vstat/vstat_ytnum_heldout393_native_gpt61sol_bare
       vstat/vstat_ytnum_heldout393_native_gpt61sol_v5 video_index_native/vi144_native_gpt61sol_ovl)
roots=()
for p in "${PARTS[@]}"; do
  g=${p%%/*}; n=${p#*/}; mkdir -p _hf_stage/$g
  if [ -e _hf_stage/$p ]; then mkdir -p _hf_stage_old/$g; mv _hf_stage/$p _hf_stage_old/$g/$n.$(date +%s); fi
  cp -al $n _hf_stage/$p && rm -rf _hf_stage/$p/work
  [ -f $n.log ] && cp -f $n.log _hf_stage/$p.log
  roots+=(_hf_stage/$p); [ -f _hf_stage/$p.log ] && roots+=(_hf_stage/$p.log)
done
$PY _hf_scan_stage.py "${roots[@]}"
$PY - "${PARTS[@]}" <<'PY'
import os, sys
if not os.environ.get('HF_TOKEN'): os.environ['HF_TOKEN'] = open(os.path.expanduser('~/.secrets/hf.env')).read().split("'")[1]
from huggingface_hub import HfApi
api = HfApi(); repo = 'dl3533/vt-harness-runs'
i = api.repo_info(repo, repo_type='dataset'); assert i.private or i.gated, 'repo is not private: stopping'
for p in sys.argv[1:]:
    api.upload_folder(repo_id=repo, repo_type='dataset', folder_path='_hf_stage/' + p, path_in_repo=p, commit_message='add ' + p)
    if os.path.exists('_hf_stage/' + p + '.log'):
        api.upload_file(repo_id=repo, repo_type='dataset', path_or_fileobj='_hf_stage/' + p + '.log', path_in_repo=p + '.log', commit_message='add ' + p + '.log')
    info = {x.path: x.size for x in api.get_paths_info(repo, [p + '/predictions.jsonl', p + '/run.json'], repo_type='dataset')}
    loc = os.path.getsize('_hf_stage/' + p + '/predictions.jsonl')
    print(f'ok {p}: predictions {"match" if info.get(p + "/predictions.jsonl") == loc else "MISMATCH"} ({loc} bytes)', flush=True)
print('UPLOAD DONE', flush=True)
PY
echo "rebuttal push finished $(date -u)"
