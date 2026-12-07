#!/usr/bin/env bash
# 2026-12-06: push the finished own-plan runs (user: "upload the existing finished runs"; repo kept public + auto-gated by
# the user's choice). Not included: Argon overlay own-plan (5 reruns pending), Sol video plan (running), DeepSeek no-overview (partial).
# Stage as hard links without work/, scan for credentials incl. the Vertex SA keys (stop on any hit), upload with retries,
# then compare predictions.jsonl sizes.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python; cd $R
PARTS=(video_index_native/vi144_native_argon_bare)
for s in vi144 vstat_ytnum100 vstat_yt100 vstat_selfrec100; do
  g=$([ $s = vi144 ] && echo video_index_native || echo vstat)
  PARTS+=($g/${s}_native_argon_v5ownplan)
  for a in v5ownplan ovlownplan flatown; do PARTS+=($g/${s}_native_gpt61sol_$a $g/${s}_native_gpt61sol_${a}_or); done
done
PARTS+=(video_index/vi144_vtools_v05planagent_01 vstat/vstat_ytnum100_v05planagent_01 vstat/vstat_yt100_v05planagent_01 vstat/vstat_selfrec100_v05planagent_01)
echo "${#PARTS[@]} parts"
roots=()
for p in "${PARTS[@]}"; do
  g=${p%%/*}; n=${p#*/}; mkdir -p _hf_stage/$g
  if [ -e _hf_stage/$p ]; then mkdir -p _hf_stage_old/$g; mv _hf_stage/$p _hf_stage_old/$g/$n.$(date +%s); fi
  cp -al $n _hf_stage/$p && rm -rf _hf_stage/$p/work
  [ -f $n.log ] && cp -f $n.log _hf_stage/$p.log
  roots+=(_hf_stage/$p); [ -f _hf_stage/$p.log ] && roots+=(_hf_stage/$p.log)
done
$PY _hf_scan_stage.py "${roots[@]}"
$PY - "${roots[@]}" <<'PY'
# extra: Vertex service-account secrets (JSON files, not covered by the .env scan)
import glob, json, os, sys
vals = set()
for f in glob.glob(os.path.expanduser('~/.secrets/vertex-sa*.json')) + glob.glob('/mnt/video/vtdev/secrets/vertex-sa*.json'):
    d = json.load(open(f))
    for k in ('private_key_id', 'client_id'):
        if d.get(k): vals.add(d[k].encode())
    pk = d.get('private_key', '').replace('-----BEGIN PRIVATE KEY-----', '').replace('-----END PRIVATE KEY-----', '').split()
    vals.update(x.encode() for x in pk if len(x) >= 40)
hits = n = 0
for root in sys.argv[1:]:
    for p in ([root] if os.path.isfile(root) else glob.glob(root + '/**/*', recursive=True)):
        if os.path.isdir(p) or p.endswith(('.jpg', '.png', '.mp4', '.jpeg', '.webp')): continue
        n += 1; s = open(p, 'rb').read()
        if b'BEGIN PRIVATE KEY' in s or any(v in s for v in vals): hits += 1; print('HIT', p)
print(f'SA scan: {n} files, {len(vals)} values: {hits} hits'); sys.exit(1 if hits else 0)
PY
$PY - "${PARTS[@]}" <<'PY'
import os, sys, time
if not os.environ.get('HF_TOKEN'): os.environ['HF_TOKEN'] = open(os.path.expanduser('~/.secrets/hf.env')).read().split("'")[1]
from huggingface_hub import HfApi
api = HfApi(); repo = 'dl3533/vt-harness-runs'
i = api.repo_info(repo, repo_type='dataset'); assert i.private or i.gated, 'repo is neither private nor gated: stopping'
bad = []
for p in sys.argv[1:]:
    for attempt in range(5):
        try:
            api.upload_folder(repo_id=repo, repo_type='dataset', folder_path='_hf_stage/' + p, path_in_repo=p, commit_message='add ' + p)
            if os.path.exists('_hf_stage/' + p + '.log'):
                api.upload_file(repo_id=repo, repo_type='dataset', path_or_fileobj='_hf_stage/' + p + '.log', path_in_repo=p + '.log', commit_message='add ' + p + '.log')
            break
        except Exception as e:
            print(f'retry {p}: {type(e).__name__}: {str(e)[:200]}', flush=True); time.sleep(60)
    else:
        print(f'FAILED {p}', flush=True); bad.append(p); continue
    info = {x.path: x.size for x in api.get_paths_info(repo, [p + '/predictions.jsonl'], repo_type='dataset')}
    loc = os.path.getsize('_hf_stage/' + p + '/predictions.jsonl')
    ok = info.get(p + '/predictions.jsonl') == loc
    if not ok: bad.append(p)
    print(f'ok {p}: predictions {"match" if ok else "MISMATCH"} ({loc} bytes)', flush=True)
print('UPLOAD DONE, problems:', bad, flush=True)
PY
echo "finished-runs push ended $(date -u)"
