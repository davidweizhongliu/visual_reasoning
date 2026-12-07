#!/usr/bin/env bash
# 2026-12-07 (user: "make sure the corrected final DeepSeek runs are pushed to huggingface and replace the bad version").
# The 4 DeepSeek video-plan runs were pushed 2026-12-06 ~10:00, before (a) the planner-cap rerun (49 q, no 900 s cap) and
# (b) the no-internet rerun of the 7 leaked questions. Replace on HF: predictions.jsonl, run.json, traces/ (remote traces/
# wiped and re-uploaded, so no stale files of the old sessions stay), vt logs, the run log. NOT uploaded: the moved-aside
# predictions/traces *_plancap900_20261206 and *_netleak_20261206 (the bad versions; the netleak traces hold downloaded
# benchmark data). Files already on HF from 2026-12-05 (*_contaminated_20261205, predictions.before_contamination_fix_*)
# are left as they were. Credential scan (as _hf_push_finished_20261206.sh, incl. all Vertex SA keys) must pass first.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python; cd $R
PARTS=(video_index/vi144_vtools_v05planagent_01 vstat/vstat_ytnum100_v05planagent_01 vstat/vstat_yt100_v05planagent_01 vstat/vstat_selfrec100_v05planagent_01)
S=_hf_stage_dsfinal; rm -rf $S; roots=()
for p in "${PARTS[@]}"; do
  n=${p#*/}; mkdir -p $S/$p
  cp -al $n/predictions.jsonl $n/run.json $n/traces $n/vt_server_*.log $S/$p/
  cp -f $n.log $S/$p.log
  roots+=($S/$p $S/$p.log)
done
$PY _hf_scan_stage.py "${roots[@]}"
$PY - "${roots[@]}" <<'PY'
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
$PY - $S "${PARTS[@]}" <<'PY'
import os, sys, time
if not os.environ.get('HF_TOKEN'): os.environ['HF_TOKEN'] = open(os.path.expanduser('~/.secrets/hf.env')).read().split("'")[1]
from huggingface_hub import HfApi
api = HfApi(); repo = 'dl3533/vt-harness-runs'; S = sys.argv[1]
i = api.repo_info(repo, repo_type='dataset'); assert i.private or i.gated, 'repo is neither private nor gated: stopping'
bad = []
for p in sys.argv[2:]:
    for attempt in range(5):
        try:
            api.upload_folder(repo_id=repo, repo_type='dataset', folder_path=f'{S}/{p}', path_in_repo=p,
                              delete_patterns=['traces/**', 'predictions.jsonl', 'run.json'],
                              commit_message=f'replace {p}: final DeepSeek video plan (no planner cap; 7 leaked questions rerun without internet)')
            api.upload_file(repo_id=repo, repo_type='dataset', path_or_fileobj=f'{S}/{p}.log', path_in_repo=p + '.log', commit_message='update ' + p + '.log')
            break
        except Exception as e:
            print(f'retry {p}: {type(e).__name__}: {str(e)[:200]}', flush=True); time.sleep(60)
    else:
        print(f'FAILED {p}', flush=True); bad.append(p); continue
    info = {x.path: x.size for x in api.get_paths_info(repo, [p + '/predictions.jsonl'], repo_type='dataset')}
    loc = os.path.getsize(f'{S}/{p}/predictions.jsonl')
    remote = {x.path.split('/')[3] for x in api.list_repo_tree(repo, path_in_repo=p + '/traces', repo_type='dataset')}
    local = set(os.listdir(f'{S}/{p}/traces'))
    ok = info.get(p + '/predictions.jsonl') == loc and remote == local
    if not ok: bad.append(p)
    print(f'ok {p}: predictions {"match" if info.get(p + "/predictions.jsonl") == loc else "MISMATCH"} ({loc} bytes); traces {len(remote)} remote vs {len(local)} local {"match" if remote == local else "MISMATCH"}', flush=True)
print('UPLOAD DONE, problems:', bad, flush=True)
PY
echo "DeepSeek final video-plan push ended $(date -u)"
