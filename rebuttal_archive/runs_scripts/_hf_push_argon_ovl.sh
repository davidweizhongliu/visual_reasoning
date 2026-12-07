#!/usr/bin/env bash
# Push the finished Gemini 4 Argon overlay runs (Video-Index, YouTube numeric) to HF and verify sizes (the user, 2026-11-20).
# Key scan before staging: 0 secret values, 0 key-shaped strings in both runs (2026-11-20 ~00:40 UTC).
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python
cd $R
PARTS=()
for spec in video_index_native:vi144_native_argon_ovl vstat:vstat_ytnum100_native_argon_ovl; do
  dir=${spec%%:*}; run=${spec#*:}
  rm -rf _hf_stage/$dir/$run; mkdir -p _hf_stage/$dir/$run
  cp -al $run/predictions.jsonl $run/run.json $run/traces _hf_stage/$dir/$run/
  cp $run.log _hf_stage/$dir/$run.log
  PARTS+=($dir/$run $dir/$run.log)
done
cp _hf_README.md _hf_stage/README.md
$PY _hf_upload_parts.py "${PARTS[@]}" README.md
$PY - <<'EOF'
import os
os.environ.setdefault('HF_TOKEN', open(os.path.expanduser('~/.secrets/hf.env')).read().split("'")[1])
from huggingface_hub import HfApi
api = HfApi()
for base in ['video_index_native/vi144_native_argon_ovl', 'vstat/vstat_ytnum100_native_argon_ovl']:
    hf = {f.path[len(base) + 1:]: f.size for f in api.list_repo_tree('dl3533/vt-harness-runs', repo_type='dataset',
          path_in_repo=base, recursive=True) if getattr(f, 'size', None) is not None}
    local = {}
    for dp, _, fs in os.walk(f'_hf_stage/{base}'):
        for f in fs:
            p = os.path.join(dp, f); local[os.path.relpath(p, f'_hf_stage/{base}')] = os.path.getsize(p)
    miss = [k for k, v in local.items() if hf.get(k) != v]
    print(f'VERIFY {base}: local {len(local)} files, on HF {len(hf)}, missing or different {len(miss)} {miss[:3]}')
EOF
echo "PUSH DONE $(date -u)"
