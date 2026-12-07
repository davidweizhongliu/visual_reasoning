#!/usr/bin/env bash
# Push Gemini 4 Argon v5 (native CLI) to HF video_index_native/, after its no-answer redo finishes. Verifies sizes.
set -euo pipefail
R=/mnt/video/visual_reasoning/runs; RUN=vi144_native_argon_v5; PY=/mnt/video/visual_reasoning/harness/.venv/bin/python
cd $R
while ps -eo args | grep -q "[n]ative.py.*--name $RUN "; do sleep 30; done
echo "$RUN finished at $(date -u)"
# final numbers into the README row
SCORE=$(python3 - <<'EOF'
import json
rows={}
for l in open('vi144_native_argon_v5/predictions.jsonl'):
    r=json.loads(l)
    if r['index'] not in rows or not r.get('error'): rows[r['index']]=r
right=sum(bool(r.get('correct')) for r in rows.values()); na=sorted(i for i,r in rows.items() if r.get('error') or not r.get('prediction'))
print(f"{right}/144 (leaderboard bare: 59/144); {len(na)} no answer{'s' if len(na)!=1 else ''}{': q' + ', q'.join(map(str,na)) if na else ''}")
EOF
)
echo "score: $SCORE"
python3 - "$SCORE" <<'EOF'
import re, sys
p='/mnt/video/visual_reasoning/runs/_hf_README.md'; s=open(p).read()
s=re.sub(r'(\| `video_index_native/vi144_native_argon_v5` \| Gemini 4 Argon, Gemini CLI 0\.57\.0, v5 \| )[^|\n]*\|', lambda m: m.group(1)+sys.argv[1]+' |', s)
s=s.replace("`predictions.jsonl` rows record `wall_seconds`; questions with no answer are listed in the README of each run.",
            "`predictions.jsonl` rows record `wall_seconds`; questions with no answer (empty provider replies) are listed in the table.")
open(p,'w').write(s)
EOF
mkdir -p _hf_stage/video_index_native && rm -rf _hf_stage/video_index_native/$RUN && mkdir -p _hf_stage/video_index_native/$RUN
cp -al $RUN/predictions.jsonl $RUN/run.json $RUN/traces _hf_stage/video_index_native/$RUN/
cp $RUN.log _hf_stage/video_index_native/$RUN.log
cp _hf_README.md _hf_stage/README.md
echo "x00 paths: $(find _hf_stage/video_index_native/$RUN -path '*/x00*' | wc -l)"
$PY _hf_upload_parts.py video_index_native/$RUN video_index_native/$RUN.log README.md
$PY - <<'EOF'
import os
from huggingface_hub import HfApi
RUN='vi144_native_argon_v5'; base=f'video_index_native/{RUN}'
hf={f.path[len(base)+1:]: f.size for f in HfApi().list_repo_tree('dl3533/vt-harness-runs', repo_type='dataset', path_in_repo=base, recursive=True) if getattr(f,'size',None) is not None}
local={}
for dp,_,fs in os.walk(f'_hf_stage/{base}'):
    for f in fs:
        p=os.path.join(dp,f); local[os.path.relpath(p, f'_hf_stage/{base}')]=os.path.getsize(p)
miss=[k for k,v in local.items() if hf.get(k)!=v]
print(f'VERIFY: local {len(local)} files, on HF {len(hf)}, missing or different {len(miss)} {miss[:3]}')
EOF
echo "PUSH DONE"
