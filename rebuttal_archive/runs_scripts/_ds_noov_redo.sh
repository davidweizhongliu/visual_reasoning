#!/usr/bin/env bash
# 2026-12-05 ~10:20 UTC: after the DeepSeek no-overview run (_ds_noov_resume.sh) ends, redo its error rows. They are
# dsh "TRANSPORT: DeepSeek Messages transport failed" crashes ~1 min in: stale cached DeepSeek file IDs for videos run
# before (memory dsh-file-id-cache: fix = move llm-deepseek/files-v3.json aside + delete its lock with NO agents
# running). API failures are retried under the scoring rules. Same harness, flags, workers, servers; no time limit.
R=/mnt/video/visual_reasoning/runs; D=/mnt/video/dsh_home/llm-deepseek
while ps -eo args | grep -qE "^bash $R/_ds_noov_resume\.sh"; do sleep 60; done
while pgrep -f "run_eval.py --jobs" >/dev/null || pgrep -f "vr_ablation/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 10; done
echo "no-overview run ended, no agents running $(date -u)"
ts=$(date -u +%Y%m%d%H%M)
[ -f $D/files-v3.json ] && mv $D/files-v3.json $D/files-v3.json.stale-$ts && echo "file-ID cache moved to files-v3.json.stale-$ts"
rm -f $D/files-v3.json.lock
n=0
for N in vi144_vtools_v05noov_01 vstat_yt100_v05noov_01 vstat_selfrec100_v05noov_01 vstat_ytnum100_v05noov_01; do
  n=$((n + $(python3 - "$R/$N" <<'EOF'
import json,sys,os,shutil
d=sys.argv[1]; ts='transport_20261205'
rows=[json.loads(l) for l in open(f'{d}/predictions.jsonl')]
bad=[r for r in rows if r.get('error')]; good=[r for r in rows if not r.get('error')]
if bad:
    open(f'{d}/predictions_{ts}.jsonl','a').writelines(json.dumps(r)+'\n' for r in bad)
    os.makedirs(f'{d}/traces_{ts}',exist_ok=True)
    for r in bad:
        t=r.get('trace')
        if t and os.path.isdir(t): shutil.move(t, f'{d}/traces_{ts}/')
    open(f'{d}/predictions.jsonl','w').writelines(json.dumps(r)+'\n' for r in good)
print(len(bad))
EOF
)))
done
echo "error rows moved aside: $n"
[ "$n" -gt 0 ] || { echo "nothing to redo $(date -u)"; exit 0; }
bash $R/_ds_noov_resume.sh
echo "DS NOOV REDO DONE $(date -u)"
