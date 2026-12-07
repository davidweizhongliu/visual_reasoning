#!/usr/bin/env bash
# 2026-12-06 (user: "Just the 7 then"): rerun with NO INTERNET the 7 DeepSeek video-plan questions whose planner used the
# internet (leak audit) and that earned credit: VI q25; YT-num q43 (partial), q83, q1042, q1110; YT-MCQ q1225, q1493.
# Old rows -> <run>/predictions_netleak_20261206.jsonl, traces -> <run>/traces_netleak_20261206/. Same flags as the
# video-plan runs (_plan_agent_nocap.sh): own planner (--plan-agent), no check turn, --timeout 999999 (no limit), plus
# VT_NET_ISOLATE=1 (loopback only + DeepSeek API via the allowlisting proxy; .git/HF caches hidden; private /tmp).
set -euo pipefail
export PATH=$HOME/.nvm/versions/node/v26.13.0/bin:$HOME/.local/bin:$PATH
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home VT_SERVERS_PER_GPU=1 VT_SERVER_MEMORY_MAX=20G VT_GPUS=0,1,2,3
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 OPENCV_FOR_THREADS_NUM=8 VT_NET_ISOLATE=1
export XDG_RUNTIME_DIR=/run/user/$(id -u)
R=/mnt/video/visual_reasoning/runs; SC=/mnt/video/visual_reasoning/harness
HIDE=$(grep -o '^HIDE=[^ ]*' $R/_plan_agent_nocap.sh | cut -d= -f2-)
CHK=$(bash $R/_agent_netblock.sh check 2>&1 || true)  # captured: grep -q in a pipe + pipefail gave a false "not up"
[ "$(grep -c -- "-j REJECT" <<<"$CHK")" -ge 2 ] || { echo "net block not up: stop"; exit 1; }
PX=$(pgrep -f "_agent_egress_proxy.py 47950" || true); [ -n "$PX" ] || { echo "egress proxy not running: stop"; exit 1; }
python3 - <<'PY'
import json, os, shutil
R = '/mnt/video/visual_reasoning/runs/'
for j in json.load(open(R + '_ds_netleak7_jobs.json')):
    d = R + j['name']; idx = set(j['indices'])
    rows = [l for l in open(d + '/predictions.jsonl') if l.strip()]
    keep = [l for l in rows if json.loads(l)['index'] not in idx]
    aside = [l for l in rows if json.loads(l)['index'] in idx]
    with open(d + '/predictions_netleak_20261206.jsonl', 'a') as f: f.writelines(aside)
    with open(d + '/predictions.jsonl', 'w') as f: f.writelines(keep)
    os.makedirs(d + '/traces_netleak_20261206', exist_ok=True)
    for i in idx:
        t = f'{d}/traces/q{i:04d}'
        if os.path.isdir(t): shutil.move(t, f'{d}/traces_netleak_20261206/q{i:04d}')
    print(j['name'], 'moved aside rows', len(aside), 'for', sorted(idx))
PY
cd /mnt/video/vr_ablation/harness && VT_SANDBOX_HIDE=$HIDE .venv/bin/python run_eval.py --jobs $R/_ds_netleak7_jobs.json \
  --runs $R --workers 7 --timeout 999999 --vtools --overview --origins --speech-overview --plan-agent 2>&1 | tee -a $R/_ds_netleak7.log
for N in vi144_vtools_v05planagent_01 vstat_ytnum100_v05planagent_01 vstat_yt100_v05planagent_01; do
  $SC/.venv/bin/python $SC/score.py $R/$N 2>&1 | tee -a $R/$N.log
done
echo "NETLEAK7 RERUN DONE $(date -u)" | tee -a $R/_ds_netleak7.log
