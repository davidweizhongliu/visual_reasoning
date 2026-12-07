#!/usr/bin/env bash
# 2026-12-07 (user: "Try it again"): rerun DeepSeek video-plan YT-num q673 (DeepSeek API stop reason "refusal", dsh crashed
# MALFORMED_RESPONSE). Network-isolated like the netleak7 reruns (reboot wiped isolation; restored).
# Old rows -> <run>/predictions_refusal_20261207.jsonl, traces -> <run>/traces_refusal_20261207/. Same flags as the
# video-plan runs (_plan_agent_nocap.sh): own planner (--plan-agent), no check turn, --timeout 999999 (no limit), plus
# VT_NET_ISOLATE=1 (loopback only + DeepSeek API via the allowlisting proxy; .git/HF caches hidden; private /tmp).
set -euo pipefail
export PATH=$HOME/.nvm/versions/node/v26.13.0/bin:$HOME/.local/bin:$PATH
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home VT_SERVERS_PER_GPU=1 VT_SERVER_MEMORY_MAX=20G VT_GPUS=2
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
for j in json.load(open(R + '_ds_q673_jobs.json')):
    d = R + j['name']; idx = set(j['indices'])
    rows = [l for l in open(d + '/predictions.jsonl') if l.strip()]
    keep = [l for l in rows if json.loads(l)['index'] not in idx]
    aside = [l for l in rows if json.loads(l)['index'] in idx]
    with open(d + '/predictions_refusal_20261207.jsonl', 'a') as f: f.writelines(aside)
    with open(d + '/predictions.jsonl', 'w') as f: f.writelines(keep)
    os.makedirs(d + '/traces_refusal_20261207', exist_ok=True)
    for i in idx:
        t = f'{d}/traces/q{i:04d}'
        if os.path.isdir(t): shutil.move(t, f'{d}/traces_refusal_20261207/q{i:04d}')
    print(j['name'], 'moved aside rows', len(aside), 'for', sorted(idx))
PY
cd /mnt/video/vr_ablation/harness && VT_SANDBOX_HIDE=$HIDE .venv/bin/python run_eval.py --jobs $R/_ds_q673_jobs.json \
  --runs $R --workers 1 --timeout 999999 --vtools --overview --origins --speech-overview --plan-agent 2>&1 | tee -a $R/_ds_q673.log
for N in vstat_ytnum100_v05planagent_01; do
  $SC/.venv/bin/python $SC/score.py $R/$N 2>&1 | tee -a $R/$N.log
done
echo "Q673 RERUN DONE $(date -u)" | tee -a $R/_ds_q673.log
