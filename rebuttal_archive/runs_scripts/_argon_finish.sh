#!/usr/bin/env bash
# v2, 2026-12-06 ~21:05 UTC (user: cost OK if it runs once; use the original project AND vt-argon3 at the same time;
# vt-argon3 at 20 agents, not 30). After the Argon video-plan rerun (_argon_vplan_rerun.sh, PID 120520) ends:
#  1. classify its no-answer rows: Gemini context overflow -> oversize row (wrong, not rerun; user ruling 20:35)
#  2. in parallel:
#     A. video plan pass 2 on the ORIGINAL project (relay :47900), 15 agents, 1 vt server/GPU: API failures only
#     B. flat tools on vt-argon3 (relay :47901, tmux vertexrelay3), 1 vt server/GPU: smoke (HSS q2/q3) -> 444 at 20
#        agents -> up to 2 passes for API-error rows (rule: API failures we caused are rerun)
#  GPU slots: A 4 + B 4 + DeepSeek dsnocap 4 = 12 (cap 12).
# The flat-tools marker stays held (flat_ovl_ready.held_finish): argonqueue2 never starts flat tools; this script runs
# them instead, with the same launcher, plans, jobs, smoke checks and settings as the queue's step 4.
# All: own plans, NO_CHECK=1, no time limit (launcher default --timeout 0), overlay, Vertex via a relay.
set -u
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
FW=/mnt/video/visual_reasoning/scripts/runs/_native_flatovl.sh
cd $R
log() { echo "[finish $(date -u +%H:%M:%S)] $*"; }
probe() { [ "$(curl -s -m 300 -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:$1/v1beta/models/gemini-4-argon:generateContent \
  -H 'content-type: application/json' -d '{"contents":[{"role":"user","parts":[{"text":"Say OK"}]}],"generationConfig":{"maxOutputTokens":5}}')" = 200 ]; }

log "waiting for the video-plan rerun (PID 120520)"
while kill -0 120520 2>/dev/null; do sleep 60; done
while pgrep -f "native.py .*--name _argon_vplan_ovl_rerun" >/dev/null; do sleep 30; done
while pgrep -f "vr_native_ovl/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 10; done
log "rerun ended"

# 1. classify
/usr/bin/python3 - <<'PY' || { echo "classify failed: stop"; exit 1; }
import json, glob, os
R = '/mnt/video/visual_reasoning/runs/'; RUL = '/mnt/video/vtdev/notes/oversize_wrong.json'
rul = json.load(open(RUL))
def last_result(trace):
    so, sr = trace + '/stdout.jsonl', trace + '/stdout_resume.jsonl'
    fs = [so] if os.path.exists(so) else []
    if os.path.exists(sr) and (not fs or os.path.getmtime(sr) >= os.path.getmtime(so)):
        fs.append(sr)                       # the resume of the latest attempt only (an older one is stale)
    res = [json.loads(l) for f in fs for l in open(f, errors='replace') if '"type":"result"' in l]
    return res[-1] if res else None
for f in sorted(glob.glob(R + '*_native_argon_vplanown_ovl/predictions.jsonl')):
    run = f.split('/')[-2]; rows = [json.loads(l) for l in open(f) if l.strip()]
    answered = {r['index'] for r in rows if not r.get('error') and r.get('prediction')}
    final = {r['index'] for r in rows if r.get('error') and 'input token count exceeds' in str(r['error'])}
    last = {}
    for r in rows:
        if r.get('prediction') is None and not r.get('error'): last[r['index']] = r
    add = []
    for i, r in sorted(last.items()):
        if i in answered or i in final: continue
        e = last_result(r['trace'])
        msg = str(((e or {}).get('error') or {}).get('message', ''))
        if e and e.get('status') == 'error' and 'input token count exceeds' in msg:
            add.append(i)
            row = dict(r, error='oversize: input token count exceeds the limit (classified from the trace after the run)',
                       correct=None, prediction=None, first_answer=None, answer_line_found=False)
            with open(f, 'a') as fh: fh.write(json.dumps(row, ensure_ascii=False) + '\n')
        else:
            print(f'  {run} q{i}: no answer, not overflow (status {e and e.get("status")}): redone in pass 2')
    byidx = {r['index']: r for r in rows}
    for i in rul.get(run, []):          # the 6 known VI overflows: also final for native.py
        if i not in final and i not in add:
            row = dict(byidx[i], prediction=None, first_answer=None, correct=None, answer_line_found=False,
                       error='oversize: input token count exceeds the limit (user ruling 20:35)')
            with open(f, 'a') as fh: fh.write(json.dumps(row, ensure_ascii=False) + '\n')
    if add:
        rul[run] = sorted(set(rul.get(run, [])) | set(add))
    print(f'  {run}: newly classified overflow {add}')
json.dump(rul, open(RUL, 'w'), indent=1)
PY

# common environment (as _argon_vplan_rerun.sh / _argon_queue.sh)
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export NATIVE_GEMINI_ROUTE=vertex VT_GPUS=0,1,2,3 VT_SCREEN_MODEL=gemini-4-argon AGENT=gemini MODEL=gemini-4-argon
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/vr_native_tools/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs:/mnt/video/vr_native_flatovl/harness/question_plans.json
export VT_SERVERS_PER_GPU=1
unset TIMEOUT                      # launcher default 0 = no time limit

# A. video plan pass 2 on the original project
( probe 47900 || { log "A: relay :47900 probe failed: pass 2 not started"; exit 1; }
  VERTEX_RELAY=http://127.0.0.1:47900 NAME=_argon_vplan_ovl_rerun2 WORKERS=15 bash $SO --plan-agent --jobs $R/_argon_vplan_ovl_jobs.json
  log "A: ARGON VIDEO PLAN PASS 2 DONE" ) &
A=$!

# B. flat tools on vt-argon3
smoke_ok() {   # as _argon_queue.sh (flat: no planner checks) + tools=models
  for n in a b; do
    d=$R/${1}_$n
    grep -q "${1}_$n: .* 0 errors" $R/$1.log || { echo "smoke $n: errors: stop"; return 1; }
    grep -qF '"plan_source": "own (--plan-file)"' $d/run.json || { echo "smoke $n: wrong plan source: stop"; return 1; }
    grep -q '"no_check": true' $d/run.json || { echo "smoke $n: check turn on: stop"; return 1; }
    grep -q '"observation": "overlay"' $d/run.json || { echo "smoke $n: not the overlay arm: stop"; return 1; }
    grep -q '"tools": "models"' $d/run.json || { echo "smoke $n: not flat tools: stop"; return 1; }
    grep -q '"timeout": 0' $d/run.json || { echo "smoke $n: time limit set: stop"; return 1; }
    c=$(cat $d/traces/q*/stdout.jsonl 2>/dev/null | grep -c '"type":"tool_use"')
    [ "$c" -gt 0 ] || { echo "smoke $n: no tool calls in the answer session: stop"; return 1; }
    echo "smoke $n OK: answer $c tool calls"
  done
}
export VERTEX_RELAY=http://127.0.0.1:47901
probe 47901 || { log "B: relay :47901 (vt-argon3) probe failed: stop"; wait $A; exit 1; }
NAME=dev_native_argon_flat_ovl_smoke WORKERS=2 bash $FW --plan-file $R/_argon_plans.json --tools models --jobs $R/_argon_flat_ovl_smoke_jobs.json
smoke_ok dev_native_argon_flat_ovl_smoke || { log "B: flat smoke failed: stop"; wait $A; exit 1; }
log "B: flat smoke OK, main (20 agents, vt-argon3)"
NAME=_argon_flat_ovl_main WORKERS=20 bash $FW --plan-file $R/_argon_plans.json --tools models --jobs $R/_argon_flat_ovl_jobs.json
log "B: ARGON FLAT TOOLS MAIN DONE"
for pass in 2 3; do
  n=$(cat $R/*_native_argon_flatown_ovl/predictions.jsonl | /usr/bin/python3 -c "
import sys, json
rows = [json.loads(l) for l in sys.stdin if l.strip()]
k = lambda r: (r['item_id'], r['index'])
ok = {k(r) for r in rows if (not r.get('error') and r.get('prediction')) or 'input token count exceeds' in str(r.get('error'))}
print(len({k(r) for r in rows} - ok))")
  log "B: flat tools: $n questions without a final row before pass $pass"
  [ "$n" = 0 ] && break
  while pgrep -f "vr_native_flatovl/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 10; done
  NAME=_argon_flat_ovl_rerun$pass WORKERS=10 bash $FW --plan-file $R/_argon_plans.json --tools models --jobs $R/_argon_flat_ovl_jobs.json
done
wait $A
log "ARGON FINISH DONE"
