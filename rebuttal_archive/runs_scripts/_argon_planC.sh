#!/usr/bin/env bash
# Plan C, 2026-12-06 ~22:00 UTC (user): both projects throttled (Google-side 429s after ~20-30 min of load, not our
# quota: 3% used); more agents only pile retries onto a throttled project. Plan B stopped by PID. Same as Plan B with
# fewer agents: video plan 10 on vt-argon3; flat 5 on the original project, +10 on vt-argon3 once the video plan ends;
# API-failure passes 5. Flat smoke already passed (21:25) -> not rerun. No OpenRouter (user).
# Plan B, 2026-12-06 ~21:15 UTC (user: "Let's go with B"). The video-plan rerun on the original project was stopped by PID
# (429 throttle, ~1 q/min); finisher v2 stopped (replaced by this). Overflow rows were classified first
# (_argon_classify_overflow.py). Two Vertex projects at once:
#  A. Argon video plan, remaining questions, on vt-argon3 (relay :47901), 20 agents (user cap), then up to 2 passes for
#     API failures (10 agents).
#  B. Argon flat tools on the ORIGINAL project (relay :47900): smoke HSS q2/q3 (2 agents) -> 444 at 8 agents.
#     When A is done, a second flat instance joins on vt-argon3 (20 agents); NATIVE_CLAIM=1 makes the two share the
#     questions without doing any twice. Then up to 2 passes for API failures on vt-argon3 (10 agents).
# vt servers 1/GPU per launch: A 4 + B 4 (+ B2 4 after A) + DeepSeek dsnocap 4 <= 12.
# All: own plans (vplan: own planner, no reuse; flat: _argon_plans.json, no DeepSeek fallback), NO_CHECK=1, no time limit
# (launcher default --timeout 0), overlay, agent-session error guard (overflow -> final wrong; other API error -> rerun).
set -u
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
FW=/mnt/video/visual_reasoning/scripts/runs/_native_flatovl.sh
cd $R
log() { echo "[planC $(date -u +%H:%M:%S)] $*"; }
probe() { [ "$(curl -s -m 300 -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:$1/v1beta/models/gemini-4-argon:generateContent \
  -H 'content-type: application/json' -d '{"contents":[{"role":"user","parts":[{"text":"Say OK"}]}],"generationConfig":{"maxOutputTokens":5}}')" = 200 ]; }
left() {   # $1 glob of run folders: questions without a final row (answered, or oversize = final wrong)
  /usr/bin/python3 - "$1" <<'PY'
import sys, json, glob, os
n = 0
for d in glob.glob(sys.argv[1]):
    picked = set(json.load(open(d + '/run.json'))['picked'])
    rows = [json.loads(l) for l in open(d + '/predictions.jsonl') if l.strip()] if os.path.exists(d + '/predictions.jsonl') else []
    fin = {r['index'] for r in rows if (not r.get('error') and r.get('prediction'))
           or 'input token count exceeds' in str(r.get('error'))}
    n += len(picked - fin)
print(n)
PY
}

export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export NATIVE_GEMINI_ROUTE=vertex VT_GPUS=0,1,2,3 VT_SCREEN_MODEL=gemini-4-argon AGENT=gemini MODEL=gemini-4-argon
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/vr_native_tools/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs:/mnt/video/vr_native_flatovl/harness/question_plans.json
export VT_SERVERS_PER_GPU=1 NATIVE_CLAIM=1
unset TIMEOUT                      # launcher default 0 = no time limit
for port in 47901 47900; do   # throttled projects may 429 for a while: retry up to 30 min
  for t in $(seq 1 30); do probe $port && break; log "relay :$port probe not 200 (try $t)"; sleep 60; done
  probe $port || { log "relay :$port still failing after 30 min: stop"; exit 1; }
done

# A. video plan on vt-argon3
( export VERTEX_RELAY=http://127.0.0.1:47901
  log "A: video plan: $(left '*_native_argon_vplanown_ovl') questions left; 10 agents on vt-argon3"
  NAME=_argon_vplan_ovl_v4 WORKERS=10 bash $SO --plan-agent --jobs $R/_argon_vplan_ovl_jobs.json
  for pass in 2 3; do
    n=$(left '*_native_argon_vplanown_ovl'); log "A: $n video-plan questions without a final row before pass $pass"
    [ "$n" = 0 ] && break
    NAME=_argon_vplan_ovl_v4_pass$pass WORKERS=5 bash $SO --plan-agent --jobs $R/_argon_vplan_ovl_jobs.json
  done
  log "A: ARGON VIDEO PLAN DONE ($(left '*_native_argon_vplanown_ovl') without a final row)" ) &
A=$!

# B. flat tools on the original project
smoke_ok() {   # as _argon_queue.sh (flat: no planner checks) + flat tools + no time limit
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
FLAT="--plan-file $R/_argon_plans.json --tools models"
smoke_ok dev_native_argon_flat_ovl_smoke || { log "B: flat smoke (21:25) not OK: stop"; wait $A; exit 1; }
log "B: flat (smoke passed 21:25); 5 agents on the original project"
( VERTEX_RELAY=http://127.0.0.1:47900 NAME=_argon_flat_ovl_c1 WORKERS=5 bash $FW $FLAT --jobs $R/_argon_flat_ovl_jobs.json
  log "B: flat instance 1 (original project) done" ) &
B1=$!

wait $A
if kill -0 $B1 2>/dev/null; then
  while pgrep -f "vr_native_ovl/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 10; done
  log "B: video plan done; flat instance 2 joins on vt-argon3 at 10 agents ($(left '*_native_argon_flatown_ovl') left)"
  VERTEX_RELAY=http://127.0.0.1:47901 NAME=_argon_flat_ovl_c2 WORKERS=10 bash $FW $FLAT --jobs $R/_argon_flat_ovl_jobs.json
  log "B: flat instance 2 (vt-argon3) done"
fi
wait $B1
for pass in 2 3; do
  n=$(left '*_native_argon_flatown_ovl'); log "B: $n flat questions without a final row before pass $pass"
  [ "$n" = 0 ] && break
  while pgrep -f "vr_native_flatovl/harness/.venv/bin/python -m vtools.server" >/dev/null; do sleep 10; done
  VERTEX_RELAY=http://127.0.0.1:47901 NAME=_argon_flat_ovl_c_pass$pass WORKERS=5 bash $FW $FLAT --jobs $R/_argon_flat_ovl_jobs.json
done
log "ARGON PLAN C DONE (video plan left $(left '*_native_argon_vplanown_ovl'), flat left $(left '*_native_argon_flatown_ovl'))"
