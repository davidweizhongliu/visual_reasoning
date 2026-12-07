#!/usr/bin/env bash
# 2026-12-06 ~08:10 UTC (the user: "let's queue the other two Argon ablations as using the overlay version"; overlay led
# text on every row at 438/444). Argon's remaining runs, in order, after Sol's video-plan launches end (GPUs full until then):
#  1. (alongside step 3) rerun the 5 overlay rows our relay restart broke (q92, q288, q1385, q833, q816; _argon_ovl_rerun_jobs.json; q267 Node
#     OOM counts wrong) - same settings, 5 agents, 4 servers (1/GPU).
#  2. log the fixed mode rule's result (argon_mode.py) for the record; mode = overlay by the user's decision.
#  3. Argon video-watching plan, overlay: vr_native_ovl --plan-agent (Gemini planner, 900 s cap removed). Smoke HSS q2/q3,
#     then 444 at 30 agents, 8 servers (2/GPU).
#  4. Argon flat tools, overlay: waits for the overlay+flat-tools build (marker written only after review + test), smoke,
#     then 444 at 30 agents.
# All: Vertex (vt-argon-2) via the relay (overview image check off since 05:07), own plans, no check turn, no time limit.
R=/mnt/video/visual_reasoning/runs; SO=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
FLAT_READY=/mnt/video/vtdev/flat_ovl_ready
cd $R
while pgrep -f "native.py .*--name _sol_vplan_" >/dev/null; do sleep 60; done
while pgrep -f "vt_shared_servers.py $R/_vt_servers_solvplan" >/dev/null; do sleep 10; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = 0 ]; do sleep 10; done
echo "Sol video-plan ended, GPUs free $(date -u)"
export VT_RUNS=$R OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 NO_CHECK=1
export NATIVE_GEMINI_ROUTE=vertex VT_GPUS=0,1,2,3 VT_SCREEN_MODEL=gemini-4-argon AGENT=gemini MODEL=gemini-4-argon
export VT_SANDBOX_HIDE_EXTRA=/mnt/video/visual_reasoning/harness/question_plans.json:/mnt/video/visual_reasoning/scripts/cache:/mnt/video/vr_ablation/harness/question_plans.json:/mnt/video/vr_ablation/runs/_cache:/mnt/video/vr_ablation_tools/harness/question_plans.json:/mnt/video/vr_native/harness/question_plans.json:/mnt/video/vr_native_ovl/harness/question_plans.json:/mnt/video/vr_native_tools/harness/question_plans.json:/mnt/video/cache/huggingface/hub/datasets--Video-Index--Video-Index-v1-1:/mnt/video/cache/huggingface/hub/datasets--dl3533--vt-harness-runs
probe() { [ "$(curl -s -m 300 -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:47900/v1beta/models/gemini-4-argon:generateContent \
  -H 'content-type: application/json' -d '{"contents":[{"role":"user","parts":[{"text":"Say OK"}]}],"generationConfig":{"maxOutputTokens":5}}')" = 200 ]; }
probe || { echo "Vertex probe failed: stop"; exit 1; }

# 1. reruns
# reruns run alongside step 3 (5 + 30 agents fit the Vertex quota; 4 + 8 servers = 12 slots)
( VT_SERVERS_PER_GPU=1 NAME=_argon_ovl_vertex_rerun WORKERS=5 bash $SO --plan-file $R/_argon_plans.json --jobs $R/_argon_ovl_rerun_jobs.json
  echo "ARGON OVERLAY RERUN DONE $(date -u)" ) &
sleep 120     # let the rerun's 4 servers load before the next launch starts its 8

# 2. mode
/mnt/video/vr_native/harness/.venv/bin/python /mnt/video/vtdev/scripts/argon_mode.py | tee $R/_argon_mode.txt
echo "mode rule result: $(tail -1 $R/_argon_mode.txt) (user decided overlay at 438/444)"

smoke_ok() {   # $1 smoke prefix, $2 plan_source text, $3 1 = planner checks
  for n in a b; do
    d=$R/${1}_$n
    grep -q "${1}_$n: .* 0 errors" $R/$1.log || { echo "smoke $n: errors: stop"; return 1; }
    grep -qF "\"plan_source\": \"$2\"" $d/run.json || { echo "smoke $n: wrong plan source: stop"; return 1; }
    grep -q '"no_check": true' $d/run.json || { echo "smoke $n: check turn on: stop"; return 1; }
    grep -q '"observation": "overlay"' $d/run.json || { echo "smoke $n: not the overlay arm: stop"; return 1; }
    if [ "$3" = 1 ]; then
      pj=$(ls $d/traces/q*/plan/plan.json 2>/dev/null | head -1)
      [ -n "$pj" ] || { echo "smoke $n: no planner trace: stop"; return 1; }
      python3 - "$pj" "$(dirname $(dirname $pj))/overview_log.txt" <<'PY' || { echo "smoke $n: planner plan missing or not used: stop"; return 1; }
import json, sys
p = json.load(open(sys.argv[1]))['plan']
l = open(sys.argv[2]).readline()
assert p and p.get('things') is not None, 'planner gave no plan'
assert l.startswith('plan: ') and json.loads(l[6:]) == p, 'overview used another plan'
print('  plan:', json.dumps(p)[:160])
PY
      pc=$(cat $d/traces/q*/plan/stdout*.jsonl 2>/dev/null | grep -c '"type":"tool_use"')
      [ "$pc" -gt 0 ] || { echo "smoke $n: planner made no tool calls (did not watch): stop"; return 1; }
    fi
    c=$(cat $d/traces/q*/stdout.jsonl 2>/dev/null | grep -c '"type":"tool_use"')
    [ "$c" -gt 0 ] || { echo "smoke $n: no tool calls in the answer session: stop"; return 1; }
    echo "smoke $n OK: answer $c tool calls"
  done
}

# 3. video-watching plan (overlay)
export VT_SERVERS_PER_GPU=2
NAME=dev_native_argon_vplan_ovl_smoke WORKERS=2 bash $SO --plan-agent --jobs $R/_argon_vplan_ovl_smoke_jobs.json
smoke_ok dev_native_argon_vplan_ovl_smoke 'own agent that may watch the video (--plan-agent)' 1 || exit 1
echo "Argon video-plan smoke OK, main $(date -u)"
NAME=_argon_vplan_ovl_main WORKERS=30 bash $SO --plan-agent --jobs $R/_argon_vplan_ovl_jobs.json
echo "ARGON VIDEO PLAN DONE $(date -u)"

# 4. flat tools (overlay): needs the overlay+flat build
until [ -e $FLAT_READY ]; do echo "waiting for the overlay+flat-tools build $(date -u)"; sleep 600; done
FW=$(cat $FLAT_READY)          # the build's launcher wrapper (written by the build after its test passes)
NAME=dev_native_argon_flat_ovl_smoke WORKERS=2 bash $FW --plan-file $R/_argon_plans.json --tools models --jobs $R/_argon_flat_ovl_smoke_jobs.json
smoke_ok dev_native_argon_flat_ovl_smoke 'own (--plan-file)' 0 || exit 1
echo "Argon flat-tools smoke OK, main $(date -u)"
NAME=_argon_flat_ovl_main WORKERS=30 bash $FW --plan-file $R/_argon_plans.json --tools models --jobs $R/_argon_flat_ovl_jobs.json
echo "ARGON FLAT TOOLS DONE $(date -u)"
