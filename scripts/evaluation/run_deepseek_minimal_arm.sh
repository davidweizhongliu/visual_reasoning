#!/usr/bin/env bash
# Ablation arm A: DeepSeek with the normal question prompt and the same answering tools
# (video, SAM3, D4RT, dense scan, external models, actor/identity views), but WITHOUT the
# workflow/counting guidance, evidence gate, logic reviewer or repair turns. The agent's own
# final ANSWER line is scored. Uses existing research/inference outputs (a handoff).
#
#   bash scripts/evaluation/run_deepseek_minimal_arm.sh --base minimal_q8 --reps 3 --index 8 \
#     --inference scripts/evaluation/results/expanded_pipeline/boxing_volleyball_handoff/handoff.json
#
# --shell keeps DeepSeek's own shell and file tools (bash/ffmpeg) next to the video tools
# (deepseek_shell.patch.yml); web and sub-agents stay off.
#
# Each repetition is its own tag <base>_r<k> (runs in parallel); results are in
# results/expanded/agent_traces/deepseek_<base>_r<k>/, graded automatically.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

base="" reps=3 inference="" workers=1 indices=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --reps) reps="$2"; shift 2 ;;
    --inference) inference="$2"; shift 2 ;;
    --workers) workers="$2"; shift 2 ;;
    --index) indices+=(--index "$2"); shift 2 ;;
    --shell) export VR_DEEPSEEK_PATCH="$script_dir/../../tools/video_mcp_v2/deepseek_shell.patch.yml"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$base" && -n "$inference" ]] || { echo "--base and --inference are required" >&2; exit 2; }
[[ "$reps" =~ ^[1-9][0-9]*$ ]] || { echo "--reps must be a positive integer" >&2; exit 2; }

export VR_MINIMAL_GUIDANCE=1 VR_LOGIC_REVIEW=off VR_EVIDENCE_MAX_REPAIRS=0 VR_SECOND_OPINIONS=off
logs="$script_dir/results/expanded_pipeline/${base}_minimal_logs"
mkdir -p "$logs"
pids=()
for k in $(seq 1 "$reps"); do
  tag="${base}_r${k}"
  echo "[r$k] started $(date '+%F %T')  tag $tag  log $logs/r$k.log"
  bash "$script_dir/run_deepseek_expanded.sh" --inference "$inference" --workers "$workers" --tag "$tag" \
    "${indices[@]}" >> "$logs/r$k.log" 2>&1 &
  pids+=($!)
done
status=0
for k in "${!pids[@]}"; do
  if wait "${pids[$k]}"; then echo "[r$((k+1))] finished"; else echo "[r$((k+1))] NEEDS ATTENTION; see $logs/r$((k+1)).log"; status=1; fi
done
for k in $(seq 1 "$reps"); do
  f="$script_dir/results/expanded/agent_traces/deepseek_${base}_r${k}/agent_predictions_deepseek_${base}_r${k}_lmms_eval_graded.jsonl"
  [[ -f "$f" ]] && python3 -c "
import json,sys
for l in open(sys.argv[1]): r=json.loads(l); print('r$k', 'Q'+str(r['index']), 'gold', r['answer'], 'pred', r['prediction'], 'score', r['score'])" "$f"
done
exit $status
