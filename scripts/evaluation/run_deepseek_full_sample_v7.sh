#!/usr/bin/env bash
# v7 = v5's pipeline (research, downloads, inference, builds unchanged) with v5's answering help moved from the prompt
# into tools the agent calls when it decides its question needs them:
#   VR_ANSWER_GUIDANCE=tools  the prompt keeps the bare baseline's rules and a short list of procedure tools
#                             (procedure_counting, _contact_attribution, _actor_actions, _evidence_ledger,
#                             _external_models, _optional_tools). Each returns its part of v5's guidance, word for word
#                             (tools/video_mcp_expanded_v5/tracking_workflow.py PROCEDURES).
#   VR_RESEARCH_BRIEF=tools   as v6: the prompt lists only the prepared models and built tools; research's reading of
#                             the question, routes and suggested steps are not shown (they caused most of v5's losses).
#   VR_EVIDENCE_GATE=off      as v6: no repair turns; the agent's own final ANSWER is scored.
#   VR_PROCEDURE_SET          v5 (default): v5's counting, contact, ledger and external-model guidance as procedures;
#                             measure: + find_occurrences, state_timeline, motion_measurement, option_check,
#                             inventory, text_timeline; plan: + measurement_plan (tracking_workflow.py).
# The prompt tells the agent to choose and call its procedures FIRST (each procedure tool states when it applies,
# with one worked example), and the 22 tools v5 never or almost never used on Video-Index are hidden
# (tracking_workflow.HIDDEN_TOOLS). v7a (2026-11-08) offered the procedures as optional and they were never called.
# Same arguments as run_deepseek_full_sample_v5.sh (including --prepare); use a new --base.
#   bash scripts/evaluation/run_deepseek_full_sample_v7.sh --dataset datasets/video_index_v1_1 --index 130 --base v7_test_01 --shell --whisper
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export VR_EVIDENCE_GATE=off VR_RESEARCH_BRIEF=tools VR_EVIDENCE_MAX_REPAIRS=0 VR_ANSWER_GUIDANCE=tools
export VR_PROCEDURE_SET="${VR_PROCEDURE_SET:-v5}"
echo "v7 procedure set: $VR_PROCEDURE_SET"
exec bash "$script_dir/run_deepseek_full_sample_v5.sh" "$@"
