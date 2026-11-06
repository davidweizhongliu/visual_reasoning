#!/usr/bin/env bash
# v6 = v5 with two answering-stage changes (research, downloads, inference, builds and tools are unchanged):
#   VR_EVIDENCE_GATE=off   no evidence gate and no repair turns: the agent's own final ANSWER is always the one scored.
#                          The evidence check still runs once, as a record only; a run that ends with no ANSWER line
#                          (e.g. a provider error) still fails so it can be rerun. The answering instructions say "End
#                          with your final ANSWER line; for multiple choice give the option letter" and have no
#                          Repair paragraph.
#   VR_RESEARCH_BRIEF=tools the brief lists only the prepared models and built tools (no reading of the question,
#                          ambiguities, definitions, routes, plans or suggested steps; no run-or-dismiss rule).
# The step-by-step workflow text (record observations, submit_evidence_answer) is still in the prompt, unenforced.
# Same arguments as run_deepseek_full_sample_v5.sh (including --prepare); use a new --base.
#   bash scripts/evaluation/run_deepseek_full_sample_v6.sh --dataset datasets/fable_test_data --index 6 --base v6_test_01 --shell
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export VR_EVIDENCE_GATE=off VR_RESEARCH_BRIEF=tools VR_EVIDENCE_MAX_REPAIRS=0
exec bash "$script_dir/run_deepseek_full_sample_v5.sh" "$@"
