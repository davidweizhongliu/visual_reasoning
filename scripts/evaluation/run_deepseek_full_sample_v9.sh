#!/usr/bin/env bash
# v9 = v5 unchanged except the research brief: VR_RESEARCH_BRIEF=leads keeps research's observations (what things
# are, what happens, and what it did NOT see) as explicitly unverified leads with their time windows, and removes only
# its verdicts on answer options and guesses at the answer (inference/brief_sanitizer.py, LEADS_INSTRUCTIONS).
# The middle option between v5 (observations passed on as fact) and v8 (observations deleted): on vidx_brief5 q142,
# v8's deletion of a correct negative observation flipped the answer to the option that observation ruled out.
# Same arguments as run_deepseek_full_sample_v5.sh; use a new --base.
#   bash scripts/evaluation/run_deepseek_full_sample_v9.sh --dataset datasets/video_index_v1_1 --index 31 --base v9_test_01 --shell --whisper
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
unset VR_EVIDENCE_GATE VR_EVIDENCE_MAX_REPAIRS VR_ANSWER_GUIDANCE
# Also offers the three measuring tools (video_compare_extent, video_depth, video_referent_view) as optional calls with
# no procedures or gates (VR_MEASURE_TOOLS=1, default here; set VR_MEASURE_TOOLS=0 to leave v5's tool set unchanged).
export VR_RESEARCH_BRIEF=leads VR_PROCEDURE_SET="${VR_PROCEDURE_SET:-v5}" VR_MEASURE_TOOLS="${VR_MEASURE_TOOLS:-1}"
case "$VR_PROCEDURE_SET" in v5|inspect|inspect2|planonly) ;; *) echo "v9 supports VR_PROCEDURE_SET=v5, inspect, inspect2 or planonly" >&2; exit 2 ;; esac
[[ "$VR_PROCEDURE_SET" == v5 ]] || VR_MEASURE_TOOLS=0   # the inspect sets already include them
echo "v9: v5 with research's observations kept as unverified leads; procedure set: $VR_PROCEDURE_SET; optional measuring tools: $VR_MEASURE_TOOLS"
exec bash "$script_dir/run_deepseek_full_sample_v5.sh" "$@"
