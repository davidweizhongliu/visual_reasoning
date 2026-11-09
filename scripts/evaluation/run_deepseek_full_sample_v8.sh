#!/usr/bin/env bash
# v8 = v5 unchanged (research, downloads, inference, builds, the full answering guidance, the evidence ledger and the
# evidence gate), except the research brief: VR_RESEARCH_BRIEF=sanitized removes research's own descriptions of what
# things are and any pass/fail conditions for particular options before the answering agent sees it
# (inference/brief_sanitizer.py). Those two kinds of brief content caused most of v5's losses to bare on Video-Index;
# the rest of the brief (what decides the answer, the decision rule, where and when to look, listing all candidates,
# alternative readings, measurement routes) produced its gains and is kept.
# VR_PROCEDURE_SET=inspect adds, on top of v5's unchanged guidance, the general procedures written for v7 (find
# occurrences, state timeline, motion, option check, inventory, text timeline, physical reasoning, spatial relations)
# as procedure tools with a "choose first" list, plus video_referent_view and video_compare_extent. Default v5: none.
# Same arguments as run_deepseek_full_sample_v5.sh; use a new --base.
#   bash scripts/evaluation/run_deepseek_full_sample_v8.sh --dataset datasets/video_index_v1_1 --index 31 --base v8_test_01 --shell --whisper
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
unset VR_EVIDENCE_GATE VR_EVIDENCE_MAX_REPAIRS VR_ANSWER_GUIDANCE
export VR_RESEARCH_BRIEF=sanitized VR_PROCEDURE_SET="${VR_PROCEDURE_SET:-v5}"
case "$VR_PROCEDURE_SET" in v5|inspect|inspect2|planonly) ;; *) echo "v8 supports VR_PROCEDURE_SET=v5, inspect, inspect2 or planonly" >&2; exit 2 ;; esac
echo "v8: v5 with the sanitized research brief; procedure set: $VR_PROCEDURE_SET"
exec bash "$script_dir/run_deepseek_full_sample_v5.sh" "$@"
