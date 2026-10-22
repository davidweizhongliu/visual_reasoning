#!/usr/bin/env bash
# Optional-tracking evaluation with explicitly supplied WASB predictions.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export VIDEO="${VIDEO:-volleyball-0002-pt10.mp4}"
export LIMIT="${LIMIT:-0}"
export WORKERS="${WORKERS:-3}"
export DEEPSEEK_WASB_SOURCE_VIDEO="${DEEPSEEK_WASB_SOURCE_VIDEO:-${DATASET:-$repo_root/datasets/fable_test_data}/$VIDEO}"
wasb_predictions="${WASB_PREDICTIONS_DIR:-$repo_root/models/WASB-SBDT/predicts}"
video_stem="$(basename -- "${VIDEO%.*}")"
export DEEPSEEK_WASB_CSV="${DEEPSEEK_WASB_CSV:-$wasb_predictions/${video_stem}_ball.csv}"
export DEEPSEEK_WASB_VIDEO="${DEEPSEEK_WASB_VIDEO:-$wasb_predictions/${video_stem}_predict.mp4}"
export RESULTS_SUBDIR="${RESULTS_SUBDIR:-wasb_optional_tracking}"
export TAG="${TAG:-wasb_optional_tracking_$(date +%Y%m%d_%H%M%S)_$$}"
for file in "$DEEPSEEK_WASB_SOURCE_VIDEO" "$DEEPSEEK_WASB_CSV" "$DEEPSEEK_WASB_VIDEO"; do
    if [[ ! -f "$file" ]]; then
        printf 'Missing WASB input: %s\n' "$file" >&2
        exit 1
    fi
done
exec bash "$script_dir/run_deepseek_optional_tracking.sh"
