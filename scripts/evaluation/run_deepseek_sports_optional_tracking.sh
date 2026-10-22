#!/usr/bin/env bash
# Same sports questions; use the optional-tracking replica in a separate results folder.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export DEEPSEEK_EVAL_LAUNCHER="$script_dir/run_deepseek_optional_tracking.sh"
export RESULTS_SUBDIR="${RESULTS_SUBDIR:-sports_optional_tracking}"
export TAG="${TAG:-sports_optional_tracking_$(date +%Y%m%d_%H%M%S)_$$}"
exec bash "$script_dir/run_deepseek_sports.sh"
