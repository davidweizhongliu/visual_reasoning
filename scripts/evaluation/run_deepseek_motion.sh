#!/usr/bin/env bash
# Autonomous motion/SAM3 smoke run. Export DEEPSEEK_API_KEY before launching.
# Optional overrides: VIDEO, LIMIT, WORKERS, TIMEOUT, TAG, PYTHON_BIN, DSH_BIN_DIR.
# VR_SAM3_WAIT_SECONDS defaults to 6 hours per request; 0 restores async polling.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
cd -- "$repo_root"

export PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH"
python_bin="${PYTHON_BIN:-python}"

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
    echo 'Export DEEPSEEK_API_KEY before running this script.' >&2
    exit 1
fi
export DEEPSEEK_API_KEY

for executable in "$python_bin" npx; do
    if ! command -v "$executable" >/dev/null 2>&1; then
        echo "Required executable not found: $executable" >&2
        exit 1
    fi
done

export AGENT=deepseek
export DEEPSEEK_VIDEO_TOOLS=1
export DEEPSEEK_STAGE_SAM3=0
export TAG="${TAG:-sam3_motion_select_$(date +%Y%m%d_%H%M%S)_$$}"
export VIDEO="${VIDEO:-volleyball-0002-pt10.mp4}"
export LIMIT="${LIMIT:-1}"
export WORKERS="${WORKERS:-1}"
export VR_SAM3_QUEUE_MODE="${VR_SAM3_QUEUE_MODE:-dual}"
case "$VR_SAM3_QUEUE_MODE" in
    dual|pli) ;;
    *) echo "VR_SAM3_QUEUE_MODE must be dual or pli." >&2; exit 1 ;;
esac
export VR_SAM3_WAIT_SECONDS="${VR_SAM3_WAIT_SECONDS:-21600}"
# Supervisor follow-ups, independent of the uncapped number of SAM3 requests.
export VR_EVIDENCE_MAX_REPAIRS="${VR_EVIDENCE_MAX_REPAIRS:-3}"
for name in VR_SAM3_WAIT_SECONDS; do
    if [[ ! "${!name}" =~ ^[0-9]{1,6}$ ]]; then
        echo "$name must be a nonnegative integer (at most six digits)." >&2
        exit 1
    fi
done
VR_SAM3_WAIT_SECONDS=$((10#$VR_SAM3_WAIT_SECONDS))
if (( VR_SAM3_WAIT_SECONDS > 86400 )); then
    echo 'Use VR_SAM3_WAIT_SECONDS=0..86400.' >&2
    exit 1
fi
# Keep the 25-hour evaluation ceiling independent of the uncapped SAM3 call count.
export TIMEOUT="${TIMEOUT:-90000}"

printf 'Running %s with tag %s\n' "$VIDEO" "$TAG"
printf 'SAM3 queue mode: %s; no per-session call-count limit\n' "$VR_SAM3_QUEUE_MODE"
printf 'SAM3 wait budget: %ss per call; evaluation timeout: %ss\n' "$VR_SAM3_WAIT_SECONDS" "$TIMEOUT"
printf 'Evidence checks: enforced; up to %s follow-up turns within that timeout\n' "$VR_EVIDENCE_MAX_REPAIRS"
exec "$python_bin" -u scripts/evaluation/inference/agent_evaluation.py
