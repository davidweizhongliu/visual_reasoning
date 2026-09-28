#!/usr/bin/env bash
# Autonomous motion/SAM3 smoke run. Export DEEPSEEK_API_KEY before launching.
# Optional overrides: VIDEO, LIMIT, WORKERS, TIMEOUT, TAG, PYTHON_BIN, DSH_BIN_DIR.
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
export TIMEOUT="${TIMEOUT:-3600}"

printf 'Running %s with tag %s\n' "$VIDEO" "$TAG"
exec "$python_bin" -u scripts/evaluation/inference/agent_evaluation.py
