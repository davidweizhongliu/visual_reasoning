#!/usr/bin/env bash
# Requirements/tool-suitability research across local Fable questions. No answers or model downloads.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
cd -- "$repo_root"
export PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH"
export WORKERS="${WORKERS:-3}"
export LIMIT="${LIMIT:-0}"
export TIMEOUT="${TIMEOUT:-3600}"
export DATASET="${DATASET:-$repo_root/datasets/fable_test_data}"
export TAG="${TAG:-requirements_probe_$(date +%Y%m%d_%H%M%S)_$$}"
export DSH_PACKAGE="${DSH_PACKAGE:-@deepseek-ai/dsh@0.2.1-rc.2}"
python_bin="$repo_root/tools/video_mcp_v2/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    echo 'Run bash tools/video_mcp_v2/setup.sh first.' >&2
    exit 1
fi
exec "$python_bin" -u "$script_dir/inference/requirements_probe.py"
