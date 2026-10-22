#!/usr/bin/env bash
# Post-download integration and Slurm inference. --dry-run does not call the API or sbatch.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH"
python_bin="$repo_root/tools/video_mcp_v2/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    echo 'Run bash tools/video_mcp_v2/setup.sh first.' >&2
    exit 1
fi
exec "$python_bin" -u "$script_dir/inference/model_inference.py" "$@"
