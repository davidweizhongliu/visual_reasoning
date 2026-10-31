#!/usr/bin/env bash
# Answer from source video, standard tracking tools and completed external models.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH"
exec "$repo_root/tools/video_mcp_v2/.venv/bin/python" -u "$script_dir/inference/expanded_evaluation.py" "$@"
