#!/usr/bin/env bash
# Dedicated environments: never installs into the active harness's environments.
set -euo pipefail
tool_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
uv_bin="${UV_BIN:-/scratch/gpfs/KARTHIKN/dl3533/.uv/bin/uv}"
if [[ ! -x "$tool_dir/.venv/bin/python" ]]; then
    "$uv_bin" venv "$tool_dir/.venv" --python "${VR_SETUP_PYTHON:-/usr/licensed/anaconda3/2026.7.1/bin/python}"
fi
"$uv_bin" pip install --python "$tool_dir/.venv/bin/python" -r "$tool_dir/requirements.txt"
"$uv_bin" pip freeze --python "$tool_dir/.venv/bin/python" > "$tool_dir/requirements-lock.txt"
if [[ "${1:-}" == '--specialists' ]]; then
    if [[ ! -x "$tool_dir/.specialist-venv/bin/python" ]]; then
        "$uv_bin" venv --system-site-packages "$tool_dir/.specialist-venv" --python \
            "${VR_SPECIALIST_BASE_PYTHON:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/d4rt/bin/python}"
    fi
    "$uv_bin" pip install --python "$tool_dir/.specialist-venv/bin/python" -r "$tool_dir/requirements-specialists.txt"
    "$uv_bin" pip freeze --python "$tool_dir/.specialist-venv/bin/python" > "$tool_dir/requirements-specialists-lock.txt"
fi
