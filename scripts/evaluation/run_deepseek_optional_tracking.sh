#!/usr/bin/env bash
# Source inspection first, optional SAM3/D4RT; separate scoring and evidence quality.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export DEEPSEEK_VIDEO_TOOL_DIR="$repo_root/tools/video_mcp_optional_tracking"
if [[ -x "$DEEPSEEK_VIDEO_TOOL_DIR/.venv/bin/python" ]]; then
    default_python="$DEEPSEEK_VIDEO_TOOL_DIR/.venv/bin/python"
else
    default_python="$repo_root/tools/video_mcp_d4rt/.venv/bin/python"
fi
export VR_VIDEO_PYTHON="${VR_VIDEO_PYTHON:-$default_python}"
export VR_SAM3_QUEUE_MODE="${VR_SAM3_QUEUE_MODE:-triple}"
export VR_D4RT_QUEUE_MODE="${VR_D4RT_QUEUE_MODE:-$VR_SAM3_QUEUE_MODE}"
export VR_D4RT_WAIT_SECONDS="${VR_D4RT_WAIT_SECONDS:-${VR_SAM3_WAIT_SECONDS:-21600}}"
# SAM3/D4RT run on the login-node GPU first (2 slots shared with the expanded harness,
# 9 min cap, VR_LOCAL_MIN_FREE_GPU_MIB free memory), then fall back to Slurm. 0 disables.
export VR_LOCAL_GPU_MAX_SECONDS="${VR_LOCAL_GPU_MAX_SECONDS:-540}"  # under the login node's ~10 min process kill
export VR_LOCAL_GPU_SLOTS="${VR_LOCAL_GPU_SLOTS:-2}"
# Explicit opt-in: this adds separate paid calls with the existing DeepSeek provider.
export VR_LOGIC_REVIEW="${VR_LOGIC_REVIEW:-off}"
case "$VR_LOGIC_REVIEW" in
    off|shadow|enforce) ;;
    *) echo 'VR_LOGIC_REVIEW must be off, shadow, or enforce.' >&2; exit 1 ;;
esac
export RESULTS_SUBDIR="${RESULTS_SUBDIR:-optional_tracking}"
export TAG="${TAG:-optional_tracking_$(date +%Y%m%d_%H%M%S)_$$}"
printf 'Optional-tracking MCP: %s\n' "$DEEPSEEK_VIDEO_TOOL_DIR"
exec bash "$script_dir/run_deepseek_motion.sh"
