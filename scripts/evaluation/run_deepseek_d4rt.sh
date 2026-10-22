#!/usr/bin/env bash
# Opt-in duplicate MCP server with SAM3 + OpenD4RT; baseline launcher stays unchanged.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export DEEPSEEK_VIDEO_TOOL_DIR="$repo_root/tools/video_mcp_d4rt"
# Keep the additional dependencies separate from the original MCP environment.
export VR_VIDEO_PYTHON="${VR_VIDEO_PYTHON:-$repo_root/tools/video_mcp_d4rt/.venv/bin/python}"
export VR_D4RT_QUEUE_MODE="${VR_D4RT_QUEUE_MODE:-dual}"
export VR_D4RT_WAIT_SECONDS="${VR_D4RT_WAIT_SECONDS:-${VR_SAM3_WAIT_SECONDS:-21600}}"
export TAG="${TAG:-d4rt_motion_select_$(date +%Y%m%d_%H%M%S)_$$}"
printf 'D4RT MCP: %s; queue mode: %s; wait: %ss\n' "$DEEPSEEK_VIDEO_TOOL_DIR" "$VR_D4RT_QUEUE_MODE" "$VR_D4RT_WAIT_SECONDS"
exec bash "$script_dir/run_deepseek_motion.sh"
