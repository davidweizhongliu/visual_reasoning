#!/usr/bin/env bash
# One command to install everything: bash install.sh [--no-native]
#   1. the tools' environment (harness/.venv: torch CUDA 12.8, SAM 3, MoGe, ... pinned in harness/requirements-vt.txt,
#      package metadata in harness/pyproject.toml), the agent's own Python (harness/agent-env) and the dsh agent CLI;
#   2. unless --no-native: Gemini CLI 0.57.0 / 0.64.0 and Codex 0.154.0, pinned and patched, for the Gemini/GPT runs.
# Needs on PATH: ffmpeg, bwrap (bubblewrap), uv, node/npm, git, and an NVIDIA driver with CUDA 12.8.
#   Ubuntu: sudo apt install ffmpeg bubblewrap git; uv: curl -LsSf https://astral.sh/uv/install.sh | sh; Node from nvm.
# Idempotent: rerun after pulling to reinstall the pinned versions.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "$here/harness/install.sh"
if [[ "${1:-}" != --no-native ]]; then
  bash "$here/harness/install_native.sh"
fi
[[ -e "$here/config.yaml" ]] || { cp "$here/config.example.yaml" "$here/config.yaml"; echo "created config.yaml from config.example.yaml: edit it next"; }
echo "INSTALL DONE. Next: edit config.yaml, then ./vt-eval download"
