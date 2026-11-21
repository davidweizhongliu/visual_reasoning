#!/usr/bin/env bash
# Step 1 of 3: install everything the harness runs with, at the exact versions used for the Video-Index runs.
#   bash harness/install.sh
# Needs on PATH: ffmpeg/ffprobe, bwrap (bubblewrap), uv, node/npx, git; an NVIDIA driver supporting CUDA 12.8.
#   Ubuntu: sudo apt install ffmpeg bubblewrap nodejs npm git && curl -LsSf https://astral.sh/uv/install.sh | sh
# Idempotent: rerunning reinstalls the pinned versions into the existing environments.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"

for t in ffmpeg ffprobe bwrap uv npx git; do
  command -v "$t" >/dev/null || { echo "missing: $t (see the comment at the top of harness/install.sh)"; exit 2; }
done
bwrap --dev-bind / / --unshare-pid --proc /proc true \
  || { echo "bwrap cannot create user namespaces (Ubuntu 24.04: sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0)"; exit 2; }

# 1. The tools' environment (vt, the GPU tool servers, the runner): Python 3.12, locked versions.
#    torch/torchvision are the CUDA 12.8 builds; MoGe and its helpers come from git at fixed commits.
#    The git packages go in a second step with --no-deps: their dependencies are all in the lock already, and
#    resolving them together with the CUDA torch build fails in uv.
[[ -x .venv/bin/python ]] || uv venv -p 3.12 .venv
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
grep -v ' @ git+' requirements-vt.txt > "$tmp/pypi.txt"
grep ' @ git+' requirements-vt.txt > "$tmp/git.txt"
uv pip install -p .venv/bin/python -r "$tmp/pypi.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install -p .venv/bin/python --no-deps --no-build-isolation -r "$tmp/git.txt"
uv pip install -p .venv/bin/python --no-deps -e .

# 2. The agent's own python3 (what its shell sees): NumPy, OpenCV, Pillow, faster-whisper, nothing else.
[[ -x agent-env/bin/python ]] || uv venv -p 3.12 agent-env
uv pip install -p agent-env/bin/python -r requirements-agent.txt
# faster-whisper 1.2.1 + PyAV 19: transcribe(<file>) raises TypeError without this fix (applied to every reported run
# after 2026-11-14; see the supplement). Idempotent.
python3 "$(dirname "$PWD")/scripts/patches/apply_patches.py" --agent-env agent-env

# 3. The agent CLI, pinned (run_eval.py reads DSH_PACKAGE): installed into its home once, with web tools off.
export DSH_HOME="${VT_DSH_HOME:-$HOME/.dsh_home}"
DSH_PACKAGE="${DSH_PACKAGE:-@deepseek-ai/dsh@0.2.1-rc.2}"
mkdir -p "$DSH_HOME"
npx -y "$DSH_PACKAGE" --profile headless --patch agent/dsh_noweb.yml --dump-config | grep -q 'search: false' \
  && echo "agent CLI ok: $DSH_PACKAGE (web search off)"

.venv/bin/python -c "import torch, transformers, moge, rapidocr, faster_whisper; \
print('tools env ok: torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| transformers', transformers.__version__)"
echo "INSTALL DONE. Next: bash harness/download.sh"
