#!/usr/bin/env bash
# Install everything the harness runs with, at the exact versions of the reported runs (run by ../install.sh).
# Needs only git, bubblewrap with unprivileged user namespaces, and an NVIDIA driver supporting CUDA 12.8; uv, Node and
# ffmpeg are installed into harness/.tools when missing.
# Idempotent: rerunning reinstalls the pinned versions into the existing environments.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"

# 0. Prerequisites. uv, Node (pinned, as in the reported runs) and ffmpeg are installed into harness/.tools when the
#    machine lacks them, no administrator rights needed; ./vt-eval and install.sh put harness/.tools/bin on PATH.
#    bubblewrap and an NVIDIA driver are system software: checked here, installed by an administrator if missing.
tools="$here/.tools"
mkdir -p "$tools/bin"
export PATH="$tools/bin:$PATH"
NODE_VERSION=26.13.0
case "$(uname -m)" in x86_64) arch=x64 ;; aarch64) arch=arm64 ;; *) echo "unsupported CPU: $(uname -m)"; exit 2 ;; esac
if ! command -v uv >/dev/null; then
  echo "installing uv into $tools/bin"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$tools/bin" UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh
fi
if [[ "$(node --version 2>/dev/null)" != "v$NODE_VERSION" && ! -x "$tools/node/bin/node" ]]; then
  echo "installing Node $NODE_VERSION into $tools/node"
  dl="$(mktemp -d)"
  f="node-v$NODE_VERSION-linux-$arch.tar.xz"
  curl -fsSL "https://nodejs.org/dist/v$NODE_VERSION/$f" -o "$dl/$f"
  curl -fsSL "https://nodejs.org/dist/v$NODE_VERSION/SHASUMS256.txt" | grep " $f\$" | (cd "$dl" && sha256sum -c --quiet -)
  mkdir -p "$tools/node" && tar -xJf "$dl/$f" -C "$tools/node" --strip-components=1 && rm -rf "$dl"
fi
if [[ -x "$tools/node/bin/node" ]]; then
  for b in node npm npx; do ln -sfn "$tools/node/bin/$b" "$tools/bin/$b"; done
fi
# ffmpeg must decode H.264 natively (some system builds only have libopenh264, which can fail to start, as on Della)
# and have drawtext (vt index's thumbnails). Otherwise: BtbN's static build of the FFmpeg 8.1 release branch.
ffmpeg_ok() { ffmpeg -hide_banner -decoders 2>/dev/null | grep -E '^ V[^ ]* h264 ' >/dev/null \
              && ffmpeg -hide_banner -filters 2>/dev/null | grep -E ' drawtext ' >/dev/null && command -v ffprobe >/dev/null; }
if ! command -v ffmpeg >/dev/null || ! ffmpeg_ok; then
  echo "installing a static ffmpeg build into $tools/bin (none on PATH decodes H.264 natively and has drawtext)"
  dl="$(mktemp -d)"
  curl -fsSL "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-$( [[ $arch == x64 ]] && echo linux64 || echo linuxarm64 )-gpl-8.1.tar.xz" \
    | tar -xJ -C "$dl" --strip-components=1
  mv "$dl/bin/ffmpeg" "$dl/bin/ffprobe" "$tools/bin/" && rm -rf "$dl"
  ffmpeg_ok || { echo "the static ffmpeg build lacks H.264 decoding or drawtext"; exit 2; }
fi
for t in ffmpeg ffprobe uv node npx git bwrap; do
  command -v "$t" >/dev/null || {
    case "$t" in
      bwrap) echo "missing: bwrap (bubblewrap), the agents' sandbox. Ask an administrator: sudo apt install bubblewrap" ;;
      git) echo "missing: git" ;;
      *) echo "missing: $t (its automatic install above failed)" ;;
    esac
    exit 2
  }
done
bwrap --dev-bind / / --unshare-pid --proc /proc true || {
  echo "bwrap cannot create user namespaces, which the agents' sandbox needs. An administrator can enable them"
  echo "(Ubuntu 24.04: sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0)"
  exit 2
}
nvidia-smi >/dev/null 2>&1 || echo "warning: no NVIDIA GPU found (nvidia-smi); the vt model servers need one with CUDA 12.8"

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
echo "tools env and agent CLI installed"
