#!/usr/bin/env bash
# One-time setup of the inference machine for harness/run_eval.py. Idempotent: rerun skips what exists.
#   bash harness/setup_remote.sh            # everything
#   SKIP_DATA=1 bash harness/setup_remote.sh   # without dataset downloads
# Needs: ffmpeg, bubblewrap, uv, Node (npx) on PATH; a Hugging Face login (`hf auth login`) if a dataset is gated.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/.." && pwd)"
cd "$here"

for t in ffmpeg ffprobe bwrap uv npx; do command -v "$t" >/dev/null || { echo "missing: $t (see harness/README.md)"; exit 2; }; done
bwrap --dev-bind / / --unshare-pid --proc /proc true || { echo "bwrap cannot create namespaces (see README: userns)"; exit 2; }

# 1. vt's environment (also runs this script's Python steps).
[[ -x .venv/bin/python ]] || uv venv
uv pip install -q -e '.[all]'

# 2. The agent's own python3: what bare agents had on Della (NumPy, OpenCV, Pillow, faster-whisper), nothing else.
[[ -x agent-env/bin/python ]] || uv venv agent-env
uv pip install -q -p agent-env/bin/python numpy opencv-python-headless pillow 'faster-whisper>=1.1'

# 3. Models, cached for offline use (agents run with HF_HUB_OFFLINE=1).
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ('Systran/faster-whisper-large-v3', 'Systran/faster-whisper-small',
             'depth-anything/Depth-Anything-V2-Small-hf'):
    print('model', repo, '->', snapshot_download(repo))
PY

# 4. Agent CLI: install the pinned dsh and its headless profile once, and check web tools are off.
DSH_HOME="${VT_DSH_HOME:-$HOME/.dsh_home}" npx -y "${DSH_PACKAGE:-@deepseek-ai/dsh@0.2.1-rc.2}" --profile headless \
  --patch agent/dsh_noweb.yml --dump-config | grep -q 'search: false' && echo "dsh ok (web search off)"

# 5. Datasets (gold answers stay under datasets/, which agents never see).
if [[ -z "${SKIP_DATA:-}" ]]; then
  mkdir -p "$repo/datasets"
  .venv/bin/python - "$repo" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo = sys.argv[1]
snapshot_download('ScaleAI/HSS', repo_type='dataset', revision='9add42c59783cdd0d5b871473374e59f05f2b3cb',
                  local_dir=f'{repo}/datasets/hss/hf')
snapshot_download('Video-Index/Video-Index-v1-1', repo_type='dataset', local_dir=f'{repo}/datasets/video_index_v1_1')
PY
  python3 "$repo/scripts/evaluation/prepare_hss.py"
  python3 "$repo/scripts/evaluation/convert_video_index.py" "$repo/datasets/video_index_v1_1"
fi
echo "SETUP DONE"
