#!/usr/bin/env bash
# Step 2: download data from Hugging Face at the revisions the reported runs used.
#
#   bash harness/download.sh tables    # to reproduce the reported numbers from the released runs (no install, no GPU):
#                                      #   Video-Index questions and Argon's leaderboard trace archive (no videos), and
#                                      #   predictions.jsonl + run.json of every reported run (scripts/analysis/common.py
#                                      #   lists them) into runs/ (or $VT_RUNS). Needs only uv.
#   bash harness/download.sh           # to rerun the agents (after harness/install.sh): the tool models, Video-Index
#                                      #   with videos, VSTAT with the YouTube clips of the frozen samples, and HSS.
#   SKIP_HSS=1 / WITH_RUNS=1           # full mode: without HSS / also every run with all its traces (large)
#
# Needs a Hugging Face login (HF_TOKEN, or `hf auth login`) with access to the gated repos: facebook/sam3 (full mode),
# Video-Index/Video-Index-v1-1, ScaleAI/HSS (full mode), and the runs repo (VT_RUNS_REPO, default
# dl3533/vt-harness-runs). Datasets go to datasets/ in this repository, which the agents never see.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/.." && pwd)"
cd "$here"
VI_REV=e7404c468cd0ad83d7c96834c6eb4767fe831a72
# config.yaml paths.datasets outside the repository (VT_DATASETS, set by ./vt-eval download): datasets/ links to it.
if [[ -n "${VT_DATASETS:-}" && "$(realpath -m "$VT_DATASETS")" != "$(realpath -m "$repo/datasets")" ]]; then
  if [[ -e "$repo/datasets" && ! -L "$repo/datasets" ]]; then
    echo "datasets/ already exists in the repository: move it to $VT_DATASETS, or remove paths.datasets from config.yaml"
    exit 2
  fi
  mkdir -p "$VT_DATASETS" && ln -sfn "$VT_DATASETS" "$repo/datasets"
fi
mkdir -p "$repo/datasets"

if [[ "${1:-}" == tables ]]; then
  command -v uv >/dev/null || { echo "missing: uv (curl -LsSf https://astral.sh/uv/install.sh | sh)"; exit 2; }
  PY=(uv run --no-project --python 3.12 --with huggingface-hub==2.4.0 --with numpy==2.5.4 python)
  "${PY[@]}" - "$repo" "$VI_REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1:]
snapshot_download('Video-Index/Video-Index-v1-1', repo_type='dataset', revision=rev,
                  local_dir=f'{repo}/datasets/video_index_v1_1',
                  allow_patterns=['items/*', 'traces/gemini-4-argon.tar.gz', 'README.md'])
print('Video-Index v1.1: questions and the Argon leaderboard traces ok')
PY
  "${PY[@]}" "$repo/scripts/evaluation/convert_video_index.py" "$repo/datasets/video_index_v1_1" --no-videos
  "${PY[@]}" "$repo/scripts/analysis/fetch_runs.py" --dest "${VT_RUNS:-$repo/runs}"
  echo "DOWNLOAD DONE (tables). Next: bash scripts/reproduce_tables.sh"
  exit 0
fi

[[ -x .venv/bin/python ]] || { echo "run harness/install.sh first (or: bash harness/download.sh tables)"; exit 2; }

# 1. Models at fixed revisions. The tools load them offline by name, so the cache's "main" ref is pointed at the
#    pinned commit (otherwise an offline load would look for whatever main was when you downloaded).
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
pins = {k: v for k, v in json.load(open('models.json')).items() if not k.startswith('_')}
for name, rev in pins.items():
    path = Path(snapshot_download(name, revision=rev))
    ref = path.parent.parent / 'refs' / 'main'
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(rev)
    print(f'model {name} @ {rev[:8]} -> {path}')
PY

# 2. RapidOCR's PP-OCRv5 text detector (vt read) fetches its ONNX weights into its package folder on first use.
.venv/bin/python -c "from vtools import read; read._detector(); print('model PP-OCRv5 (RapidOCR) ok')"

# 3. Video-Index and HSS at fixed revisions, converted to the runner's layout.
.venv/bin/python - "$repo" "${SKIP_HSS:-}" "$VI_REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, skip_hss, rev = sys.argv[1:]
snapshot_download('Video-Index/Video-Index-v1-1', repo_type='dataset', revision=rev,
                  local_dir=f'{repo}/datasets/video_index_v1_1')
print('dataset Video-Index v1.1 ok')
if not skip_hss:
    snapshot_download('ScaleAI/HSS', repo_type='dataset', revision='9add42c59783cdd0d5b871473374e59f05f2b3cb',
                      local_dir=f'{repo}/datasets/hss/hf')
    print('dataset HSS ok')
PY
.venv/bin/python "$repo/scripts/evaluation/convert_video_index.py" "$repo/datasets/video_index_v1_1"
[[ -n "${SKIP_HSS:-}" ]] || .venv/bin/python "$repo/scripts/evaluation/prepare_hss.py"

# 4. VSTAT at the pinned revision, plus the YouTube clips of the frozen samples via VSTAT's own downloader (yt-dlp,
#    installed into .venv) and redaction script.
[[ -x .venv/bin/yt-dlp ]] || uv pip install -p .venv/bin/python -q yt-dlp
PATH="$here/.venv/bin:$PATH" .venv/bin/python "$repo/scripts/evaluation/download_vstat.py" --repo "$repo"

# 5. Optional: every reported run with all its traces, into runs/ (large: about 170,000 files).
if [[ -n "${WITH_RUNS:-}" ]]; then
  .venv/bin/python "$repo/scripts/evaluation/download_runs.py" --dest "$repo/runs" ${RUNS_NO_TRACES:+--no-traces}
fi
# 6. The Video-Index leaderboard prompts the Gemini/GPT runner builds its prompts from (hidden from agents).
python3 "$repo/scripts/evaluation/extract_lbprompts.py"
echo "DOWNLOAD DONE. Next: ./vt-eval list"
