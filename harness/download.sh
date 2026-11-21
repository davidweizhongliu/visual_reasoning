#!/usr/bin/env bash
# Step 2 of 3: download every model and dataset from Hugging Face at the revisions the runs used.
#   bash harness/download.sh                 # models + both datasets
#   SKIP_HSS=1 bash harness/download.sh      # without HSS (Video-Index only)
#   WITH_RUNS=1 bash harness/download.sh     # also the reported runs, into runs/ (for scripts/analysis/*.py)
# Needs a Hugging Face login with access to the gated repos: facebook/sam3 (model) and the Video-Index and HSS
# datasets (`.venv/bin/hf auth login`, or HF_TOKEN set). Models go to the normal Hugging Face cache (HF_HOME);
# datasets go to datasets/ in this repository, which the agents never see.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/.." && pwd)"
cd "$here"
[[ -x .venv/bin/python ]] || { echo "run harness/install.sh first"; exit 2; }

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

# 3. Datasets at fixed revisions, converted to the runner's layout.
mkdir -p "$repo/datasets"
.venv/bin/python - "$repo" "${SKIP_HSS:-}" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, skip_hss = sys.argv[1], sys.argv[2]
snapshot_download('Video-Index/Video-Index-v1-1', repo_type='dataset',
                  revision='e7404c468cd0ad83d7c96834c6eb4767fe831a72', local_dir=f'{repo}/datasets/video_index_v1_1')
print('dataset Video-Index v1.1 ok')
if not skip_hss:
    snapshot_download('ScaleAI/HSS', repo_type='dataset', revision='9add42c59783cdd0d5b871473374e59f05f2b3cb',
                      local_dir=f'{repo}/datasets/hss/hf')
    print('dataset HSS ok')
PY
.venv/bin/python "$repo/scripts/evaluation/convert_video_index.py" "$repo/datasets/video_index_v1_1"
[[ -n "${SKIP_HSS:-}" ]] || .venv/bin/python "$repo/scripts/evaluation/prepare_hss.py"

# 4. Optional: the reported runs (scores and traces), flattened into runs/ as the analysis scripts expect. Large
#    (about 170,000 files); RUNS_NO_TRACES=1 downloads scores and logs only.
if [[ -n "${WITH_RUNS:-}" ]]; then
  .venv/bin/python "$repo/scripts/evaluation/download_runs.py" --dest "$repo/runs" ${RUNS_NO_TRACES:+--no-traces}
fi
echo "DOWNLOAD DONE. Next: DEEPSEEK_API_KEY=... bash harness/reproduce_videoindex.sh"
