#!/usr/bin/env bash
# Fixed-tool harness on 20 random VSTAT multiple-choice questions whose videos are
# not among the 77 in datasets/fable_test_data.
# Sampling: VSTAT MCQs with a video on disk and outside the 77's 39 videos (502),
# random.Random(20261027).sample(pool, 20). Indices are 1-based over
# datasets/vstat/vstat_qa_clean.json, the numbering expanded_pipeline.py --index uses.
#
#   DRY_RUN=1 bash scripts/evaluation/run_deepseek_vstat_mcq20_optional_tracking.sh
#   bash scripts/evaluation/run_deepseek_vstat_mcq20_optional_tracking.sh
#
# Same overrides as run_deepseek_fable_all_optional_tracking.sh.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export DATASET="$repo_root/datasets/vstat"

# Bind indices to question/video identities (sha256 of video_path::question; no answers).
declare -A selected=(
    [348]=b678e301e05f590883c57843cfb348830e4eedb9c2fd8dd79e8cb51234bbd1e5
    [349]=8089264150d4609bce97fc6c2cefe81fd968dcaeec58933de530a490d634f982
    [356]=4f14d7285ffd45e588ab8a8d3912d6d2000cb3b75e9ef9629b61ecb978c52761
    [361]=3e243f99f04bc5be7b6daa982ee91d73ce4ff2d0360b4585c2a2834f7e1f8b6a
    [377]=badbda9c00ffd75811db1888845f5fd85346f080235e097c27e99ff8f6b596aa
    [389]=8f3f3bdb4c86db5c9e3b20eaf06a795a58ed66ce298f2f392578fa4d0c5852ea
    [461]=627f9bf76c4200eb41606f48e942f6b3b7b2306af6f90c3284b90ffa8bbbf924
    [473]=534404c66309eadefd51a9b637e10d0ebca1aad1b23fdaa8dff0db9966a2ce3c
    [492]=1b52e161cf7901f3818effc2dc85ee6bd67c079e412a455797862b769eec6de2
    [493]=282ecc65b085175b7da2ab41352f0220d4bcaedc665ab6cc7ed858f2404e0401
    [513]=2083e635e662fcdb479d2ee33994f09c8b8b1390abb3287413c770e8106f2085
    [655]=9b6a4edd227c436b9889af3cb4f035af158264bf5fbea64b6853fe1fc34dd93b
    [664]=ef5c0db51084d9b4091716932c9da28fc2519b5f3f75871484f99c9a41eb7161
    [811]=ac3554ea34445b129aea99973b92da5833d5496b420cc174410f5696bfb8a20a
    [927]=55a8da866a65f4e193175b65ccb1828ba9662e9eaeb1750b05e96b8689fe73ea
    [951]=44b7f3855a394d5face908f4927629182797f3cc0e56a493a44de0a272ac5707
    [1019]=25dfa0b9d0e93d7ce3bf50c44ceb7f043d3f3b6528ed40170ab44d83310684b4
    [1162]=acbc7619cedec318a33455282655bc10801f8b5d0b216dbdc3ee8e66bacebd61
    [1175]=438b47edfa770991b08e44ef3a129426626d3c9e9f0e9019a10257a2aa0f2248
    [1482]=91617dfb1120963f8c8aca2689523a3978f90121f546e151944eadca3480470b
)
"${PYTHON_BIN:-python}" - "$DATASET/vstat_qa_clean.json" "${!selected[@]}" "${selected[@]}" <<'PY'
import hashlib
import json
import sys

path, *rest = sys.argv[1:]
indices, hashes = rest[:len(rest)//2], rest[len(rest)//2:]
questions = [q for rows in json.load(open(path))['data'].values() for q in rows]
for index, expected in zip(indices, hashes):
    q = questions[int(index)-1]
    if hashlib.sha256((q['video_path']+'::'+q['question']).encode()).hexdigest() != expected:
        sys.exit(f'Question {index} differs from the frozen sample; check dataset ordering/content')
PY

export INDICES="$(IFS=,; echo "${!selected[*]}")"
export RESULTS_SUBDIR="${RESULTS_SUBDIR:-vstat_mcq20_optional_tracking}"
export TAG="${TAG:-vstat_mcq20_optional_tracking_$(date +%Y%m%d_%H%M%S)_$$}"
exec bash "$script_dir/run_deepseek_fable_all_optional_tracking.sh"
