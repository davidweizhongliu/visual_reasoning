#!/usr/bin/env bash
# Fixed sample of 10 strict failures from the completed fixed-tool evaluation.
# Sampling: sorted failures, random.Random(20261023).sample(failures, 10).
# Source: results/fable_all_optional_tracking/
# agent_predictions_deepseek_fable_all_optional_tracking_20261019_021137_2734604_graded.jsonl
# Source SHA-256: 0b9b69de8e93e5854c3aca2e8840cce1c83ec225bee42f61e536b51c4159b6a7
# No baseline predictions or reference answers are passed to the agents.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"

exec "$repo_root/tools/video_mcp_v2/.venv/bin/python" - "$repo_root" "$@" <<'PY'
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import yaml

root = Path(sys.argv[1])
parser = argparse.ArgumentParser(description='Full expanding pipeline on 10 fixed, randomly sampled strict failures.')
parser.add_argument('--tag', default=os.environ.get('TAG') or 'failed10_cached_01')
parser.add_argument('--workers', type=int, default=os.environ.get('WORKERS', '3'))
parser.add_argument('--research-cache', type=Path, default=root/'scripts/evaluation/results/research_cache/training',
                    help='Shared research cache; defaults beside the evaluation logs')
parser.add_argument('--config', type=Path, default=root/'scripts/evaluation/expanded_pipeline.yaml')
parser.add_argument('--dry-run', action='store_true', default=os.environ.get('DRY_RUN') == '1')
parser.add_argument('--only', type=int, action='append', default=[],
                    help='Run only these indices of the frozen sample (repeatable)')
args = parser.parse_args(sys.argv[2:])
if args.workers < 1:
    parser.error('--workers must be positive')

# Bind indices to question/video identities so a reordered dataset cannot silently
# turn this into a different sample. These hashes contain no answer information.
selected = {
    2: '2ecd922c30c32b532a407954853e651778750ac3a0b0ad76244718f17a829413',
    8: 'd89965f0c6a3e4ba0d9ea3b0e61233f270ed79c3fb17788eacaace3d48a30a4a',
    9: '24532e50dda417de47aebe892ae288b37843fd81a32d400d786f7b227d4874a3',
    14: '0cf5e75ea0e65e979e8288f98d1d98ad60078868b9509da868343216d8150b3f',
    31: '6e7a9beee01af9cf7e9ca3b6dbc7cf55219915f5b9ef6cce5bb3d845dd06ccb5',
    32: 'a4d49231eea34626f59925d5e54ee550f958300ffcf256afd475e9bc70cf62f2',
    35: '3ef2d75d3c6db1ef3135009bfcdf66c8ddcdb013a1c745aeb1be953c1c80a982',
    60: 'ecb2180fc3e7cdad649e150ca5f6d66048df7b4b940bcee1ab5bbfff0ccf5aa8',
    63: '10a9be0b91293649b11bfb2233bc689075d313e8042ee6baa4e6904b3be0d16b',
    75: 'fee930c09f7292d0ec58ac74517a068276b00a30bd0b8c4c1f5920c72aa4fe6d',
}
config_path = args.config.resolve()
config = yaml.safe_load(config_path.read_text())
dataset = (config_path.parent/Path(config.get('dataset', '../../datasets/fable_test_data')).expanduser()).resolve()
manifest = json.loads((dataset/'vstat_qa_clean.json').read_text())
questions = [q for group in manifest['data'].values() for q in group]
for index, expected in selected.items():
    if index > len(questions):
        parser.error(f'Selected question {index} is missing from the dataset')
    question = questions[index-1]
    actual = hashlib.sha256((question['video_path']+'::'+question['question']).encode()).hexdigest()
    if actual != expected:
        parser.error(f'Question {index} differs from the frozen sample; check dataset ordering/content')

print('Fixed sample: 10 of 33 strict failures; seed 20261023.', flush=True)
if args.only:
    unknown = sorted(set(args.only) - selected.keys())
    if unknown:
        parser.error(f'--only must name indices of the frozen sample: {unknown}')
    selected = {i: h for i, h in selected.items() if i in args.only}
for index in selected:
    question = questions[index-1]
    print(f"[{index}] {question['source_task']}: {question['question']}", flush=True)

command = ['bash', str(root/'scripts/evaluation/run_deepseek_expanded_pipeline.sh'),
           '--tag', args.tag, '--workers', str(args.workers), '--config', str(config_path),
           '--research-cache', str(args.research_cache.expanduser().resolve())]
for index in selected:
    command += ['--index', str(index)]
if args.dry_run:
    command.append('--dry-run')
os.execvp(command[0], command)
PY
