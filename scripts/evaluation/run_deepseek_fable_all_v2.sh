#!/usr/bin/env bash
# Isolated full-dataset v2 run. LIMIT/VIDEO/TASKS/QGREP optionally narrow a smoke run.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH"
export DATASET="${DATASET:-$repo_root/datasets/fable_test_data}"
export VIDEO="${VIDEO:-}"
export LIMIT="${LIMIT:-0}"
export WORKERS="${WORKERS:-3}"
export TAG="${TAG:-fable_v2_$(date +%Y%m%d_%H%M%S)_$$}"
export RESULTS_SUBDIR="${RESULTS_SUBDIR:-fable_v2}"
python_bin="${PYTHON_BIN:-python}"
if [[ -z "${TASKS:-}" ]]; then
    TASKS="$("$python_bin" - "$DATASET/vstat_qa_clean.json" <<'PY'
import json,sys
print(','.join(json.load(open(sys.argv[1]))['data']))
PY
)"
fi
export TASKS
"$python_bin" - <<'PY'
import json,os
from pathlib import Path
root=Path(os.environ['DATASET']); data=json.loads((root/'vstat_qa_clean.json').read_text())
tasks=set(os.environ['TASKS'].split(',')); video=os.environ.get('VIDEO'); query=os.environ.get('QGREP','').lower()
rows=[q for qs in data['data'].values() for q in qs if (root/q['video_path']).is_file()
      and q['source_task'] in tasks and (not video or q['video_path']==video) and query in q['question'].lower()]
limit=int(os.environ['LIMIT'])
if limit<0: raise SystemExit('LIMIT must be nonnegative')
if limit: rows=rows[:limit]
if not rows: raise SystemExit('No matching questions')
print(f"V2: {len(rows)} questions, {len(set(q['video_path'] for q in rows))} videos")
print('Tag:',os.environ['TAG']); print('Results:',os.environ['RESULTS_SUBDIR'])
print('Tools: isolated video_mcp_v2; no WASB staging; scoped model repository research/build access')
PY
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
exec bash "$script_dir/run_deepseek_v2.sh"
