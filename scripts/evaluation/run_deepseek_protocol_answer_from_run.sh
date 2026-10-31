#!/usr/bin/env bash
# SHEET-PROTOCOL ARM: answering-only rerun with the sheet procedure prompt (inference/
# sheet_protocol.txt) via expanded_evaluation_protocol.py / agent_evaluation_v2_protocol.py.
# Leaves run_deepseek_answer_from_run.sh and the live evaluators untouched.
# Original description: answering-only rerun of a run_deepseek_full_sample.sh run: its per-question handoffs (research
# requirements, validated external-model outputs and blockers) are merged into one handoff.json
# and only the answering stage runs, so research, downloads and model inference are reused.
# Questions whose pipeline has not produced a handoff yet are skipped and listed; --index N
# (repeatable) restricts the rerun to those source questions.
#
#   bash scripts/evaluation/run_deepseek_answer_from_run.sh --from train77_full_shell_01 \
#     --base train77_full_minimal_shell_01 --shell --minimal
#   bash scripts/evaluation/run_deepseek_answer_from_run.sh --from train77_full_shell_01 \
#     --base train77_ledger_minimal_t1 --shell --minimal --ledger --index 1 --index 3 --index 8
#
# Everything goes in results/expanded/agent_traces/<base>/: handoff.json, the per-question
# traces, agent_predictions_deepseek_<base>.jsonl and its strict and MRA grades. Rerunning
# the same command resumes (failed questions are retried) and regrades; after more source
# questions finish, use a new --base.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH"
python="$repo_root/tools/video_mcp_v2/.venv/bin/python"
traces="$repo_root/scripts/evaluation/results/expanded/agent_traces"

base="" from="" workers=4 dry_run=""
only=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --from) from="$2"; shift 2 ;;
    --workers) workers="$2"; shift 2 ;;
    --index) only+=("$2"); shift 2 ;;
    --shell) export VR_DEEPSEEK_PATCH="$repo_root/tools/video_mcp_v2/deepseek_shell.patch.yml"; shift ;;
    # Same tools, but no workflow/counting/tool guidance, evidence gate, logic review or repair.
    --minimal) export VR_MINIMAL_GUIDANCE=1 VR_LOGIC_REVIEW=off VR_EVIDENCE_MAX_REPAIRS=0 VR_SECOND_OPINIONS=off; shift ;;
    # Blind visual pass (bare tools) writes an evidence ledger first; the tool pass reconciles
    # its own tool-derived ledger with it item by item and answers from the verified items.
    --ledger) export VR_LEDGER=1; shift ;;
    # Sheet procedure prompt (inference/sheet_protocol.txt) in the answering stage.
    --protocol) export VR_PROTOCOL=sheet; shift ;;
    # Another protocol version, e.g. --protocol-file scripts/evaluation/inference/sheet_protocol_v2.txt
    --protocol-file) export VR_PROTOCOL_FILE="$(cd -- "$(dirname -- "$2")" && pwd)/$(basename -- "$2")"; shift 2 ;;
    --dry-run) dry_run="--dry-run"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
for name in "$base" "$from"; do
  [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "--base and --from (safe names) are required" >&2; exit 2; }
done
[[ "$base" != "$from" ]] || { echo "--base must differ from --from" >&2; exit 2; }
[[ -f "$traces/$from/sample.json" ]] || { echo "$traces/$from/sample.json missing: not a run_deepseek_full_sample.sh run" >&2; exit 2; }
unset VR_RESEARCH_CACHE VR_STAGE_OUT
export VR_PROTOCOL=sheet

root="$traces/$base"
mkdir -p "$root"
read -r dataset indices < <("$python" - "$traces/$from" "$root/handoff.json" "${only[*]:-}" <<'PY'
import json
from pathlib import Path
import sys

source, out = map(Path, sys.argv[1:3])
only = set(sys.argv[3].split())
sample = json.loads((source / 'sample.json').read_text())
if only - set(sample['questions']):
    sys.exit('--index not in the source run: ' + ' '.join(sorted(only - set(sample['questions']), key=int)))
rows, missing = [], []
for index, key in sorted(sample['questions'].items(), key=lambda item: int(item[0])):
    if only and index not in only:
        continue
    path = source / f'q{index}' / 'handoff.json'
    if not path.is_file():
        missing.append(index); continue
    row, = json.loads(path.read_text())
    if str(row['index']) != index or row['key'] != key:
        sys.exit(f'{path} belongs to a different question')
    rows.append(row)
if not rows:
    sys.exit('No source question has a handoff yet')
if missing:
    print('Skipping questions without a handoff yet: ' + ' '.join(missing), file=sys.stderr)
if out.exists() and json.loads(out.read_text()) != rows:
    sys.exit('Existing handoff.json differs (more source questions finished?); use a new --base')
out.write_text(json.dumps(rows, indent=1) + '\n')
print(sample['dataset'], ','.join(str(r['index']) for r in rows))
PY
)

args=()
IFS=, read -r -a list <<< "$indices"
for i in "${list[@]}"; do args+=(--index "$i"); done
VR_STAGE_OUT="$root" "$python" -u "$script_dir/inference/expanded_evaluation_protocol.py" --inference "$root/handoff.json" \
  --dataset "$dataset" --workers "$workers" --tag "$base" "${args[@]}" $dry_run
[[ -n "$dry_run" ]] && exit 0
predictions="$root/agent_predictions_deepseek_$base.jsonl"
for grader in grade.py grade_lmms_eval.py; do "$python" "$script_dir/grading/$grader" "$predictions"; done
