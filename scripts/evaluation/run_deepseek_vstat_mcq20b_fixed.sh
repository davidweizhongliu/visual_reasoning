#!/usr/bin/env bash
# No-research arm for run_deepseek_vstat_mcq20b_full.sh: the same 20 questions and the same
# answering stage (prompt, fixed video/SAM3/D4RT/dense-scan tools, evidence gate, logic review,
# repair), but with no research, research cache, downloads or external models. Every question
# gets an empty handoff row (no models, no requirements), so only the research stage differs.
#
#   bash scripts/evaluation/run_deepseek_vstat_mcq20b_fixed.sh --base vstat_mcq20b_fixed_shell_01 --shell
#   bash scripts/evaluation/run_deepseek_vstat_mcq20b_fixed.sh --base vstat_mcq20b_minimal_shell_01 --shell --minimal
#
# Everything goes in results/expanded/agent_traces/<base>/: handoff.json, the per-question
# traces, agent_predictions_deepseek_<base>.jsonl and its strict and MRA grades. Rerunning
# the same command resumes (failed questions are retried) and regrades.
# --shell keeps DeepSeek's own shell and file tools (deepseek_shell.patch.yml); web and
# sub-agents stay off.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH"
python="$repo_root/tools/video_mcp_v2/.venv/bin/python"
dataset="$repo_root/datasets/vstat"
# The frozen sample of run_deepseek_vstat_mcq20b_full.sh (checked against its hashes below).
indices=(451 485 504 539 566 574 584 634 703 798 814 815 939 995 1018 1023 1025 1112 1179 1322)

base="" workers=4 dry_run=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --workers) workers="$2"; shift 2 ;;
    --shell) export VR_DEEPSEEK_PATCH="$repo_root/tools/video_mcp_v2/deepseek_shell.patch.yml"; shift ;;
    # Ablation: same tools, but no workflow/counting/tool guidance (one-sentence tool note,
    # bare server instructions), no evidence gate, logic review or repair turns.
    --minimal) export VR_MINIMAL_GUIDANCE=1 VR_LOGIC_REVIEW=off VR_EVIDENCE_MAX_REPAIRS=0 VR_SECOND_OPINIONS=off; shift ;;
    --dry-run) dry_run="--dry-run"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$base" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "--base TAG (a safe name) is required" >&2; exit 2; }
unset VR_RESEARCH_CACHE VR_STAGE_OUT

root="$repo_root/scripts/evaluation/results/expanded/agent_traces/$base"
mkdir -p "$root"
"$python" - "$script_dir/run_deepseek_vstat_mcq20b_full.sh" "$dataset" "$root/handoff.json" "${indices[@]}" <<'PY'
import hashlib
import json
from pathlib import Path
import re
import sys

launcher, dataset, out, *indices = sys.argv[1:]
frozen = dict(re.findall(r'\[(\d+)\]=([0-9a-f]{64})', Path(launcher).read_text()))
if sorted(frozen) != sorted(indices):
    sys.exit('Index list differs from the full-pipeline sample')
dataset = Path(dataset)
questions = [q for rows in json.load(open(dataset / 'vstat_qa_clean.json'))['data'].values() for q in rows]
rows = []
for index in map(int, indices):
    q = questions[index - 1]
    key = hashlib.sha256((q['video_path'] + '::' + q['question']).encode()).hexdigest()
    if key != frozen[str(index)]:
        sys.exit(f'Question {index} differs from the frozen sample')
    source = hashlib.sha256((dataset / q['video_path']).read_bytes()).hexdigest()
    rows.append(dict(index=index, key=key, status='not_needed', models=[], source_sha256=source,
                     trace_dir=None, requirements=[], remaining_gaps=[]))
out = Path(out)
if out.exists() and json.loads(out.read_text()) != rows:
    sys.exit('Existing handoff.json differs; use a new --base')
out.write_text(json.dumps(rows, indent=1) + '\n')
PY

args=()
for i in "${indices[@]}"; do args+=(--index "$i"); done
VR_STAGE_OUT="$root" "$python" -u "$script_dir/inference/expanded_evaluation.py" --inference "$root/handoff.json" \
  --dataset "$dataset" --workers "$workers" --tag "$base" "${args[@]}" $dry_run
[[ -n "$dry_run" ]] && exit 0
predictions="$root/agent_predictions_deepseek_$base.jsonl"
for grader in grade.py grade_lmms_eval.py; do "$python" "$script_dir/grading/$grader" "$predictions"; done
