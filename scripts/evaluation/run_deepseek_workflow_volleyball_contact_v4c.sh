#!/usr/bin/env bash
# WORKFLOW HARNESS (copy of run_deepseek_fixed_sample.sh): the fixed tools plus required workflow_*
# steps (tools/video_mcp_workflow), the workflow prompt (inference/workflow_protocol_volleyball_contact_v4c.txt unless
# --protocol-file is given), --shell and --minimal by default, and an answer gate that resumes the
# session until the final ANSWER equals workflow_answer (VR_WORKFLOW_MAX_REPAIRS, default 3).
#
#   bash scripts/evaluation/run_deepseek_workflow_sample.sh --dataset datasets/fable_test_data \
#     --base train77_workflow_t1 --index 5 --index 62
#
# Original notes for the fixed harness:
# Fixed harness (no research, research cache, downloads or external models) on any set of
# questions: the answering stage of the expanding pipeline (prompt, fixed video/SAM3/D4RT/
# dense-scan tools, evidence gate, logic review, repair) with an empty handoff row per question.
# Same arm as run_deepseek_vstat_mcq20b_fixed.sh, which hard-codes held-out set 2.
#
#   bash scripts/evaluation/run_deepseek_fixed_sample.sh --dataset datasets/vstat \
#     --base vstat_hard_mcq20_fixed_shell_01 --shell --index 340 --index 351 ...
#
# Everything goes in results/expanded/agent_traces/<base>/: sample.json (frozen selection:
# index -> sha256(video_path::question)), handoff.json, the per-question traces,
# agent_predictions_deepseek_<base>.jsonl and its strict and MRA grades. Rerunning the same
# command resumes (failed questions are retried) and regrades.
# --shell keeps DeepSeek's own shell and file tools (deepseek_shell.patch.yml); web and
# sub-agents stay off. --minimal drops workflow guidance, the evidence gate, logic review and
# repair.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
export PATH="${DSH_BIN_DIR:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin}:$PATH"
python="$repo_root/tools/video_mcp_v2/.venv/bin/python"
dataset="" indices=()

base="" workers=4 dry_run="" evaluator=expanded_evaluation_workflow_volleyball_contact_v4c.py
unset VR_WORKFLOW_BLIND  # only --blind sets it
export VR_DEEPSEEK_PATCH="$repo_root/tools/video_mcp_v2/deepseek_shell.patch.yml"
export VR_MINIMAL_GUIDANCE=1 VR_LOGIC_REVIEW=off VR_SECOND_OPINIONS=off
export VR_PROTOCOL=sheet VR_PROTOCOL_FILE="$script_dir/inference/workflow_protocol_volleyball_contact_v4c.txt"
# No web from the agent's shell: HTTP(S) goes to a closed local port except the DeepSeek API (dsh and the
# blind-mode rewrite call) and the npm registry (npx starting dsh), which honour NO_PROXY. Raw sockets are
# not blocked; the trace audit still checks for network use.
dead_proxy=http://127.0.0.1:9
export HTTP_PROXY=$dead_proxy HTTPS_PROXY=$dead_proxy ALL_PROXY=$dead_proxy \
       http_proxy=$dead_proxy https_proxy=$dead_proxy all_proxy=$dead_proxy \
       NO_PROXY=api.deepseek.com,registry.npmjs.org,localhost,127.0.0.1 \
       no_proxy=api.deepseek.com,registry.npmjs.org,localhost,127.0.0.1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) base="$2"; shift 2 ;;
    --workers) workers="$2"; shift 2 ;;
    --dataset) dataset="$(cd -- "$2" && pwd)"; shift 2 ;;
    --index) indices+=("$2"); shift 2 ;;
    --shell) export VR_DEEPSEEK_PATCH="$repo_root/tools/video_mcp_v2/deepseek_shell.patch.yml"; shift ;;
    # Ablation: same tools, but no workflow/counting/tool guidance (one-sentence tool note,
    # bare server instructions), no evidence gate, logic review or repair turns.
    --minimal) export VR_MINIMAL_GUIDANCE=1 VR_LOGIC_REVIEW=off VR_EVIDENCE_MAX_REPAIRS=0 VR_SECOND_OPINIONS=off; shift ;;
    # Fixed tools plus a procedure prompt: runs expanded_evaluation_protocol.py with that file.
    --protocol-file) export VR_PROTOCOL=sheet VR_PROTOCOL_FILE="$(cd -- "$(dirname -- "$2")" && pwd)/$(basename -- "$2")"; shift 2 ;;
    # Question-blind labelling: a first session labels every event from a neutral rewrite of the question,
    # the labels are locked, and a second session answers the real question from them.
    --blind) export VR_WORKFLOW_BLIND=1; shift ;;
    --dry-run) dry_run="--dry-run"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$base" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "--base TAG (a safe name) is required" >&2; exit 2; }
[[ -n "$dataset" && -f "$dataset/vstat_qa_clean.json" ]] || { echo "--dataset DIR with vstat_qa_clean.json is required" >&2; exit 2; }
(( ${#indices[@]} )) || { echo "Give one or more --index" >&2; exit 2; }
unset VR_RESEARCH_CACHE VR_STAGE_OUT TIMEOUT  # a TIMEOUT left in the shell would undercut the SAM3 wait

root="$repo_root/scripts/evaluation/results/expanded/agent_traces/$base"
mkdir -p "$root"
"$python" - "$dataset" "$root/sample.json" "$root/handoff.json" "${indices[@]}" <<'PY'
import hashlib
import json
from pathlib import Path
import re
import sys

dataset, sample_path, out, *indices = sys.argv[1:]
dataset = Path(dataset)
questions = [q for rows in json.load(open(dataset / 'vstat_qa_clean.json'))['data'].values() for q in rows]
indices = sorted(set(map(int, indices)))
if any(not 1 <= i <= len(questions) for i in indices):
    sys.exit('--index out of range')
sample = dict(dataset=str(dataset), questions={
    str(i): hashlib.sha256((questions[i - 1]['video_path'] + '::' + questions[i - 1]['question']).encode()).hexdigest()
    for i in indices})
sample_path = Path(sample_path)
if sample_path.exists() and json.loads(sample_path.read_text()) != sample:
    sys.exit('Existing sample.json differs (other questions or dataset); use a new --base')
sample_path.write_text(json.dumps(sample, indent=1) + '\n')
rows = []
for index in indices:
    q = questions[index - 1]
    key = sample['questions'][str(index)]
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
VR_STAGE_OUT="$root" "$python" -u "$script_dir/inference/$evaluator" --inference "$root/handoff.json" \
  --dataset "$dataset" --workers "$workers" --tag "$base" "${args[@]}" $dry_run
[[ -n "$dry_run" ]] && exit 0
predictions="$root/agent_predictions_deepseek_$base.jsonl"
for grader in grade.py grade_lmms_eval.py; do "$python" "$script_dir/grading/$grader" "$predictions"; done
