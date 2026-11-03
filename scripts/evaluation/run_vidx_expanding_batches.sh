#!/usr/bin/env bash
# Expanding pipeline (research -> download -> inference -> answer) on the rest of Video-Index v1.1: every
# question except the 20 of vidx20_expanding_whisper_02, with the same flags (--shell --whisper). Runs in
# batches of 20 questions, 4 questions at a time, with ONE GPU job at a time on this host (model builds,
# SAM3 and D4RT share slot 0). After each batch, gc_model_builds.py --apply removes interrupted builds,
# env-store files no build uses and idle agent folders, then the fileset's file count is printed.
#
#   bash scripts/evaluation/run_vidx_expanding_batches.sh            # all batches
#   bash scripts/evaluation/run_vidx_expanding_batches.sh 3          # from batch 3 on
#
# Each batch has its own base (vidx_rest_expanding_whisper_01_bNN) under results/expanded/agent_traces/;
# rerunning resumes a batch (finished questions are skipped) and repeats its clean-up.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
python="$repo_root/tools/video_mcp_v2/.venv/bin/python"
first="${1:-1}"
# Either key: DEEPSEEK_API_KEY (DeepSeek's API) or OPENROUTER_API_KEY (same model via OpenRouter; see
# inference/llm_route.py and openrouter.patch.yml).
[[ -n "${DEEPSEEK_API_KEY:-}${OPENROUTER_API_KEY:-}" ]] || { echo "Export DEEPSEEK_API_KEY or OPENROUTER_API_KEY first" >&2; exit 2; }
export VR_LOCAL_GPU_SLOTS=1

mapfile -t batches < <("$python" - "$repo_root" <<'EOF'
import json, sys
root = sys.argv[1]
data = json.load(open(f'{root}/scripts/evaluation/../../datasets/video_index_v1_1/vstat_qa_clean.json'))['data']
total = sum(len(rows) for rows in data.values())
done = {int(i) for i in json.load(open(
    f'{root}/scripts/evaluation/results/expanded/agent_traces/vidx20_expanding_whisper_02/sample.json'))['questions']}
rest = [i for i in range(1, total + 1) if i not in done]
for start in range(0, len(rest), 20):
    print(' '.join(map(str, rest[start:start + 20])))
EOF
)

echo "${#batches[@]} batches; starting at batch $first"
for ((b = first; b <= ${#batches[@]}; b++)); do
  base=$(printf 'vidx_rest_expanding_whisper_01_b%02d' "$b")
  args=()
  for i in ${batches[b-1]}; do args+=(--index "$i"); done
  echo "=== batch $b ($base): ${batches[b-1]} -- started $(date -Is)"
  bash "$script_dir/run_deepseek_full_sample.sh" --dataset "$repo_root/datasets/video_index_v1_1" \
    --base "$base" --shell --whisper --parallel 4 "${args[@]}" || echo "batch $b exited with $? (resume by rerunning)"
  echo "=== batch $b finished $(date -Is); cleaning up"
  "$python" "$script_dir/gc_model_builds.py" --apply
  checkquota 2>/dev/null | grep -E "KARTHIKN" | tail -1 || true
done
