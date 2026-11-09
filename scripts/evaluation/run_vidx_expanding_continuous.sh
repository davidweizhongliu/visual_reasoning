#!/usr/bin/env bash
# Expanding pipeline on the rest of Video-Index v1.1 (every question except the 20 of vidx20_expanding_whisper_02),
# split into two halves so each can run on its own machine. Questions run 4 at a time with no batches: a new one
# starts whenever one finishes. One GPU job at a time on this host (model builds, SAM3 and D4RT share slot 0). Every
# hour, gc_model_builds.py --apply collects build garbage (safe while runs are active), and the fileset's file count
# is printed.
#
#   bash scripts/evaluation/run_vidx_expanding_continuous.sh 1     # first half  -> vidx_rest_expanding_whisper_01_h1
#   bash scripts/evaluation/run_vidx_expanding_continuous.sh 2     # second half -> vidx_rest_expanding_whisper_01_h2
#
# Rerunning the same command resumes (finished questions are skipped).
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
python="$repo_root/tools/video_mcp_v2/.venv/bin/python"
half="${1:?give the half: 1 or 2}"
[[ "$half" == 1 || "$half" == 2 ]] || { echo "half must be 1 or 2" >&2; exit 2; }
[[ -n "${DEEPSEEK_API_KEY:-}" ]] || { echo "Export DEEPSEEK_API_KEY first" >&2; exit 2; }
export VR_LOCAL_GPU_SLOTS=1

indices=$("$python" - "$repo_root" "$half" <<'EOF'
import json, sys
root, half = sys.argv[1], int(sys.argv[2])
data = json.load(open(f'{root}/datasets/video_index_v1_1/vstat_qa_clean.json'))['data']
total = sum(len(rows) for rows in data.values())
done = {int(i) for i in json.load(open(
    f'{root}/scripts/evaluation/results/expanded/agent_traces/vidx20_expanding_whisper_02/sample.json'))['questions']}
rest = [i for i in range(1, total + 1) if i not in done]
middle = (len(rest) + 1) // 2
print(' '.join(map(str, rest[:middle] if half == 1 else rest[middle:])))
EOF
)
args=()
for i in $indices; do args+=(--index "$i"); done
base="vidx_rest_expanding_whisper_01_h$half"
echo "half $half: ${#args[@]} flags for $(wc -w <<< "$indices") questions -> $base, started $(date -Is)"

( while sleep 3600; do
    echo "--- hourly clean-up $(date -Is)"
    "$python" "$script_dir/gc_model_builds.py" --apply 2>&1 | grep -v Warning || true
    checkquota 2>/dev/null | grep -E "KARTHIKN" | tail -1 || true
  done ) &
cleaner=$!
trap 'kill "$cleaner" 2>/dev/null || true' EXIT

bash "$script_dir/run_deepseek_full_sample.sh" --dataset "$repo_root/datasets/video_index_v1_1" \
  --base "$base" --shell --whisper --parallel 4 "${args[@]}"
echo "half $half finished $(date -Is); final clean-up"
"$python" "$script_dir/gc_model_builds.py" --apply 2>&1 | grep -v Warning || true
checkquota 2>/dev/null | grep -E "KARTHIKN" | tail -1 || true
