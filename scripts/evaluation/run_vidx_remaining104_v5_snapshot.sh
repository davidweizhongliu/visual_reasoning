#!/usr/bin/env bash
# Ubuntu/local GPU: 104 non-measure questions, full v5, OpenRouter, 10 parallel.
# Seed an isolated mutable cache from the pre-VideoIndex snapshot, never training/.
# --prepare-only materializes/verifies the cache without launching API/GPU work.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
cd "$repo_root"
prepare_only=""
if [[ "${1:-}" == --prepare-only ]]; then prepare_only=1; shift; fi
[[ $# == 0 ]] || { echo "Usage: $0 [--prepare-only]" >&2; exit 2; }
base=vidx_remaining104_v5_previdx_snapshot_01
cache="$repo_root/scripts/evaluation/results/research_cache/$base"
run="$repo_root/scripts/evaluation/results/expanded/agent_traces/$base"
mkdir -p "$(dirname "$run")"
exec 9>"$run.launcher.lock"
flock -n 9 || { echo "This snapshot launcher is already running." >&2; exit 1; }
if [[ -e "$run" && ! -f "$cache/snapshot_origin.json" ]]; then
  echo "Existing run has no verified cache provenance; refusing to resume." >&2
  exit 1
fi
if [[ -z "$prepare_only" ]]; then
  : "${OPENROUTER_API_KEY:?Export OPENROUTER_API_KEY first}"
fi
python3 "$script_dir/prepare_research_cache_snapshot.py" --destination "$cache"
[[ -z "$prepare_only" ]] || exit 0
export VR_RESEARCH_CACHE_DIR="$cache"
export VR_LLM_ROUTE=openrouter VR_GPU_QUEUE=local
indices=()
for i in {12..62} {70..83} {90..95} {97..114} {135..148} 150; do
  indices+=(--index "$i")
done
echo "Starting $base with 104 questions and cache $VR_RESEARCH_CACHE_DIR"
bash "$script_dir/run_deepseek_full_sample_v5.sh" \
  --dataset "$repo_root/datasets/video_index_v1_1" \
  --base "$base" --prepare full --shell --whisper --parallel 10 \
  "${indices[@]}" 2>&1 | tee -a "$repo_root/$base.log"
