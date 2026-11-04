#!/usr/bin/env bash
# Expanding pipeline on the rest of Video-Index v1.1 (every question except the 20 of vidx20_expanding_whisper_02),
# split into two halves so each can run on its own machine. Questions run VR_WORKERS at a time (default 4) with no
# batches: a new one starts whenever one finishes. GPU jobs (model builds, SAM3, D4RT) share local slots: 1 on Della;
# elsewhere no count limit, only each job's wait for VR_LOCAL_MIN_FREE_GPU_MIB (20000) of free GPU memory. Every
# hour, gc_model_builds.py --apply collects build garbage (safe while runs are active), and the fileset's file count
# is printed (free disk space where there is no checkquota). Setting up another machine: SETUP.md, section 6.
#
#   bash scripts/evaluation/run_vidx_expanding_continuous.sh 1     # first half  -> vidx_rest_expanding_whisper_01_h1
#   bash scripts/evaluation/run_vidx_expanding_continuous.sh 2     # second half -> vidx_rest_expanding_whisper_01_h2
#   bash scripts/evaluation/run_vidx_expanding_continuous.sh 1 v2  # v2 research stage -> vidx_rest_expanding_v2_whisper_01_h1
#   VR_WORKERS=8 bash scripts/evaluation/run_vidx_expanding_continuous.sh 2 v2   # 8 questions at once
#   bash scripts/evaluation/run_vidx_expanding_continuous.sh all v2 # all 150 (the 20 + both halves) -> vidx_all_expanding_v2_whisper_01
#
# Rerunning the same command resumes (finished questions are skipped).
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
python="$repo_root/tools/video_mcp_v2/.venv/bin/python"
half="${1:?give the half: 1, 2 or all}"
[[ "$half" == 1 || "$half" == 2 || "$half" == all ]] || { echo "half must be 1, 2 or all" >&2; exit 2; }
# Optional second argument v2: the v2 research stage (run_deepseek_full_sample_v2.sh; other stages identical).
# v4: v2 research with routes, plus a build stage whose validated tools the answering agent can call
# (run_deepseek_full_sample_v4.sh; no logic reviewer).
# v5: v4 made domain-general (gaps may be measuring, recognising or locating; footage labelled by how it was
# filmed), span outputs for built tools, and an agent sandbox that shows only this run's question folder, the
# configured research cache and the agent's own sessions (run_deepseek_full_sample_v5.sh).
variant="${2:-}"
[[ -z "$variant" || "$variant" =~ ^v[245]$ ]] || { echo "variant must be empty, v2, v4 or v5" >&2; exit 2; }
# Either key: DEEPSEEK_API_KEY (DeepSeek's API) or OPENROUTER_API_KEY (same model via OpenRouter; see
# inference/llm_route.py and openrouter.patch.yml).
[[ -n "${DEEPSEEK_API_KEY:-}${OPENROUTER_API_KEY:-}" ]] || { echo "Export DEEPSEEK_API_KEY or OPENROUTER_API_KEY first" >&2; exit 2; }
workers="${VR_WORKERS:-4}"
[[ "$workers" =~ ^[1-9][0-9]*$ ]] || { echo "VR_WORKERS must be a positive integer" >&2; exit 2; }
# Della (shared login-node GPU): one GPU job at a time. Without Slurm (another machine with its own GPU), GPU jobs
# run on this host only with no count limit (64 slots): a job starts once VR_LOCAL_MIN_FREE_GPU_MIB of GPU memory is
# free, and one that does not finish locally fails. Two jobs that start together can both see the same free memory,
# so a burst can still run out; raise VR_LOCAL_MIN_FREE_GPU_MIB if that happens. An exported VR_LOCAL_GPU_SLOTS wins.
if command -v sbatch >/dev/null; then export VR_LOCAL_GPU_SLOTS="${VR_LOCAL_GPU_SLOTS:-1}"
else export VR_GPU_QUEUE=local VR_LOCAL_GPU_SLOTS="${VR_LOCAL_GPU_SLOTS:-64}"; fi

# The halves are frozen in vidx_rest_halves.json (computed from vidx20_expanding_whisper_02's sample, which
# exists only on Della) so another machine runs exactly the same questions.
# all = every Video-Index question: the 20 of vidx20_expanding_whisper_02 ("excluded") plus both halves.
indices=$("$python" -c 'import json, sys; d = json.load(open(sys.argv[1]))
print(" ".join(map(str, sorted(d["excluded"] + d["half1"] + d["half2"]) if sys.argv[2] == "all" else d["half" + sys.argv[2]])))' \
  "$script_dir/vidx_rest_halves.json" "$half")
args=()
for i in $indices; do args+=(--index "$i"); done
if [[ "$half" == all ]]; then base="vidx_all_expanding${variant:+_$variant}_whisper_01"
else base="vidx_rest_expanding${variant:+_$variant}_whisper_01_h$half"; fi
echo "half $half: $(wc -w <<< "$indices") questions -> $base, $workers at a time, GPU slots $VR_LOCAL_GPU_SLOTS, started $(date -Is)"

usage() { if command -v checkquota >/dev/null; then checkquota 2>/dev/null | grep -E "KARTHIKN" | tail -1 || true
          else df -h --output=avail,iavail "$repo_root" | tail -1; fi; }
( while sleep 3600; do
    echo "--- hourly clean-up $(date -Is)"
    "$python" "$script_dir/gc_model_builds.py" --apply 2>&1 | grep -v Warning || true
    usage
  done ) &
cleaner=$!
trap 'kill "$cleaner" 2>/dev/null || true' EXIT

bash "$script_dir/run_deepseek_full_sample${variant:+_$variant}.sh" --dataset "$repo_root/datasets/video_index_v1_1" \
  --base "$base" --shell --whisper --parallel "$workers" "${args[@]}"
echo "half $half finished $(date -Is); final clean-up"
"$python" "$script_dir/gc_model_builds.py" --apply 2>&1 | grep -v Warning || true
usage
