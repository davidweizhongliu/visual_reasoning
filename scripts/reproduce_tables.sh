#!/usr/bin/env bash
# Reproduce every reported number from the released runs (no GPU, no API keys): the tables of
# docs/REBUTTAL_RESULTS_20261207.md, the tests of docs/REBUTTAL_SIGNIFICANCE_20261207.md, Table 2 and session times,
# for the three models (DeepSeek V4.1 Flash, GPT-6.1 Sol, Gemini 4 Argon) x five arms on the main 444 questions.
#   bash harness/download.sh tables      # once: the runs' predictions, plus Video-Index metadata (VT_RUNS: runs folder)
#   bash scripts/reproduce_tables.sh     # writes results/tables.txt and compares it with results/expected_tables.txt
# Each script prints one part. The bootstraps and permutation tests are seeded, so the output is identical on every
# machine. Takes about a minute.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
command -v uv >/dev/null || { echo "missing: uv (curl -LsSf https://astral.sh/uv/install.sh | sh)"; exit 2; }
runs="${VT_RUNS:-runs}"
[[ -f "$runs/bare/vidx_bare_deepseek_per_question.csv" ]] && [[ -f datasets/video_index_v1_1/index_map.json ]] \
  && [[ -f datasets/video_index_v1_1/traces/gemini-4-argon.tar.gz ]] || { echo "run: bash harness/download.sh tables"; exit 2; }
PY=(uv run --quiet --no-project --python 3.12 --with numpy==2.5.4 python)   # --quiet: uv's own messages (install times) would otherwise land in the output
mkdir -p results
out=results/tables.txt
: > "$out"
for s in final_tables:"Results tables, docs/REBUTTAL_RESULTS_20261207.md" \
         significance:"Significance tests, docs/REBUTTAL_SIGNIFICANCE_20261207.md" \
         tasks:"Table 2, YT numeric net wins per task, Text vs Bare" session_time:"Session time, Text vs Bare" \
         vision_split:"Text vs Overlay where Bare fails, docs/preregistration/preregistration_vision_20261207.locked.md"; do
  name=${s%%:*}; what=${s#*:}
  echo "##### scripts/analysis/$name.py ($what)" | tee -a "$out"
  "${PY[@]}" "scripts/analysis/$name.py" >> "$out" 2>&1
  echo >> "$out"
done
if diff -q "$out" results/expected_tables.txt >/dev/null; then
  echo "REPRODUCED: results/tables.txt is identical to results/expected_tables.txt"
else
  echo "DIFFERENT from results/expected_tables.txt:"; diff "$out" results/expected_tables.txt | head -40; exit 1
fi
