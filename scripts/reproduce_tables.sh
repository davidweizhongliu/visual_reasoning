#!/usr/bin/env bash
# Reproduce every number in the paper and supplement from the released runs (no GPU, no API keys).
#   bash harness/download.sh tables      # once: the runs' scores and session logs, plus dataset metadata
#   bash scripts/reproduce_tables.sh     # writes results/tables.txt and compares it with results/expected_tables.txt
# Each script prints one part (paper sections in brackets). All bootstraps and permutation tests are seeded, so the
# output is identical on every machine. Takes about 15 minutes (the permutation tests are plain Python loops).
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
command -v uv >/dev/null || { echo "missing: uv (curl -LsSf https://astral.sh/uv/install.sh | sh)"; exit 2; }
[[ -d runs ]] && [[ -f datasets/video_index_v1_1/index_map.json ]] || { echo "run: bash harness/download.sh tables"; exit 2; }
PY=(uv run --quiet --no-project --python 3.12 --with numpy==2.5.4 python)   # --quiet: uv's own messages (install times) would otherwise land in the output
mkdir -p results
out=results/tables.txt
: > "$out"
for s in main_results:"Tables 1 and 3, Sec. 5.1-5.2, per-model tests" tasks:"Table 2" tool_use:"Table 4, tool-use rates" \
         heldout:"Sec. 5.3, held-out test" overlays:"Table 5" table6_cis:"Supplement Table 6, intervals" \
         check_and_split:"Supplement: without the consistency check; question-level tool-use split"; do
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
