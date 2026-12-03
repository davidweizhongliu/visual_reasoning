#!/usr/bin/env bash
# Step 3 of 3: rerun v5 on Video-Index v1.1 (144 questions) exactly as reported, then score it.
#   DEEPSEEK_API_KEY=sk-... bash harness/reproduce_videoindex.sh
#   NAME=my_run WORKERS=4 bash harness/reproduce_videoindex.sh --index 10 --index 11   # a subset / another name
# Needs a GPU (one vt tool server starts per visible GPU; ~20-36 GB host RAM each), the DeepSeek API key, and the
# outputs of install.sh and download.sh. Model: DeepSeek V4.1 Flash (the 1017 snapshot), which DeepSeek's API serves
# as "deepseek-flash" - the API alias cannot be pinned, so a rerun uses whatever that alias serves on the day.
# Answers vary between runs of the same setup (two bare runs disagreed on 23 of 144), so expect a score near 38/144.
# A rerun under the same NAME resumes where it stopped.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/.." && pwd)"
cd "$here"
[[ -n "${DEEPSEEK_API_KEY:-}" ]] || { echo "set DEEPSEEK_API_KEY"; exit 2; }
[[ -f "$repo/datasets/video_index_v1_1/vstat_qa_clean.json" ]] || { echo "run harness/download.sh first"; exit 2; }
NAME="${NAME:-vi144_vtools_v05_repro}"
WORKERS="${WORKERS:-12}"
runs="${VT_RUNS:-$repo/runs}"

# The question plans the reported runs used (one DeepSeek call per question, from the question text only).
# Seeding the runner's cache with them makes the overview passes the same as in the reported run.
mkdir -p "$runs/_cache"
.venv/bin/python - "$runs/_cache/question_plan.json" <<'PY'
import json, sys
from pathlib import Path
dst = Path(sys.argv[1])
cache = json.loads(dst.read_text()) if dst.exists() else {}
plans = json.load(open('question_plans.json'))
added = {k: v for k, v in plans.items() if k not in cache}
cache.update(added)
dst.write_text(json.dumps(cache, indent=1))
print(f'question plans: {len(plans)} from question_plans.json ({len(added)} added to the cache)')
PY

args=("$@")
[[ ${#args[@]} -gt 0 ]] || args=(--all)
# The exact flags of runs/vi144_vtools_v05 (commit 992bba5): tools, overview, origins, check turn, speech overview,
# one pass, 3600 s per question.
.venv/bin/python run_eval.py --dataset "$repo/datasets/video_index_v1_1" --runs "$runs" --name "$NAME" \
  --workers "$WORKERS" --vtools --overview --origins --reconcile --speech-overview "${args[@]}" \
  2>&1 | tee -a "$runs/$NAME.log"
.venv/bin/python score.py "$runs/$NAME"
