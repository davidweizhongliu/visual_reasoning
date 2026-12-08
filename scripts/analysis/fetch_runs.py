#!/usr/bin/env python3
"""Download what the analysis scripts read from the Hugging Face runs repo: predictions.jsonl and run.json of every
run folder in common.all_runs() (no traces, no videos), plus DeepSeek's official Video-Index result (bare/), into one
flat folder: <dest>/<run_name>/{predictions.jsonl, run.json} and <dest>/bare/. Files already in <dest> are kept.
Called by harness/download.sh tables.
   python fetch_runs.py --dest runs
Needs a Hugging Face login with access to the runs repo (VT_RUNS_REPO, default dl3533/vt-harness-runs).
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import all_runs, hf_group  # noqa: E402

REPO = os.environ.get('VT_RUNS_REPO', 'dl3533/vt-harness-runs')
BARE = 'bare/vidx_bare_deepseek_per_question.csv'

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--dest', type=Path, required=True)
a = p.parse_args()
dest = a.dest.resolve()
dest.mkdir(parents=True, exist_ok=True)
stage = dest / '_hf_download'

want = {BARE: dest / BARE}
for n in all_runs():
    for f in ('predictions.jsonl', 'run.json'):
        want[f'{hf_group(n)}/{n}/{f}'] = dest / n / f
todo = [k for k, v in want.items() if not v.exists()]
if todo:
    # exact paths only: Hugging Face matches allow_patterns with fnmatch, where * also matches '/'
    snapshot_download(REPO, repo_type='dataset', local_dir=stage, allow_patterns=todo)
    for k in todo:
        if not (stage / k).exists():
            sys.exit(f'missing in {REPO}: {k}')
        want[k].parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stage / k), want[k])
    shutil.rmtree(stage, ignore_errors=True)
print(f'runs: {len(all_runs())} run folders in {dest} ({len(todo)} files downloaded, {len(want) - len(todo)} already there)')
