#!/usr/bin/env python3
"""Download the reported runs from the Hugging Face runs repo into one flat folder, the layout the analysis scripts
(scripts/analysis/*.py, VT_RUNS) expect: <dest>/<run_name>/{predictions.jsonl, run.json, traces/}, <dest>/<run_name>.log
and <dest>/bare/ (the DeepSeek Video-Index baseline per question). The repo groups runs by benchmark (video_index/,
video_index_native/, vstat/, hss44/, bare/); this flattens them. Run folders that already exist in <dest> are left as
they are. Called by harness/download.sh with WITH_RUNS=1.
   python download_runs.py --dest runs [--no-traces] [--only RUN_NAME ...]
Needs a Hugging Face login with access to the runs repo (HF_TOKEN or `hf auth login`).
"""
import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = os.environ.get('VT_RUNS_REPO', 'dl3533/vt-harness-runs')
GROUPS = ['video_index', 'video_index_native', 'vstat', 'hss44', 'bare']

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--dest', type=Path, required=True)
p.add_argument('--no-traces', action='store_true', help='scores only: predictions.jsonl, run.json and logs')
p.add_argument('--tables', action='store_true',
               help='what scripts/analysis needs: scores, logs and the agents\' session logs (no images or videos)')
p.add_argument('--only', nargs='*', default=[], help='download only these runs (names without the group folder)')
a = p.parse_args()
dest = a.dest.resolve()
stage = dest / '_hf_download'
dest.mkdir(parents=True, exist_ok=True)

# Hugging Face matches allow_patterns with fnmatch, where * also matches '/', so a wildcard pattern can reach into
# every run's traces. Build the list from a listing instead: exact paths for single files, and '<group>/<run>/*' only
# for a whole run folder.
api = HfApi()
ls = lambda path: list(api.list_repo_tree(REPO, repo_type='dataset', path_in_repo=path))  # noqa: E731
is_dir = lambda e: getattr(e, 'size', None) is None                                         # noqa: E731
patterns = ['README.md']
for g in GROUPS:
    for e in ls(g):
        name = e.path.split('/')[-1]
        run = name[:-4] if name.endswith('.log') else name
        if g != 'bare' and a.only and run not in a.only:
            continue
        if not is_dir(e):
            patterns.append(e.path)                   # a run's .log, a sample list, the baseline file
        elif not (a.no_traces or a.tables):
            patterns.append(f'{e.path}/*')            # the whole run folder
        else:
            patterns += [f.path for f in ls(e.path) if not is_dir(f)]   # its top-level files only
            if a.tables:                              # + each session's log (dsh, Gemini CLI, Codex)
                patterns += [f'{e.path}/traces/*/{n}' for n in ('session*.jsonl', 'stdout*.jsonl', 'rollout*.jsonl')]
snapshot_download(REPO, repo_type='dataset', local_dir=stage, allow_patterns=patterns)

moved = kept = 0
for g in GROUPS:
    gdir = stage / g
    if not gdir.is_dir():
        continue
    if g == 'bare':                                   # a folder of its own in <dest>
        (dest / 'bare').mkdir(exist_ok=True)
        for f in gdir.iterdir():
            if not (dest / 'bare' / f.name).exists():
                shutil.move(str(f), dest / 'bare' / f.name)
        continue
    for item in sorted(gdir.iterdir()):
        target = dest / item.name
        if target.exists():
            kept += 1
            continue
        shutil.move(str(item), target)
        moved += 1
if (stage / 'README.md').exists():
    shutil.copy(stage / 'README.md', dest / '_hf_README.md')
shutil.rmtree(stage, ignore_errors=True)
print(f'runs: {moved} items placed in {dest}, {kept} already there (left unchanged)')
