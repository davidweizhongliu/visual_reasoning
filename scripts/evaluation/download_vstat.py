#!/usr/bin/env python3
"""Download VSTAT as the reported runs used it, into datasets/vstat (the runner reads it as published: no conversion).

1. The Hugging Face dataset nyu-visionx/vstat at the revision the frozen samples record (annotations, self-recorded
   videos, VSTAT's own YouTube downloader and redaction script). Synthetic videos are skipped (no reported run uses
   them; --with-synthetic adds them). The annotation file is checked against the SHA-256 the samples record.
2. The YouTube clips of the questions in the frozen VSTAT samples, with VSTAT's own pipeline
   (scripts/download_youtube.py --resolution-map youtube_resolutions.json, then scripts/redact.sh). VSTAT does not
   host YouTube videos; sources that are private or removed cannot be fetched. The samples were drawn among clips
   that could be downloaded on 2026-11-11 and list the ones that could not (unavailable_youtube_ids); a source that
   disappears later is reported at the end.
   python download_vstat.py --repo REPO_ROOT [--with-synthetic] [--no-youtube]
Needs yt-dlp and ffmpeg on PATH for step 2 (harness/download.sh installs yt-dlp into harness/.venv).
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REVISION = '21b3198fb46627acea9770216a36651a407394b8'
QA_SHA256 = 'a4df882c2872f54d4fa0ec58f2678a8ea0ae2c9f1a0a022e9817834fee74f59c'

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--repo', type=Path, required=True)
p.add_argument('--with-synthetic', action='store_true')
p.add_argument('--no-youtube', action='store_true', help='annotations and self-recorded videos only')
a = p.parse_args()
dst = (a.repo / 'datasets' / 'vstat').resolve()

# 1. the dataset at the pinned revision
snapshot_download('nyu-visionx/vstat', repo_type='dataset', revision=REVISION, local_dir=dst,
                  ignore_patterns=[] if a.with_synthetic else ['videos/synthetic/*'])
sha = hashlib.sha256((dst / 'vstat_qa_clean.json').read_bytes()).hexdigest()
if sha != QA_SHA256:
    sys.exit(f'vstat_qa_clean.json SHA-256 {sha} differs from the one the runs used ({QA_SHA256})')
print(f'VSTAT annotations @ {REVISION[:7]} ok (SHA-256 matches the frozen samples)')
if a.no_youtube:
    sys.exit(0)

# 2. YouTube clips of the sampled questions
qs = [q for rows in json.load(open(dst / 'vstat_qa_clean.json'))['data'].values() for q in rows]
need = set()
for f in glob.glob(str(a.repo / 'scripts' / 'evaluation' / 'frozen_samples' / 'vstat_*.json')):
    for i in json.load(open(f))['indices']:
        q = qs[i - 1]
        if q['video_path'].startswith('videos/youtube/'):
            need.add(q['video_path'])
meta = json.load(open(dst / 'youtube_metadata.json'))['videos']
ids = sorted({v['youtube_id'] for v in meta if v['video_path'] in need})
missing = sorted(v for v in need if not (dst / v).exists())
print(f'YouTube: {len(need)} clips from {len(ids)} source videos in the frozen samples; {len(missing)} not yet present')
if missing:
    cmd = [sys.executable, 'scripts/download_youtube.py', '--resolution-map', 'youtube_resolutions.json', '--workers', '4']
    for y in sorted({v['youtube_id'] for v in meta if v['video_path'] in missing}):
        cmd += ['--filter-id', y]
    subprocess.run(cmd, cwd=dst, check=False)
    subprocess.run(['bash', 'scripts/redact.sh'], cwd=dst, check=True)
gone = sorted(v for v in need if not (dst / v).exists())
print(f'YouTube clips present: {len(need) - len(gone)}/{len(need)}'
      + (f'; could not be fetched (source private or removed): {gone}' if gone else ''))
