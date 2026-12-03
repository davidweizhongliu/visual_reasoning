#!/usr/bin/env python3
"""Extract the Video-Index leaderboard's own prompts (prompt.txt, command.json, schema.json) for the CLI reference
models from the official trace archives into a folder agents never see (default datasets/lbprompts).
native.py builds every native-CLI prompt from these.   python3 scripts/evaluation/extract_lbprompts.py [--out DIR]"""
import argparse
import tarfile
from pathlib import Path

MODELS = ['claude-opus-5-5', 'gemini-4-argon', 'gpt-6-astra', 'gemini-3.8-flash']
REPO = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument('--traces', default=str(REPO / 'datasets' / 'video_index_v1_1' / 'traces'))
p.add_argument('--out', default=str(REPO / 'datasets' / 'lbprompts'))   # datasets/ is hidden from agents
a = p.parse_args()
for m in MODELS:
    n = 0
    with tarfile.open(f'{a.traces}/{m}.tar.gz') as t:
        for x in t:
            parts = x.name.split('/')
            if len(parts) == 3 and x.isfile() and parts[2] in ('prompt.txt', 'command.json', 'schema.json'):
                dest = Path(a.out) / m / parts[1] / parts[2]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(t.extractfile(x).read())
                n += 1
    print(f'{m}: {n} files')
