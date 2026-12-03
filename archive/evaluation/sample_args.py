#!/usr/bin/env python3
"""Print a frozen sample as --index arguments for harness/run_eval.py (the DeepSeek runner takes question indices;
harness/native.py takes --sample NAME directly).
   python3 scripts/evaluation/sample_args.py vstat_youtube_numeric100   ->   --index 34 --index 38 ...
"""
import json
import sys
from pathlib import Path

f = Path(__file__).resolve().parent / 'frozen_samples' / f'{sys.argv[1]}.json'
print(' '.join(f'--index {i}' for i in sorted(json.load(open(f))['indices'])))
