#!/usr/bin/env python3
"""Spend of the 2026-11-25 rebuttal runs at $2 / $0.10 / $10 per million uncached input / cached input / output tokens
(Gemini 4 Argon intro price through 2026-11-30; GPT-6.1 Sol list price). Finished sessions only (tokens are logged at
the end of a session), so the true spend runs ahead by the sessions in progress.
   python3 runs/_spend_today.py            -> one line: total and per run"""
import glob, importlib.util, os
R = '/mnt/video/visual_reasoning/runs'
spec = importlib.util.spec_from_file_location('tok', f'{R}/_tokens.py'); tok = importlib.util.module_from_spec(spec)
src = open(f'{R}/_tokens.py').read().split('for run in sys.argv[1:]:')[0]; exec(src, tok.__dict__)
RUNS = ['vstat_ytnum_heldout393_native_gpt61sol_bare', 'vstat_ytnum_heldout393_native_gpt61sol_v5',
        'dev_native_gpt61sol_ovl_smoke', 'vstat_ytnum_heldout393_native_argon_ovl', 'dev_native_argon_ovl_nocheck_smoke',
        'vstat_ytnum100_native_gpt61sol_ovl', 'vi144_native_gpt61sol_ovl', 'vstat_yt100_native_gpt61sol_ovl',
        'vstat_selfrec100_native_gpt61sol_ovl']
total, parts = 0.0, []
for run in RUNS:
    u = c = o = 0
    for q in glob.glob(f'{R}/{run}/traces/q*'):
        if glob.glob(f'{q}/rollout_*.jsonl'): x = tok.codex(q)
        elif os.path.exists(f'{q}/stdout.jsonl') and '"turn.completed"' in open(f'{q}/stdout.jsonl', errors='replace').read(): x = tok.codex_stream(q)
        else: x = tok.gemini(q)
        u += x[0]; c += x[1]; o += x[2]
    cost = u * 2e-6 + c * 0.1e-6 + o * 10e-6
    if cost: parts.append(f'{run.replace("_native_", " ").replace("vstat_", "")} ${cost:.0f}')
    total += cost
print(f'${total:.0f} | ' + '; '.join(parts), flush=True)
