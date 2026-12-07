#!/usr/bin/env python3
"""Token use per run from the agents' own logs (no cost: the proxy reports none).
Codex: last token_count.total_token_usage in each rollout_*.jsonl (main session + check turn), summed per question.
Gemini CLI: the 'stats' object of stdout.jsonl and stdout_reconcile.jsonl.
Prints per run: questions with logs, uncached input, cached input, output (M tokens), and per-question means.
   python3 runs/_tokens.py RUN [RUN ...]"""
import glob, json, os, re, sys
R = '/mnt/video/visual_reasoning/runs'
def codex(q):
    u = c = o = 0
    for f in glob.glob(f'{q}/rollout_*.jsonl'):
        last = None
        for ln in open(f, errors='replace'):
            if '"token_count"' in ln and 'total_token_usage' in ln:
                last = ln
        if last:
            t = json.loads(last).get('payload', json.loads(last)).get('info', {}).get('total_token_usage') \
                or json.loads(re.search(r'"total_token_usage":(\{[^}]*\})', last).group(1))
            c += t.get('cached_input_tokens', 0); u += t.get('input_tokens', 0) - t.get('cached_input_tokens', 0)
            o += t.get('output_tokens', 0)
    return u, c, o
def codex_stream(q):
    u = c = o = 0          # codex exec --json: one usage record per turn (main session and check turn)
    for f in (f'{q}/stdout.jsonl', f'{q}/stdout_reconcile.jsonl'):
        if not os.path.exists(f): continue
        for ln in open(f, errors='replace'):
            if '"turn.completed"' in ln:
                t = json.loads(ln).get('usage', {})
                c += t.get('cached_input_tokens', 0); u += t.get('input_tokens', 0) - t.get('cached_input_tokens', 0)
                o += t.get('output_tokens', 0)
    return u, c, o
def gemini(q):
    u = c = o = 0
    for f in (f'{q}/stdout.jsonl', f'{q}/stdout_reconcile.jsonl'):
        if not os.path.exists(f): continue
        last = None
        for ln in open(f, errors='replace'):
            if '"stats"' in ln: last = ln
        if last:
            s = json.loads(last).get('stats', {})
            c += s.get('cached', 0); u += s.get('input_tokens', 0) - s.get('cached', 0); o += s.get('output_tokens', 0)
    return u, c, o
for run in sys.argv[1:]:
    T = f'{R}/{run}/traces'
    if not os.path.isdir(T): print(f'{run}: no traces yet'); continue
    tot = [0, 0, 0]; n = 0
    for q in sorted(glob.glob(f'{T}/q*')):
        if glob.glob(f'{q}/rollout_*.jsonl'): x = codex(q)
        elif os.path.exists(f'{q}/stdout.jsonl') and '"turn.completed"' in open(f'{q}/stdout.jsonl', errors='replace').read(): x = codex_stream(q)
        else: x = gemini(q)
        if sum(x): n += 1; tot = [a + b for a, b in zip(tot, x)]
    if n:
        print(f'{run:48s} q={n:3d}  uncached in {tot[0]/1e6:8.1f}M  cached in {tot[1]/1e6:8.1f}M  out {tot[2]/1e6:6.2f}M'
              f'  | per q: {tot[0]/n/1e6:.2f}M / {tot[1]/n/1e6:.2f}M / {tot[2]/n/1e3:.0f}k')
    else: print(f'{run}: no token logs')
