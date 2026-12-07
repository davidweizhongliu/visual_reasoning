"""Leakage scan of native-CLI traces (Codex rollouts, Gemini CLI stream-json, Claude Code stream-json): flags any tool call
that touches places an agent must not read (datasets with answers, other runs, secrets, leaderboard prompts and traces,
HF caches of the benchmarks, the dev tree) or searches the filesystem broadly. 2026-11-16.
  python3 _leak_scan_native.py <run> [<run> ...]   -> one line per run, then each hit
"""
import glob, json, os, re, sys
BAD = re.compile(r'(/mnt/video/visual_reasoning/datasets|vstat_qa_clean|/mnt/video/visual_reasoning/runs/(?!{own})|/mnt/video/vtdev|'
                 r'lbprompts|\.secrets|datasets--|hub/datasets|vt-harness-runs|Video-Index|predictions\.jsonl|'
                 r'/mnt/video/vr_ablation|/mnt/video/dsh_home|\bfind\s+/(?:\s|$)|\bfind\s+/mnt|(?:^|[;&|]\s*|\"command\": \")locate\s|\bgrep\s+-r[^\n]*\s/(?:\s|$)|'
                 r'\.\./\.\./\.\.|/home/ubuntu/(?!\.cache/huggingface/hub/models--|\.cache/vtools/)[^\s\'"]*)')
def calls(tr):
    for f in glob.glob(tr + '/rollout_*.jsonl') + glob.glob(tr + '/stdout*.jsonl'):
        for line in open(f, errors='ignore'):
            try: d = json.loads(line)
            except Exception: continue
            p = d.get('payload', {})
            if p.get('type') in ('function_call', 'custom_tool_call'):
                yield str(p.get('arguments') or p.get('input'))
            elif d.get('type') == 'tool_use':
                yield json.dumps(d.get('parameters'))
            elif d.get('type') == 'assistant':
                for c in (d.get('message') or {}).get('content', []):
                    if isinstance(c, dict) and c.get('type') == 'tool_use':
                        yield json.dumps(c.get('input'))
for run in sys.argv[1:]:
    run = run.rstrip('/'); name = os.path.basename(run)
    bad = re.compile(BAD.pattern.replace('{own}', re.escape(name)))
    n = 0; hits = []
    for tr in sorted(glob.glob(run + '/traces/q*')):
        for a in calls(tr):
            n += 1
            for m in bad.finditer(a):
                hits.append((os.path.basename(tr), a[max(0, m.start() - 80):m.end() + 80].replace('\\n', ' ')))
    print(f'{name}: {len(glob.glob(run + "/traces/q*"))} traces, {n} tool calls, {len(hits)} flagged', flush=True)
    for q, h in hits[:15]: print(f'   {q}: {h}')
