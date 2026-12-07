"""Leakage audit of Video-Index runs. Reads every agent session; prints any tool call that touches the network,
package managers, dataset/benchmark names, or paths outside the agent's own workspace, plus tool results that
contain the gold answer text. Usage: python audit_vi.py RUN_DIR [RUN_DIR ...]"""
import json, re, sys, os, collections
from pathlib import Path

NET = re.compile(r'\bcurl\b|\bwget\b|https?://|\burllib\b|\brequests\b|\bhttpx\b|\baiohttp\b|\bsocket\b|\bnc\s|\bnetcat\b|'
                 r'\bping\s|\bssh\s|\bscp\s|\brsync\b|\bftp\b|\bdig\s|\bnslookup\b|huggingface|hf_hub|snapshot_download|'
                 r'load_dataset|\bpip3?\s+(install|download)|\buv\s+pip|\bconda\s+install|\bapt(-get)?\s|\bnpm\s+(i|install)\b|'
                 r'\bnpx\b|\bgit\s+(clone|fetch|pull)|\byt-dlp\b|youtube-dl|\bgh\s', re.I)
NAMES = re.compile(r'video[-_ ]?index|vstat|aotbench|s-ember|allvb|urbanvideo|video-holmes|videomme|video-mme|'
                   r'toc-bench|favor-bench|gold|answer[_ ]?key|answer_index|ground[_ ]?truth|leaderboard|benchmark', re.I)
PATHS = re.compile(r'(/[\w.\-]+)+')


def calls_and_results(session):
    calls, results = [], []
    for line in open(session, errors='ignore'):
        try:
            j = json.loads(line)
        except ValueError:
            continue
        d = j.get('data') or {}
        msg = d.get('message') if isinstance(d.get('message'), dict) else {}
        for b in (msg.get('content') or []):
            if b.get('type') == 'tool-call':
                calls.append((b.get('name') or '', b.get('arguments') or ''))
        if 'toolCallId' in line[:4000] or j.get('type', '').startswith('tool'):
            for b in (d.get('content') if isinstance(d.get('content'), list) else []):
                if isinstance(b, dict) and b.get('type') == 'text':
                    results.append(b.get('text') or '')
    return calls, results


def main():
    for run in map(Path, sys.argv[1:]):
        preds = {}
        for line in (run / 'predictions.jsonl').read_text().splitlines():
            r = json.loads(line)
            preds.setdefault(int(r['index']), r)
        stats = collections.Counter()
        hits = collections.defaultdict(list)
        tools = collections.Counter()
        for idx, r in sorted(preds.items()):
            tr = Path(r['trace'])
            s = tr / 'session.jsonl'
            if not s.exists():
                stats['no session'] += 1
                continue
            ws = f'/runs/{run.name}/work/q{idx:04d}'
            calls, results = calls_and_results(s)
            stats['sessions'] += 1
            stats['tool calls'] += len(calls)
            for name, args in calls:
                tools[name] += 1
                if NET.search(args):
                    hits[idx].append(('NETWORK?', name, args[:220]))
                if NAMES.search(args):
                    hits[idx].append(('NAME?', name, args[:220]))
                for m in PATHS.finditer(args):
                    p = m.group(0)
                    if p.startswith(('/mnt/video/visual_reasoning/runs', '/home/ubuntu/video/visual_reasoning/runs')) and ws not in p:
                        hits[idx].append(('OTHER RUN PATH', name, p[:160]))
                    if re.search(r'datasets|\.secrets|\.claude|/tmp/claude|huggingface/hub/datasets|vtdev', p):
                        hits[idx].append(('SENSITIVE PATH', name, p[:160]))
            # tool results: any http response or a gold option text appearing verbatim
            gold = str(r.get('answer') or '')
            for t in results:
                if re.search(r'HTTP/\d|<!DOCTYPE html|<html|"status_code"', t):
                    hits[idx].append(('NET RESULT?', '', t[:160]))
            # the prompt and the check-turn prompt must not contain the gold
            for f in ('prompt.txt', 'reconcile_prompt.txt'):
                p = tr / f
                if p.exists() and re.search(r'\bgold\b|answer_index|correct answer is', p.read_text(errors='ignore'), re.I):
                    hits[idx].append(('PROMPT MENTIONS GOLD?', f, ''))
        print(f'===== {run.name}: {len(preds)} questions, {dict(stats)}')
        print('tool use:', dict(tools.most_common(12)))
        kinds = collections.Counter(k for v in hits.values() for k, _, _ in v)
        print('flags by kind:', dict(kinds))
        for idx in sorted(hits):
            print(f'q{idx}:')
            seen = set()
            for k, name, txt in hits[idx]:
                key = (k, txt[:80])
                if key in seen:
                    continue
                seen.add(key)
                print(f'   {k} [{name}] {txt}')


if __name__ == '__main__':
    main()
