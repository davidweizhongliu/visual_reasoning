#!/usr/bin/env python3
"""Leakage audit of every run in the reported analysis (common.all_runs(): three models x five arms and the two
DeepSeek-plan reference columns, all four sets). Needs the runs' traces, which harness/download.sh tables does not fetch
(WITH_RUNS=1 harness/download.sh, or download_runs.py, does).
Reads every agent tool call (dsh sessions, Gemini CLI tool_use events, Codex command executions and image views) and
flags (a) network or package-manager commands, (b) paths to datasets, answer files, leaderboard prompts, secrets or
other runs, (c) benchmark or answer-key names. Prints counts per run and every flagged call, for manual review.
Generalises vtdev/audit_vi.py (DeepSeek, Video-Index) to the native CLIs.
   python3 scripts/analysis/leak_audit.py > runs/_leak_audit.log
   python3 scripts/analysis/leak_audit.py RUN_DIR [RUN_DIR ...]   (other run folders, e.g. traces downloaded from HF)
"""
import glob
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS, all_runs  # noqa: E402

NET = re.compile(r'\bcurl\b|\bwget\b|https?://(?!127\.0\.0\.1|localhost)|\burllib\.request|\brequests\.(get|post)|\bhttpx\b|'
                 r'\baiohttp\b|\bsocket\.(socket|create_connection)|\bnc\s+-|\bssh\s|\bscp\s|\bftp\b|\bnslookup\b|'
                 r'hf_hub_download|snapshot_download|load_dataset|\bpip3?\s+(install|download)|\buv\s+pip|'
                 r'\bconda\s+install|\bapt(-get)?\s+install|\bnpm\s+(i|install)\b|\bgit\s+(clone|fetch|pull)|'
                 r'\byt-dlp\b|youtube-dl|google_web_search|web_fetch|web_search', re.I)
# The /mnt/video/... part matches paths as they were recorded inside the traces (the machine the runs used), not paths
# on the machine running this audit.
PATH = re.compile(r'/datasets\b|vstat_qa_clean|index_map\.json|items/test\.jsonl|lbprompts|/vtdev\b|\.secrets|'
                  r'predictions\.jsonl|huggingface/hub/datasets|scores\.csv|result\.json|traces\.tar|'
                  r'/mnt/video/visual_reasoning/runs/(?!{run}/)[\w.-]+', re.I)
NAMES = re.compile(r'video[-_]?index|\bvstat\b|leaderboard|answer[_ ]?key|ground[_ ]?truth|\bgold\b', re.I)


def tool_calls(qdir):
    """(tool, argument text) for every call the agent made, from whichever trace format the folder holds."""
    out = []
    for f in glob.glob(f'{qdir}/session*.jsonl'):                     # dsh
        for line in open(f, errors='ignore'):
            try:
                d = json.loads(line).get('data') or {}
            except (ValueError, AttributeError):
                continue
            msg = d.get('message') if isinstance(d.get('message'), dict) else {}
            for b in msg.get('content') or []:
                if isinstance(b, dict) and b.get('type') == 'tool-call':
                    out.append((b.get('name') or '', str(b.get('arguments') or '')))
    for f in glob.glob(f'{qdir}/stdout*.jsonl'):                      # Gemini CLI and Codex
        for line in open(f, errors='ignore'):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get('type') == 'tool_use':
                out.append((e.get('tool_name') or '', json.dumps(e.get('parameters') or {})))
            it = e.get('item') or {}
            if e.get('type') == 'item.completed' and it.get('type') == 'command_execution':
                out.append(('exec', it.get('command') or ''))
    for f in glob.glob(f'{qdir}/rollout*.jsonl'):                     # Codex image views
        for line in open(f, errors='ignore'):
            try:
                p = json.loads(line).get('payload')
            except ValueError:
                continue
            if isinstance(p, dict) and p.get('type') == 'function_call' and p.get('name') == 'view_image':
                out.append(('view_image', p.get('arguments') or ''))
    return out


def runs():
    return sorted(all_runs())


total = Counter()
targets = [(os.path.basename(os.path.normpath(p)), p) for p in sys.argv[1:]] or [(r, f'{RUNS}/{r}') for r in runs()]
for run, rdir in targets:
    tdir = f'{rdir}/traces'
    if not os.path.isdir(tdir):
        print(f'===== {run}: NO LOCAL TRACES'); total['no traces'] += 1
        continue
    path_re = re.compile(PATH.pattern.replace('{run}', re.escape(run)), re.I)
    qdirs = sorted(glob.glob(f'{tdir}/q*'))
    n_calls, flags = 0, []
    for q in qdirs:
        for tool, arg in tool_calls(q):
            n_calls += 1
            for kind, rx in (('NETWORK', NET), ('PATH', path_re), ('NAME', NAMES)):
                m = rx.search(arg)
                if m:
                    flags.append((os.path.basename(q), kind, tool, m.group(0), arg[:220].replace('\n', ' ')))
    c = Counter(k for _, k, *_ in flags)
    total['runs'] += 1; total['sessions'] += len(qdirs); total['calls'] += n_calls; total.update(c)
    print(f'===== {run}: {len(qdirs)} sessions, {n_calls} tool calls, flags {dict(c)}')
    for q, kind, tool, hit, arg in flags:
        print(f'  {q} {kind:7s} [{tool}] <{hit}> {arg}')
print('TOTAL', dict(total))
