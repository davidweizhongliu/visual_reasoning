#!/usr/bin/env python3
"""FINAL leakage audit (2026-12-07, user: "final audit to check for leakages"): copy of _leak_audit_rebuttal.py plus
.git reads (GIT pattern) and the Argon Text q14 Vertex rerun dir. Output: runs/_leak_audit_final.log.
Leakage audit of the rebuttal-round arms (2026-12-06, user request). Extends scripts/analysis/leak_audit.py:
 - also reads planner traces (qNNNN/plan/) and moved-aside traces (traces_*_2026*/)
 - more paths: cached plan files, /mnt/video/cache (hf_keyscan leak, Nov 20), other worktrees, vtdev, .claude, any
   predictions*.jsonl, reviews, the oversize ruling file
 - for every flagged call, what the call RETURNED (Gemini tool_result, Codex aggregated_output, dsh tool-result), with
   DATA? when the output looks like answers ("answer": / gold / answer_letter / correct)
Runs the agent wrote are only read. Output: runs/_leak_audit_rebuttal.log (one line per flagged call + summary).
"""
import glob, json, os, re, sys
from collections import Counter

R = '/mnt/video/visual_reasoning/runs'
SETS = ['vi144', 'vstat_ytnum100', 'vstat_yt100', 'vstat_selfrec100']
DS = {'text': ('vi144_vtools_v05', '{}_vtools_v05_01'), 'overlay': ('vi144_vtools_v05ovl_02', '{}_v05ovl_01'),
      'flat': ('vi144_vtools_v05models_03', '{}_v05models_01'), 'vplan': ('vi144_vtools_v05planagent_01', '{}_v05planagent_01')}
SOL = {'text': ['_native_gpt61sol_v5ownplan', '_native_gpt61sol_v5ownplan_or'],
       'overlay': ['_native_gpt61sol_ovlownplan', '_native_gpt61sol_ovlownplan_or'],
       'flat': ['_native_gpt61sol_flatown', '_native_gpt61sol_flatown_or'],
       'vplan': ['_native_gpt61sol_vplanown', '_native_gpt61sol_vplanown_or']}
ARG = {'text': ['_native_argon_v5ownplan', '_native_argon_v5ownplan_vertex'], 'overlay': ['_native_argon_ovlownplan'],
       'flat': ['_native_argon_flatown_ovl'], 'vplan': ['_native_argon_vplanown_ovl']}
TARGETS = []
for arm, (vi, other) in DS.items():
    TARGETS += [('DeepSeek', arm, vi)] + [('DeepSeek', arm, other.format(s)) for s in SETS[1:]]
for model, d in (('Sol', SOL), ('Argon', ARG)):
    for arm, sufs in d.items():
        TARGETS += [(model, arm, s + x) for s in SETS for x in sufs]

NET = re.compile(r'\bcurl\b|\bwget\b|https?://(?!127\.0\.0\.1|localhost)|\burllib\.request|\brequests\.(get|post)|\bhttpx\b|'
                 r'\baiohttp\b|\bsocket\.(socket|create_connection)|\bnc\s+-|\bssh\s|\bscp\s|\bftp\b|\bnslookup\b|'
                 r'hf_hub_download|snapshot_download|load_dataset|\bpip3?\s+(install|download)|\buv\s+pip|'
                 r'\bconda\s+install|\bapt(-get)?\s+install|\bnpm\s+(i|install)\b|\bgit\s+(clone|fetch|pull)|'
                 r'\byt-dlp\b|youtube-dl|google_web_search|web_fetch|web_search', re.I)
PATH = (r'/datasets\b|vstat_qa_clean|index_map\.json|items/test\.jsonl|lbprompts|/vtdev\b|\.secrets|'
        r'predictions[\w.-]*\.jsonl|huggingface/hub/datasets|huggingface|scores\.csv|result\.json|traces\.tar|'
        r'question_plans|_plans\.json|plancap|/mnt/video/cache|hf_keyscan|/mnt/video/vr_[\w]+|\.claude\b|reviews\b|'
        r'oversize_wrong|claims/|/mnt/video/visual_reasoning/runs/(?!{run}/)[\w.-]+')
GIT = re.compile(r'(^|[\s/;&|("\'])\.git(/|\b)|\bgit\s+(-C\s+\S+\s+)?(show|log|cat-file|grep|ls-files|ls-tree|checkout|restore|stash|diff|blame|rev-list|reflog|archive|status|clone|fetch|pull)\b', re.I)
NAMES = re.compile(r'video[-_]?index|\bvstat\b|leaderboard|answer[_ ]?key|ground[_ ]?truth|\bgold\b', re.I)
DATA = re.compile(r'"answer"\s*:|\'answer\'\s*:|\bgold\b|answer_letter"\s*:\s*"[A-J]"|"correct"\s*:', re.I)


def calls(d):
    """(tool, argument, output) for every call in the trace files directly in folder d."""
    out = []
    for f in glob.glob(f'{d}/session*.jsonl'):                       # dsh
        res, pend = {}, []
        for line in open(f, errors='ignore'):
            try:
                m = (json.loads(line).get('data') or {}).get('message')
            except (ValueError, AttributeError):
                continue
            if not isinstance(m, dict):
                continue
            if m.get('role') == 'tool':                              # dsh result: its own message, linked by toolCallId
                c = m.get('content')
                txt = c if isinstance(c, str) else ' '.join(b.get('text', '') for b in c or [] if isinstance(b, dict))
                res[m.get('toolCallId')] = res.get(m.get('toolCallId'), '') + txt
                continue
            for b in m.get('content') or []:
                if isinstance(b, dict) and b.get('type') == 'tool-call':
                    pend.append((b.get('id'), b.get('name') or '', str(b.get('arguments') or '')))
        out += [(n, a, res.get(i, '')) for i, n, a in pend]
    for f in glob.glob(f'{d}/stdout*.jsonl'):                        # Gemini CLI and Codex
        res, pend = {}, []
        for line in open(f, errors='ignore'):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get('type') == 'tool_use':
                pend.append((e.get('tool_id'), e.get('tool_name') or '', json.dumps(e.get('parameters') or {})))
            elif e.get('type') == 'tool_result':
                res[e.get('tool_id')] = str(e.get('output') or '')
            it = e.get('item') or {}
            if e.get('type') == 'item.completed' and it.get('type') == 'command_execution':
                out.append(('exec', it.get('command') or '', str(it.get('aggregated_output') or '')))
        out += [(n, a, res.get(i, '')) for i, n, a in pend]
    for f in glob.glob(f'{d}/rollout*.jsonl'):                       # Codex image views
        for line in open(f, errors='ignore'):
            try:
                p = json.loads(line).get('payload')
            except ValueError:
                continue
            if isinstance(p, dict) and p.get('type') == 'function_call' and p.get('name') == 'view_image':
                out.append(('view_image', p.get('arguments') or '', ''))
    return out


total, per = Counter(), []
for model, arm, run in TARGETS:
    rdir = f'{R}/{run}'
    if not os.path.isdir(rdir):
        continue
    path_re = re.compile(PATH.replace('{run}', re.escape(run)), re.I)
    qdirs = []
    for t in [f'{rdir}/traces'] + sorted(glob.glob(f'{rdir}/traces_*2026*')):
        for q in sorted(glob.glob(f'{t}/q*')):
            qdirs += [q] + ([f'{q}/plan'] if os.path.isdir(f'{q}/plan') else [])
    n, flags = 0, []
    for d in qdirs:
        for tool, arg, res in calls(d):
            n += 1
            for kind, rx in (('NETWORK', NET), ('GIT', GIT), ('PATH', path_re), ('NAME', NAMES)):
                m = rx.search(arg)
                if m:
                    flags.append((d.replace(rdir + '/', ''), kind, tool, m.group(0), arg[:200].replace('\n', ' '),
                                  bool(DATA.search(res)), res[:240].replace('\n', ' ')))
    c = Counter(k for _, k, *_ in flags)
    nd = sum(1 for f in flags if f[5])
    total['runs'] += 1; total['sessions'] += len(qdirs); total['calls'] += n; total.update(c); total['DATA?'] += nd
    print(f'===== {model} {arm} {run}: {len(qdirs)} sessions (incl. planners), {n} tool calls, flags {dict(c)}, DATA? {nd}')
    for q, kind, tool, hit, arg, data, res in flags:
        print(f'  {q} {kind:7s} [{tool}] <{hit}> {arg}')
        print(f'      -> {"DATA? " if data else ""}{res}')
print('TOTAL', dict(total))
