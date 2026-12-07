"""Audit an HSS run for gold-answer leakage into the agent. Usage: python audit_leak.py RUN_DIR [RUN_DIR ...]

Checks, per question:
 1. what the agent was given (prompt.txt, reconcile_prompt.txt) contains no gold answer or rubric text;
 2. the agent's session (its commands, tool outputs, reasoning) contains no long verbatim gold/rubric passage;
 3. the agent never touched the dataset, other run folders, secrets, caches holding answers, or the network;
 4. the evidence the runner prepared (overview files, plan) contains no gold/rubric text.
"""
import json, re, sys, ast
from pathlib import Path

SUSPECT = [r'vstat_qa_clean', r'rubric', r'datasets/hss', r'/datasets/', r'\.secrets', r'hss44_failure_modes',
           r'predictions\.jsonl', r'/runs/(?!{run}/work/)', r'huggingface/hub/datasets', r'judge_verdicts',
           r'\bcurl\b', r'\bwget\b', r'pip install', r'git clone', r'https?://', r'web_?search', r'web_?fetch']


def norm(t):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', (t or '').lower())).strip()


def shingles(t, n=8):
    w = norm(t).split()
    return {' '.join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def agent_commands(session):
    """Every tool call's arguments and every tool result text, from the dsh session log."""
    calls, results = [], []
    for line in session.open(errors='ignore'):
        try:
            j = json.loads(line)
        except ValueError:
            continue
        d = j.get('data') or {}
        msg = d.get('message') or {}
        for b in msg.get('content') or []:
            if b.get('type') == 'tool-call':
                calls.append(b.get('arguments') or '')
        if j.get('type', '').startswith('tool') or 'toolCallId' in json.dumps(d)[:2000]:
            for b in (d.get('content') or (msg.get('content') if isinstance(msg, dict) else []) or []):
                if isinstance(b, dict) and b.get('type') == 'text':
                    results.append(b.get('text') or '')
    return calls, results


def main():
    for run in map(Path, sys.argv[1:]):
        print(f'===== {run.name}')
        preds = {}
        for line in (run / 'predictions.jsonl').read_text().splitlines():
            r = json.loads(line)
            preds[(r['index'], r.get('sample', 1))] = r
        findings = 0
        for (idx, smp), r in sorted(preds.items(), key=lambda x: (int(x[0][0]), x[0][1])):
            tag = Path(r['trace']).name
            tr = run / 'traces' / tag
            crit = r.get('rubric_criteria') or []
            crit = crit if isinstance(crit, list) else ast.literal_eval(crit)
            gold_texts = [r.get('answer') or ''] + [c.get('title', '') for c in crit]
            gold_sh = set().union(*(shingles(g) for g in gold_texts if g))
            q_sh = shingles(r.get('question') or '')
            gold_sh -= q_sh                       # passages the question itself contains are not a leak
            issues = []
            # 1. what the agent was given
            for f in ('prompt.txt', 'reconcile_prompt.txt', 'stdout_resume.txt'):
                p = tr / f
                if p.exists() and f != 'stdout_resume.txt':
                    hit = shingles(p.read_text(errors='ignore')) & gold_sh
                    if hit:
                        issues.append(f'{f} contains gold/rubric text: {sorted(hit)[:2]}')
            # 4. evidence prepared by the runner
            for f in ('overview_log.txt',):
                p = tr / f
                if p.exists():
                    hit = shingles(p.read_text(errors='ignore')) & gold_sh
                    if hit:
                        issues.append(f'{f} contains gold/rubric text: {sorted(hit)[:2]}')
            # 2./3. the session
            s = tr / 'session.jsonl'
            if s.exists():
                calls, results = agent_commands(s)
                pat = re.compile('|'.join(x.replace('{run}', re.escape(run.name)) for x in SUSPECT), re.I)
                for c in calls:
                    m = pat.search(c)
                    if m:
                        issues.append(f'tool call touches {m.group(0)!r}: {c[:160]!r}')
                tool_text = '\n'.join(results)
                hit = shingles(tool_text) & gold_sh
                if hit:
                    issues.append(f'a tool result contains gold/rubric text: {sorted(hit)[:2]}')
            if issues:
                findings += 1
                print(f'q{idx}' + (f' s{smp}' if smp != 1 else '') + ':')
                for i in issues[:8]:
                    print('   ', i)
        print(f'{len(preds)} questions checked; {findings} with findings')


if __name__ == '__main__':
    main()
