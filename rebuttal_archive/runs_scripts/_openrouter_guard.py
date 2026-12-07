#!/usr/bin/env python3
"""Spend guard for the OpenRouter rebuttal runs (2026-11-25; the user has $142.99 of credit). Every 2 minutes it reads
the key's own usage total from OpenRouter, logs the spend since start and prints ALERT at $100, $125 and $140 (no stop: the user, 2026-11-25 17:00,
"keep spending until it is done"; requests fail once the credit runs out and are retried after a top-up).
   python3 runs/_openrouter_guard.py        (tmux window "orguard"; log runs/_openrouter_spend.log)"""
import json, os, re, signal, subprocess, time, urllib.request
KEY = re.search(r"OPENROUTER_API_KEY=['\"]?([^'\"\s]+)", open(os.path.expanduser('~/.secrets/openrouter.env')).read()).group(1)
def usage():
    req = urllib.request.Request('https://openrouter.ai/api/v1/key', headers={'Authorization': 'Bearer ' + KEY})
    return float(json.load(urllib.request.urlopen(req, timeout=30))['data']['usage'])
def codex_runs():
    out = []
    for line in subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True).stdout.splitlines():
        pid, _, args = line.strip().partition(' '); a = args.split()
        if len(a) >= 2 and a[0].endswith('.venv/bin/python') and a[1] == 'native.py' and '--agent' in a and a[a.index('--agent') + 1] == 'codex':
            out.append(int(pid))
    return out
start = float(os.environ.get('OR_START') or usage()); alerts = set()
print(time.strftime('%H:%M'), f'start: key usage ${start:.2f}', flush=True)
while True:
    try:
        spent = usage() - start
    except Exception as e:
        print(time.strftime('%H:%M'), 'usage check failed:', type(e).__name__, flush=True); time.sleep(120); continue
    print(time.strftime('%H:%M'), f'spent ${spent:.2f}', flush=True)
    for t in (100, 125, 140):
        if spent >= t and t not in alerts:
            alerts.add(t); print(time.strftime('%H:%M'), f'ALERT spent crossed ${t}: ${spent:.2f}', flush=True)
    time.sleep(120)
