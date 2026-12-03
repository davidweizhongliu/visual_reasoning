#!/usr/bin/env python3
"""Stop the native-CLI queue and runs when the Kaggle proxy key expires, so the queue does not race through every
remaining question as errors. Every 5 minutes sends a one-token request (the model list keeps answering 200 after the token expires: missed the
2026-11-13 expiry at ~05:45 UTC); acts after 2 rejections in a row.
Finished questions are kept; errored or unfinished ones are redone when a run resumes with a new key.
  python3 runs/_proxy_watch.py   (tmux window "proxywatch")"""
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request

URL = 'https://mp-staging.kaggle.net/models/anthropic/v1/messages'
KEY = next(l.split('=', 1)[1].strip().strip("'\"") for l in open(os.path.expanduser('~/.secrets/kaggle.env'))
           if 'MODEL_PROXY_API_KEY=' in l)


def status():
    body = json.dumps({'model': 'claude-haiku-5-5', 'max_tokens': 1, 'messages': [{'role': 'user', 'content': 'hi'}]})
    req = urllib.request.Request(URL, data=body.encode(), headers={'Authorization': 'Bearer ' + KEY,
                                 'content-type': 'application/json', 'anthropic-version': '2023-06-01'})
    try:
        return urllib.request.urlopen(req, timeout=30).status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None                                  # network trouble: not a rejection


def targets():
    """(pid, label) of the queue process and every native.py run, matched on exact argv, never on Claude's shell."""
    out = []
    for line in subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True).stdout.splitlines():
        pid, _, args = line.strip().partition(' ')
        argv = args.split()
        if len(argv) >= 2 and argv[0] == 'python3' and argv[1].endswith('runs/_native_queue.py'):
            out.append((int(pid), 'queue'))
        elif len(argv) >= 2 and argv[0].endswith('.venv/bin/python') and argv[1] == 'native.py':
            out.append((int(pid), ' '.join(argv[2:8])))
    return sorted(out, key=lambda t: t[1] != 'queue')   # the queue first, so it cannot start a new run


bad = 0
while True:
    code = status()
    bad = bad + 1 if code in (401, 403) else 0
    print(time.strftime('%H:%M:%S'), 'proxy', code, f'(rejections in a row: {bad})', flush=True)
    if bad >= 2:
        for pid, label in targets():
            print(f'  stopping {pid}: {label}', flush=True)
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            time.sleep(2)
        print('stopped: refresh ~/.secrets/kaggle.env, then restart the queue (runs resume)', flush=True)
        break
    time.sleep(300)
