#!/usr/bin/env python3
"""Kaggle runs in the user's order (2026-11-14), LANES at a time, then the DeepSeek sealed ablations.
Key guard: before a run starts, and after it ends, the proxy key is tested with a 1-token request. While the key is
rejected the lane waits (a new key in ~/.secrets/kaggle.env is picked up automatically) and then RESUMES the same run,
so an expiry never burns through the queue as error rows again (it did on 2026-11-14 17:50).
  python3 runs/_queue_kaggle2.py        (tmux window queue_kaggle2)
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

RUNS = Path('/mnt/video/visual_reasoning/runs')
LANES, WORKERS = 2, 8
SERVERS = str(RUNS / '_vt_servers.json')
# (agent, model, name, v5, extra args)
QUEUE = [
    # 2026-11-14: redo the questions that hit the broken faster-whisper (PyAV 19) in the agent env (the user)
    ('gemini', 'gemini-3.8-flash', 'vi144_native_gem38flash_v5', 1, ['--index', '10', '--index', '12', '--index', '17', '--index', '20', '--index', '21', '--index', '22', '--index', '23', '--index', '27', '--index', '28', '--index', '29', '--index', '30', '--index', '31', '--index', '32', '--index', '70', '--index', '71', '--index', '83', '--index', '86', '--index', '87', '--index', '88', '--index', '89', '--index', '90', '--index', '91', '--index', '96', '--index', '97', '--index', '98', '--index', '100', '--index', '102', '--index', '103', '--index', '104', '--index', '105', '--index', '106', '--index', '108', '--index', '126', '--index', '133', '--index', '134', '--index', '136', '--index', '137', '--index', '138', '--index', '139', '--index', '141', '--index', '142', '--index', '143', '--index', '144']),
    ('gemini', 'gemini-4-hydrogen', 'vi144_native_hydrogen_bare064', 0, ['--index', '12', '--index', '14', '--index', '15', '--index', '16', '--index', '17', '--index', '19', '--index', '20', '--index', '21', '--index', '22', '--index', '24', '--index', '25', '--index', '26', '--index', '27', '--index', '28', '--index', '29', '--index', '30', '--index', '31', '--index', '32', '--index', '51', '--index', '70', '--index', '71', '--index', '73', '--index', '74', '--index', '83', '--index', '88', '--index', '89', '--index', '90', '--index', '91', '--index', '96', '--index', '97', '--index', '98', '--index', '100', '--index', '101', '--index', '102', '--index', '103', '--index', '104', '--index', '105', '--index', '108', '--index', '133', '--index', '134', '--index', '135', '--index', '136', '--index', '137', '--index', '138', '--index', '139', '--index', '141', '--index', '142', '--index', '143'], {'NUDGE': '1', 'NATIVE_GEMINI_CLI': '064'}),
    ('gemini', 'gemini-3.6-flash', 'vi144_native_gem36flash_v5', 1, ['--all']),
    ('codex', 'gpt-6.1-sol', 'vstat_ytnum100_native_gpt61sol_bare', 0, ['--bench', 'vstat', '--sample', 'vstat_youtube_numeric100']),
    ('codex', 'gpt-6.1-sol', 'vstat_yt100_native_gpt61sol_bare', 0, ['--bench', 'vstat', '--sample', 'vstat_youtube100']),
    ('gemini', 'gemini-4-argon', 'vstat_ytnum100_native_argon_bare', 0, ['--bench', 'vstat', '--sample', 'vstat_youtube_numeric100']),
    ('gemini', 'gemini-4-argon', 'vstat_yt100_native_argon_bare', 0, ['--bench', 'vstat', '--sample', 'vstat_youtube100']),
    ('codex', 'gpt-6.1-sol', 'vstat_ytnum100_native_gpt61sol_v5', 1, ['--bench', 'vstat', '--sample', 'vstat_youtube_numeric100']),
    ('codex', 'gpt-6.1-sol', 'vstat_yt100_native_gpt61sol_v5', 1, ['--bench', 'vstat', '--sample', 'vstat_youtube100']),
    ('gemini', 'gemini-4-argon', 'vstat_ytnum100_native_argon_v5', 1, ['--bench', 'vstat', '--sample', 'vstat_youtube_numeric100']),
    ('gemini', 'gemini-4-argon', 'vstat_yt100_native_argon_v5', 1, ['--bench', 'vstat', '--sample', 'vstat_youtube100']),
]


def key_ok():
    s = (Path.home() / '.secrets' / 'kaggle.env').read_text()
    key = re.search(r"MODEL_PROXY_API_KEY='([^']+)'", s).group(1)
    body = json.dumps({'model': 'claude-haiku-5-5', 'max_tokens': 1, 'messages': [{'role': 'user', 'content': 'hi'}]})
    req = urllib.request.Request('https://mp-staging.kaggle.net/models/anthropic/v1/messages', data=body.encode(),
                                 headers={'Authorization': 'Bearer ' + key, 'x-api-key': key,
                                          'anthropic-version': '2023-06-01', 'content-type': 'application/json'})
    for _ in range(3):
        try:
            return urllib.request.urlopen(req, timeout=60).status == 200
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                return False
        except Exception:
            pass
        time.sleep(20)
    return False


def wait_for_key(lane):
    if key_ok():
        return
    print(f'[lane {lane}] key rejected {time.strftime("%H:%M")} UTC: waiting for a new key', flush=True)
    while not key_ok():
        time.sleep(300)
    print(f'[lane {lane}] key accepted again {time.strftime("%H:%M")} UTC', flush=True)


lock = threading.Lock()
todo = list(QUEUE)


def lane(n):
    while True:
        with lock:
            if not todo:
                return
            agent, model, name, v5, extra, *more = todo.pop(0)
            extra_env = more[0] if more else {}
        while True:
            wait_for_key(n)
            if v5 and not Path(SERVERS).exists():
                print(f'[lane {n}] no shared vt servers ({SERVERS}): skipping {name}', flush=True)
                break
            print(f'[lane {n}] start {name} {time.strftime("%H:%M")} UTC', flush=True)
            env = dict(os.environ, AGENT=agent, MODEL=model, NAME=name, V5=str(v5), WORKERS=str(WORKERS), SERVERS=SERVERS, **extra_env)
            rc = subprocess.run([str(RUNS / '_native.sh'), *extra], env=env, stdout=subprocess.DEVNULL).returncode
            tail = (RUNS / f'{name}.log').read_text(errors='replace').strip().splitlines()[-1:]
            if key_ok():
                print(f'[lane {n}] done {name} rc={rc} {time.strftime("%H:%M")} UTC: {tail}', flush=True)
                break
            print(f'[lane {n}] {name} ended with the key rejected: will resume it with the next key', flush=True)


threads = [threading.Thread(target=lane, args=(n,)) for n in range(1, LANES + 1)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(f'Kaggle part done {time.strftime("%H:%M")} UTC; DeepSeek sealed ablations next', flush=True)
subprocess.run(['bash', str(RUNS / '_queue_deepseek_ablations.sh')])
print('queue finished', flush=True)
