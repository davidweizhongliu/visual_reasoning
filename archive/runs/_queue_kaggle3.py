#!/usr/bin/env python3
"""Kaggle runs from the plan file runs/_queue_plan.json (re-read before every pick, so the plan can be edited while
this runs), LANES at a time, then the DeepSeek sealed ablations (runs/_queue_deepseek_ablations.sh).
- Key guard (as _queue_kaggle2.py): a lane waits while the proxy key is rejected and then resumes the same run.
- Runs finished with a working key are listed in runs/_queue_done.txt and skipped; resuming a run only does its
  unfinished or errored questions.
- WAIT_PIDS=a,b: lane n first waits for pid n (runs started before this queue).
  python3 runs/_queue_kaggle3.py        (tmux window queue_kaggle3)
"""
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

RUNS = Path('/mnt/video/visual_reasoning/runs')
LANES = int(os.environ.get('LANES', '2'))
WORKERS = 8
SERVERS = str(RUNS / '_vt_servers.json')
PLAN, DONE, CLAIMS = RUNS / '_queue_plan.json', RUNS / '_queue_done.txt', RUNS / '_queue_claims.txt'


def key_ok():
    import re
    import urllib.error
    import urllib.request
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
taken = set()


def running_names():
    """--name of every native.py now running (any process, not only this queue's): never start a run twice. On
    2026-11-14 a lane resumed the Gemini 3.8 Flash redo while its first process still ran; the resume cleared the work
    folders of 4 in-flight questions, which crashed."""
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    return set(re.findall(r'native\.py .*?--name (\S+)', out))


def pick():
    """Under a file lock shared by every queue process: the first plan job that is not done, not claimed by a live
    queue process, and not running. ONLY_BARE=1: bare jobs only."""
    import fcntl
    with open(RUNS / '_queue.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        done = set(DONE.read_text().split()) if DONE.exists() else set()
        claims = {}
        if CLAIMS.exists():
            for line in CLAIMS.read_text().split('\n'):
                if line.strip():
                    name, pid = line.split()
                    if os.path.exists(f'/proc/{pid}'):
                        claims[name] = pid
        busy = running_names()
        for job in json.loads(PLAN.read_text()):
            n = job['name']
            if n in done or n in claims or n in busy or n in taken:
                continue
            if os.environ.get('ONLY_BARE') == '1' and job['v5']:
                continue
            taken.add(n)
            claims[n] = str(os.getpid())
            CLAIMS.write_text(''.join(f'{k} {v}\n' for k, v in claims.items()))
            return job
    return None


def load_ok():
    """MAX_LOAD (e.g. 45): wait until the 1-minute load average is below it before starting a run."""
    m = os.environ.get('MAX_LOAD')
    return not m or os.getloadavg()[0] < float(m)


def lane(n):
    waits = [int(x) for x in os.environ.get('WAIT_PIDS', '').split(',') if x]
    if n <= len(waits):
        while os.path.exists(f'/proc/{waits[n - 1]}'):
            time.sleep(30)
    while True:
        while not load_ok():
            time.sleep(120)
        with lock:
            job = pick()
        if not job:
            return
        name = job['name']
        while True:
            wait_for_key(n)
            if job['v5'] and not Path(SERVERS).exists():
                print(f'[lane {n}] no shared vt servers ({SERVERS}): skipping {name}', flush=True)
                break
            print(f'[lane {n}] start {name} {time.strftime("%H:%M")} UTC', flush=True)
            env = dict(os.environ, AGENT=job['agent'], MODEL=job['model'], NAME=name, V5=str(job['v5']),
                       WORKERS=str(WORKERS), SERVERS=SERVERS, **job.get('env', {}))
            rc = subprocess.run([str(RUNS / '_native.sh'), *job['args']], env=env, stdout=subprocess.DEVNULL).returncode
            tail = (RUNS / f'{name}.log').read_text(errors='replace').strip().splitlines()[-1:]
            if key_ok():
                print(f'[lane {n}] done {name} rc={rc} {time.strftime("%H:%M")} UTC: {tail}', flush=True)
                with lock:
                    with open(DONE, 'a') as f:
                        f.write(name + '\n')
                break
            print(f'[lane {n}] {name} ended with the key rejected: will resume it with the next key', flush=True)


threads = [threading.Thread(target=lane, args=(n,)) for n in range(1, LANES + 1)]
for t in threads:
    t.start()
for t in threads:
    t.join()
if os.environ.get('ONLY_BARE') != '1' and os.environ.get('SKIP_DEEPSEEK') != '1':
    print(f'Kaggle part done {time.strftime("%H:%M")} UTC; DeepSeek sealed ablations next', flush=True)
    subprocess.run(['bash', str(RUNS / '_queue_deepseek_ablations.sh')])
print('queue finished', flush=True)
