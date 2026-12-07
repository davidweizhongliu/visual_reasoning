"""Rerun errored questions of finished queue runs, soon after each run finishes (2026-11-15).

Every few minutes: for each job in _queue_plan.json that the queue has marked done, is not running, and still has
errored questions, rerun it by name with the queue's own settings (agent, model, CLI version, flags). A rerun skips
finished questions and retries only the errored ones. At most REDO_PARALLEL reruns at a time, and at most
REDO_ATTEMPTS per run (a question that keeps failing is left for a later look). Pauses while the Kaggle key is rejected.
    python3 _redo_errors.py        (tmux window redo_errors)
"""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

RUNS = Path(__file__).resolve().parent
PLAN, DONE = RUNS / '_queue_plan.json', RUNS / '_queue_done.txt'
SERVERS = str(RUNS / '_vt_servers.json')
PARALLEL = int(os.environ.get('REDO_PARALLEL', '2'))
ATTEMPTS = int(os.environ.get('REDO_ATTEMPTS', '2'))
WORKERS = os.environ.get('REDO_WORKERS', '4')
LOG = RUNS / '_redo_errors_attempts.json'

# key_ok and running_names copied from _queue_kaggle3.py (importing that file would start a queue)
import re  # noqa: E402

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



def running_names():
    """--name of every native.py now running (any process, not only this queue's): never start a run twice. On
    2026-11-14 a lane resumed the Gemini 3.8 Flash redo while its first process still ran; the resume cleared the work
    folders of 4 in-flight questions, which crashed."""
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    return set(re.findall(r'native\.py .*?--name (\S+)', out))





def errored(name):
    p = RUNS / name / 'predictions.jsonl'
    if not p.exists():
        return []
    rows = {}
    for line in p.read_text().splitlines():
        x = json.loads(line)
        i = x['index']
        if i not in rows or (rows[i].get('error') and not x.get('error')):
            rows[i] = x
    return sorted(i for i, x in rows.items() if x.get('error'))


attempts = json.loads(LOG.read_text()) if LOG.exists() else {}
active = {}
lock = threading.Lock()


def rerun(job, errs):
    name = job['name']
    print(f'redo {name}: {len(errs)} errored {errs[:12]} {time.strftime("%H:%M")} UTC', flush=True)
    env = dict(os.environ, AGENT=job['agent'], MODEL=job['model'], NAME=name, V5=str(job['v5']), WORKERS=WORKERS,
               SERVERS=SERVERS, **job.get('env', {}))
    subprocess.run([str(RUNS / '_native.sh'), *job['args']], env=env, stdout=subprocess.DEVNULL)
    left = errored(name)
    print(f'redo {name} done: {len(errs) - len(left)} fixed, {len(left)} still errored {left[:12]} '
          f'{time.strftime("%H:%M")} UTC', flush=True)
    with lock:
        active.pop(name, None)


while True:
    if not key_ok():
        time.sleep(300)
        continue
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    busy = running_names()
    for job in json.loads(PLAN.read_text()):
        name = job['name']
        with lock:
            if len(active) >= PARALLEL:
                break
            if name not in done or name in busy or name in active or attempts.get(name, 0) >= ATTEMPTS:
                continue
        errs = errored(name)
        if not errs:
            continue
        with lock:
            attempts[name] = attempts.get(name, 0) + 1
            LOG.write_text(json.dumps(attempts, indent=1))
            active[name] = threading.Thread(target=rerun, args=(job, errs), daemon=True)
            active[name].start()
    time.sleep(180)
