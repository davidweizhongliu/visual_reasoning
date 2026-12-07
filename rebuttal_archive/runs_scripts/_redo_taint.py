#!/usr/bin/env python3
"""Redo every question that hit Gemini CLI 0.64's taint-check denial ("Tool execution denied by policy"), after the
CLI patch (the user, 2026-11-15). Waits for the runs still going (WAIT_PIDS), then for each run below: finds the
questions whose traces contain a denial, archives their rows and traces in <run>/_taint_20261115/, and reruns them,
two runs at a time, with the run's own settings.   python3 runs/_redo_taint.py   (tmux window redo_taint)"""
import glob
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

R = Path('/mnt/video/visual_reasoning/runs')
SERVERS = str(R / '_vt_servers.json')
RUNS = [  # name, model, v5, extra env (finished runs first; 3.6 Flash waits for its own run)
    ('vi144_native_hydrogen_v5', 'gemini-4-hydrogen', 1, {'NUDGE': '1', 'NATIVE_GEMINI_CLI': '064'}),
    ('vi144_native_gem38flash_v5', 'gemini-3.8-flash', 1, {}),
    ('vi144_native_gem36flash_v5', 'gemini-3.6-flash', 1, {}),
    ('vi144_native_hydrogen_bare064', 'gemini-4-hydrogen', 0, {'NUDGE': '1', 'NATIVE_GEMINI_CLI': '064'}),
]



def running(name):
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    return any(f'--name {name} ' in l + ' ' and 'native.py' in l for l in out.splitlines())


def prepare(run):
    affected = sorted(int(os.path.basename(d)[1:]) for d in glob.glob(str(R / run / 'traces' / 'q*'))
                      if any('denied by policy' in open(f, errors='ignore').read()
                             for f in glob.glob(d + '/stderr*.txt') + glob.glob(d + '/stdout*.jsonl')))
    arch = R / run / '_taint_20261115'
    (arch / 'traces').mkdir(parents=True, exist_ok=True)
    p = R / run / 'predictions.jsonl'
    shutil.copy2(p, arch / 'predictions.before_redo.jsonl')
    rows = [json.loads(line) for line in open(p)]
    with open(p, 'w') as f:
        for r in rows:
            if r['index'] not in affected:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    for i in affected:
        t = R / run / 'traces' / f'q{i:04d}'
        if t.exists():
            shutil.move(str(t), str(arch / 'traces' / f'q{i:04d}'))
    json.dump(affected, open(arch / 'redo_indices.json', 'w'))
    print(f'{run}: {len(affected)} questions to redo {affected}', flush=True)
    return affected


jobs = list(RUNS)                     # each job is prepared when its own run is no longer running
lock = threading.Lock()


def lane(n):
    while True:
        with lock:
            if not jobs:
                return
            name, model, v5, extra = jobs.pop(0)
        while running(name):                 # e.g. Gemini 3.6 Flash v5 still finishing: wait for it, not for the others
            time.sleep(60)
        idx = prepare(name)
        if not idx:
            continue
        print(f'[lane {n}] start {name} ({len(idx)} questions) {time.strftime("%H:%M UTC")}', flush=True)
        env = dict(os.environ, AGENT='gemini', MODEL=model, NAME=name, V5=str(v5), WORKERS='8', SERVERS=SERVERS, **extra)
        subprocess.run([str(R / '_native.sh'), *[a for i in idx for a in ('--index', str(i))]], env=env,
                       stdout=subprocess.DEVNULL)
        print(f'[lane {n}] done {name} {time.strftime("%H:%M UTC")}: '
              f'{(R / f"{name}.log").read_text(errors="replace").strip().splitlines()[-1]}', flush=True)


threads = [threading.Thread(target=lane, args=(k,)) for k in (1, 2)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print('all taint redos finished', time.strftime('%H:%M UTC'), flush=True)
