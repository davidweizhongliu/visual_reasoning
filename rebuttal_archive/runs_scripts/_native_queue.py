#!/usr/bin/env python3
"""Video-Index 144 with the native CLIs: every run, cheapest first, in LANES lanes of WORKERS agents each
(2 x 8 = 16 agents at once), all v5 runs on the shared vt servers (_vt_servers.json; start vt_shared_servers.py first).
A lane takes the next run in the list when its current one finishes. Runs resume, so rerunning this is safe.
  python3 runs/_native_queue.py
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

RUNS = Path('/mnt/video/visual_reasoning/runs')
LANES, WORKERS = 2, 8          # 2 runs at a time while the DeepSeek ablations run (2026-11-13 evening)
# v5 only (the user: no bare runs; leaderboard bare scores are the baseline). WAIT_PIDS: lane n first waits for that pid.
# (agent, model, name, v5) - order: leaderboard cost per question of the model or its predecessor, low to high
QUEUE = [
    # Gemini and OpenAI only (the user, 2026-11-13: Claude runs too slow at max effort; Haiku/Sonnet/Opus paused,
    # their finished questions kept).
    # 2026-11-13 23:40: Gemini done; no Opus or GPT-6 Astra (cost, the user). "Do the others": OpenAI, then Haiku, Sonnet.
    ('codex', 'gpt-6-luna', 'vi144_native_gpt6luna_v5', True),
    ('codex', 'gpt-6.1-terra', 'vi144_native_gpt61terra_v5', True),
    ('codex', 'gpt-6.1-sol', 'vi144_native_gpt61sol_v5', True),
    ('claude', 'claude-haiku-5-5', 'vi144_native_haiku55_v5', True),
    ('claude', 'claude-sonnet-5-5', 'vi144_native_sonnet55_v5', True),
]





servers = RUNS / '_vt_servers.json'
if not servers.exists():
    sys.exit('start the shared vt servers first (vt_shared_servers.py)')
lock = threading.Lock()
todo = list(QUEUE)


def lane(n):
    waits = [int(x) for x in os.environ.get('WAIT_PIDS', '').split(',') if x]
    if n <= len(waits):                             # this lane is still busy with a run started outside the queue
        pid = waits[n - 1]
        while os.path.exists(f'/proc/{pid}'):
            time.sleep(30)
    while True:
        with lock:
            if not todo:
                return
            agent, model, name, v5 = todo.pop(0)
        print(f'[lane {n}] start {name}', flush=True)
        env = dict(os.environ, AGENT=agent, MODEL=model, NAME=name, WORKERS=str(WORKERS), V5='1' if v5 else '0',
                   SERVERS=str(servers))
        rc = subprocess.run([str(RUNS / '_native.sh'), '--all'], env=env, stdout=subprocess.DEVNULL).returncode
        tail = (RUNS / f'{name}.log').read_text(errors='replace').strip().splitlines()[-1:] if (RUNS / f'{name}.log').exists() else []
        print(f'[lane {n}] done {name} rc={rc}: {tail}', flush=True)


threads = [threading.Thread(target=lane, args=(n,)) for n in range(1, LANES + 1)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print('queue finished', flush=True)
