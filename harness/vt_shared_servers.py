#!/usr/bin/env python3
"""One supervised vt GPU server per GPU, shared by every native.py run (run_eval.start_vt_servers, unchanged).
Writes {gpu: url} to SERVERS_JSON and serves until killed; native.py --servers SERVERS_JSON uses them.

  python vt_shared_servers.py /mnt/video/visual_reasoning/runs/_vt_servers.json
"""
import json
import signal
import sys
import threading
from pathlib import Path

import run_eval as rv

out = Path(sys.argv[1]).resolve()
root = rv.DEFAULT_RUNS.resolve()            # every run's work/ folder is under runs/: the servers may read there
logs = root / '_vt_servers'
logs.mkdir(exist_ok=True)
servers = rv.start_vt_servers(rv.visible_gpus(), root, logs)
out.write_text(json.dumps({g: url for g, (url, _) in servers.items()}))
print(f'shared vt servers: {out.read_text()}', flush=True)
stop = threading.Event()
signal.signal(signal.SIGTERM, lambda *a: stop.set())
signal.signal(signal.SIGINT, lambda *a: stop.set())
stop.wait()
for _, proc in servers.values():
    proc.terminate()
out.unlink(missing_ok=True)
