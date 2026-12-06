#!/usr/bin/env python3
"""Tool-menu ablation in overlay mode, sealed agent side: every flat command (sam3, siglip, moge, ..., frames, sweep,
zoom) is sent to the vt server with sealed=True; the server runs the model or tool, draws its result on frames and
charts (vtools/observe_flat.py) and writes the images into ./vt_out/. This client uses the Python standard library
only: the agent's sandbox has no vtools code and no model environment, so the models are reachable only through these
commands (as v5's agents reach them only through vt). Mirrors vtools.cli._forward (waiting, STILL RUNNING, restarts).
  flatclient.py <command> [args...]
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

WAIT_S = float(os.environ.get('VT_WAIT_S', 45))
RESTART_WAIT_S = 240
HELP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'HELP.txt')


def main(argv):
    name, args = argv[0], argv[1:]
    if '-h' in args or '--help' in args or name in ('-h', '--help', 'help'):
        print(open(HELP).read())
        return 0
    server = os.environ.get('VT_SERVER')
    if not server:
        print(f'{name}: no model server is available (VT_SERVER is not set)', file=sys.stderr)
        return 2
    body = json.dumps(dict(argv=['vm', name] + args, cwd=os.getcwd(), vt_out=os.environ.get('VT_OUT'),
                           wait=WAIT_S, sealed=True)).encode()
    req = urllib.request.Request(server.rstrip('/') + '/run', data=body, headers={'Content-Type': 'application/json'})
    deadline, res = time.time() + RESTART_WAIT_S, None
    while res is None:
        try:
            with urllib.request.urlopen(req, timeout=WAIT_S + 30) as r:
                res = json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 503 and time.time() < deadline:      # the server is restarting: wait for the fresh one
                time.sleep(5)
                continue
            try:
                msg = json.load(e).get('error')
            except Exception:
                msg = str(e)
            print(f'{name}: {msg}', file=sys.stderr)
            return 2
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if time.time() < deadline:
                time.sleep(5)
                continue
            print(f'{name}: model server unreachable for {RESTART_WAIT_S} s', file=sys.stderr)
            return 2
    if not res.get('done'):
        print(json.dumps(dict(status='STILL RUNNING', running_s=res.get('running_s'),
                              next_step='Run exactly the same command again now: it waits for this result and '
                                        'returns it (do not answer before reading it).'), indent=1))
        return 3
    sys.stdout.write(res['stdout'])
    sys.stderr.write(res['stderr'])
    return res['code']


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
