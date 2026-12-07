#!/usr/bin/env python3
"""2026-12-07 (user: "Yes please"): keep Argon at <= 30 agents on glass-flux while the video plan winds down.
Every 60 s: active = claimed-by-a-live-PID questions without a final row, over all Argon vplan + flat runs.
When no video-plan question is left unclaimed and 30 - active >= 5, start one more flat instance (5 agents, own vt
server on GPU k, relay :47902 AIMD) via _argon_flat_fill_one.sh; at most 4 (flat = 10 + 20 = 30). Scheduling only."""
import glob, json, os, subprocess, time
R = '/mnt/video/visual_reasoning/runs/'
CAP, STEP, MAXN = 48, 5, 4   # 2026-12-07 02:35: 48 = glass-flux 30 + old projects 9+9 (_argon_flat_old.sh, _argon_flat_oldb.sh)

def alive(pid):
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True

def state(pat):
    unclaimed = active = 0
    for d in glob.glob(R + pat):
        picked = set(json.load(open(d + '/run.json'))['picked'])
        rows = [json.loads(l) for l in open(d + '/predictions.jsonl') if l.strip()] if os.path.exists(d + '/predictions.jsonl') else []
        fin = {r['index'] for r in rows if (not r.get('error') and r.get('prediction')) or 'input token count exceeds' in str(r.get('error'))}
        for i in picked - fin:
            c = f'{d}/claims/q{i:04d}'
            try: pid = int(open(c).read() or 0)
            except (OSError, ValueError): pid = 0
            if pid and alive(pid): active += 1
            else: unclaimed += 1
    return unclaimed, active

def log(m):
    print(time.strftime('[flatfill %H:%M:%S UTC] ', time.gmtime()) + m, flush=True)

n = 0
while n < MAXN:
    vu, va = state('*_native_argon_vplanown_ovl')
    fu, fa = state('*_native_argon_flatown_ovl')
    if vu == 0 and CAP - (va + fa) >= STEP and fu > 0:
        log(f'vplan unclaimed 0, active {va + fa} -> start flat instance {n} (5 agents, GPU {n})')
        subprocess.Popen(['tmux', 'new-session', '-d', '-s', f'argonflatfill{n}',
                          f'bash {R}_argon_flat_fill_one.sh {n} 2>&1 | tee -a {R}_argon_flat_fill{n}.log; exec bash'])
        n += 1
        time.sleep(300)          # let it claim its questions before counting again
        continue
    if fu == 0:
        log('no flat question left unclaimed: stop'); break
    time.sleep(60)
log(f'done: started {n} flat instances')
