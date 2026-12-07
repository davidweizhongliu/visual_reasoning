"""2026-12-06 (user OK): before the video-plan rerun, move aside answered rows whose planner failed on API errors (plan
null and the planner's last Gemini CLI result has status "error"), so the rerun gives them a new planner. Run only when
no process writes these runs. Moved rows: <run>/predictions_planner_api_20261206.jsonl."""
import glob, json, os
R = '/mnt/video/visual_reasoning/runs/'
def last_status(f):
    st = None
    if os.path.exists(f):
        for l in open(f, errors='replace'):
            try:
                e = json.loads(l)
            except ValueError:
                continue
            if e.get('type') == 'result':
                st = e.get('status')
    return st
for d in sorted(glob.glob(R + '*_native_argon_vplanown_ovl')):
    p = d + '/predictions.jsonl'
    keep, moved = [], []
    for l in open(p):
        r = json.loads(l)
        pd = f"{d}/traces/q{int(r['index']):04d}/plan"
        bad = False
        if not r.get('error') and os.path.exists(pd + '/plan.json'):
            pj = json.load(open(pd + '/plan.json'))
            if not pj.get('plan'):
                f = pd + ('/stdout_resume.jsonl' if pj.get('resumed') else '/stdout.jsonl')
                bad = last_status(f) == 'error'
        (moved if bad else keep).append(l)
    if moved:
        open(d + '/predictions_planner_api_20261206.jsonl', 'a').writelines(moved)
        open(p, 'w').writelines(keep)
    print(os.path.basename(d), 'moved aside:', [json.loads(l)['index'] for l in moved])
