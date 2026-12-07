import json, glob, os
R = '/mnt/video/visual_reasoning/runs/'; RUL = '/mnt/video/vtdev/notes/oversize_wrong.json'
rul = json.load(open(RUL))
def last_result(trace):
    so, sr = trace + '/stdout.jsonl', trace + '/stdout_resume.jsonl'
    fs = [so] if os.path.exists(so) else []
    if os.path.exists(sr) and (not fs or os.path.getmtime(sr) >= os.path.getmtime(so)):
        fs.append(sr)                       # the resume of the latest attempt only (an older one is stale)
    res = [json.loads(l) for f in fs for l in open(f, errors='replace') if '"type":"result"' in l]
    return res[-1] if res else None
for f in sorted(glob.glob(R + '*_native_argon_vplanown_ovl/predictions.jsonl')):
    run = f.split('/')[-2]; rows = [json.loads(l) for l in open(f) if l.strip()]
    answered = {r['index'] for r in rows if not r.get('error') and r.get('prediction')}
    final = {r['index'] for r in rows if r.get('error') and 'input token count exceeds' in str(r['error'])}
    last = {}
    for r in rows:
        if r.get('prediction') is None and not r.get('error'): last[r['index']] = r
    add = []
    for i, r in sorted(last.items()):
        if i in answered or i in final: continue
        e = last_result(r['trace'])
        msg = str(((e or {}).get('error') or {}).get('message', ''))
        if e and e.get('status') == 'error' and 'input token count exceeds' in msg:
            add.append(i)
            row = dict(r, error='oversize: input token count exceeds the limit (classified from the trace after the run)',
                       correct=None, prediction=None, first_answer=None, answer_line_found=False)
            with open(f, 'a') as fh: fh.write(json.dumps(row, ensure_ascii=False) + '\n')
        else:
            print(f'  {run} q{i}: no answer, not overflow (status {e and e.get("status")}): redone in pass 2')
    byidx = {r['index']: r for r in rows}
    for i in rul.get(run, []):          # the 6 known VI overflows: also final for native.py
        if i not in final and i not in add:
            row = dict(byidx[i], prediction=None, first_answer=None, correct=None, answer_line_found=False,
                       error='oversize: input token count exceeds the limit (user ruling 20:35)')
            with open(f, 'a') as fh: fh.write(json.dumps(row, ensure_ascii=False) + '\n')
    if add:
        rul[run] = sorted(set(rul.get(run, [])) | set(add))
    print(f'  {run}: newly classified overflow {add}')
json.dump(rul, open(RUL, 'w'), indent=1)
