import json,glob,re,collections,os
R='/mnt/video/visual_reasoning/runs/'
runs=[st+s for st in ['vi144','vstat_ytnum100','vstat_yt100','vstat_selfrec100'] for s in ['_native_gpt61sol_vplanown','_native_gpt61sol_vplanown_or']]
print('== run.json')
for r in runs:
    j=json.load(open(R+r+'/run.json'))
    print(f"{r:45s} plan={j.get('plan_source')!r:52s} no_check={j.get('no_check')} timeout={j.get('timeout')} v5={j.get('v5')} tools={j.get('tools')} route={j.get('codex_route')} plan_file={j.get('plan_file')}")
# job split
J1=json.load(open(R+'_sol_vplan_jobs_or.json')); J2=json.load(open(R+'_sol_vplan_jobs_direct.json'))
print('== split');
for a,b in zip(sorted(J1,key=lambda j:j['bench']+j['name']),sorted(J2,key=lambda j:j['bench']+j['name'])):
    sa,sb=set(a['index']),set(b['index']); print(a['name'],len(sa),'+',len(sb),'=',len(sa|sb),'overlap',len(sa&sb))
print('== per-question checks')
c=collections.Counter(); secs=[]; pat=re.compile(r'(/mnt/video[^\s\'"\;|)]*|/home/ubuntu[^\s\'"\;|)]*|~/[^\s\'"\;|)]*|/tmp/claude[^\s\'"\;|)]*)')
bad=re.compile(r'datasets|hf_keyscan|secrets|\.claude|predictions|gold|answer|label|_plans|question_plan|visual_reasoning/runs|vtdev|paper|scripts/cache|huggingface/hub/datasets',re.I)
hits=collections.Counter()
for r in runs:
    for t in sorted(glob.glob(R+r+'/traces/q*')):
        pj=t+'/plan/plan.json'
        if not os.path.exists(pj): c['no plan trace yet']+=1; continue
        p=json.load(open(pj)); c['plan traces']+=1
        if not p['plan']: c['EMPTY plan ({} fallback)']+=1
        if p.get('resumed'): c['planner resumed once']+=1
        secs.append(p.get('seconds') or 0)
        try:
            l=open(t+'/overview_log.txt').readline()
            if l.startswith('plan: '):
                c['overview used planner plan' if json.loads(l[6:])==(p['plan'] or {}) else 'OVERVIEW PLAN MISMATCH']+=1
        except FileNotFoundError: c['no overview log']+=1
        if glob.glob(t+'/*check*') or glob.glob(t+'/*reconcil*'): c['CHECK FILES']+=1
        for f in glob.glob(t+'/**/stdout*.jsonl',recursive=True):
            for ln in open(f,errors='replace'):
                try: e=json.loads(ln)
                except: continue
                it=e.get('item') or {}
                if it.get('type')=='command_execution':
                    for pth in pat.findall(it.get('command','')):
                        if bad.search(pth): hits[pth[:90]]+=1
                if it.get('type')=='agent_message' and 'plan' not in f and False: pass
print(dict(c))
secs.sort(); print('planner seconds median',secs[len(secs)//2] if secs else '-','max',secs[-1] if secs else '-')
print('suspicious paths in commands:',hits.most_common(10))
