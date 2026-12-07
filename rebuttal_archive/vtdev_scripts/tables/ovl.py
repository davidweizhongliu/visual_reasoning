import json,sys,glob,re
exec(open('/tmp/claude-1000/s/668411226546/scratchpad/acc.py').read().split("off=json")[0])
tot={'own':[0,0],'ovl':[0,0]};nall=0
for s in ['vi144','vstat_yt100','vstat_selfrec100','vstat_ytnum100']:
    ov=load(s+'_native_argon_ovlownplan'); own=load(s+'_native_argon_v5ownplan')
    err=sum(1 for r in ov.values() if r.get('error'))
    ks=[k for k in ov if k in own]; nall+=len(ov)
    def m(D): return sum((0 if D[k].get('error') else sc(D[k])[1]) for k in ks)
    a,b=m(own),m(ov)
    if s!='vi144': tot['own'][0]+=a;tot['ovl'][0]+=b;tot['own'][1]+=len(ks)
    print(f"{s:18s} done={len(ov):3d} err={err} text-plan={100*a/max(len(ks),1):.1f} overlay={100*b/max(len(ks),1):.1f}")
n=tot['own'][1]; print(f"VSTAT pooled n={n}: text-plan {100*tot['own'][0]/max(n,1):.1f} overlay {100*tot['ovl'][0]/max(n,1):.1f}; total done {nall}")
c=0
for f in glob.glob('/mnt/video/visual_reasoning/runs/*_native_argon_ovlownplan/traces/q*/**/stdout.jsonl',recursive=True):
    for l in open(f,errors='ignore'):
        mm=re.search(r'"stats":(\{"total_tokens".*?"models")',l)
        if mm:
            s=json.loads(mm.group(1)[:-len(',"models"')]+'}'); c+=s['input']*4e-6+s['cached']*0.4e-6+s['output_tokens']*20e-6
print(f"overlay cost so far ${c:.2f}")
