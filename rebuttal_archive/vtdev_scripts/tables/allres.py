import json,csv,sys
exec(open('/mnt/video/vtdev/scripts/tables/acc.py').read().split("off=json")[0])
def load1(d):
    rows={}
    for suf in (d if isinstance(d,list) else [d]):
        try:
            for l in open(R+suf+'/predictions.jsonl'):
                r=json.loads(l); k=str(r['index'])
                ok=not r.get('error') and (r.get('prediction') or r.get('first_answer'))
                if r.get('error') and 'input token count exceeds' in str(r['error']): ok=True   # 2026-12-06: oversize row is final (scored wrong)
                if k not in rows or (ok and not rows[k][1]): 
                    if k in rows and rows[k][1]: continue
                    rows[k]=(r,bool(ok))
        except FileNotFoundError: pass
    OV=json.load(open('/mnt/video/vtdev/notes/oversize_wrong.json'))  # 2026-12-06 ruling: context overflow = wrong
    for suf in (d if isinstance(d,list) else [d]):
        for i in OV.get(suf,[]):
            if str(i) in rows: rows[str(i)]=(dict(rows[str(i)][0],prediction=None,first_answer=None,error='oversize: context overflow (ruling)'),False)
    return {k:v[0] for k,v in rows.items()}
cs=[r for r in csv.DictReader(open('/mnt/video/vtdev/secrets/reviews/vidx_bare_deepseek_per_question.csv'))]
cs=[r for r in cs if int(r['index']) not in (72,73,74,75,100,150)]
assert len(cs)==144
cap={str(i+1):r['capability_group'] for i,r in enumerate(cs)}
gold={str(i+1):r['gold'] for i,r in enumerate(cs)}
off=json.load(open('/mnt/video/vtdev/lb_official_v1_1/argon_per_question.json'))
def s(D,k,i=0):
    r=D.get(k); 
    if not r or r.get('error'): return 0.0
    return sc(r)[i]
SETS=[('vi144',144),('vstat_ytnum100',100),('vstat_yt100',100),('vstat_selfrec100',100)]
def arms(m):
    if m=='argon': return [('bare','_native_argon_bare'),('text DS plans','_native_argon_v5'),('text own','_native_argon_v5ownplan'),('overlay DS plans','_native_argon_ovl'),('overlay own','_native_argon_ovlownplan')]
    return [('bare','_native_gpt61sol_bare'),('text DS plans','_native_gpt61sol_v5'),('text own',['_native_gpt61sol_v5ownplan','_native_gpt61sol_v5ownplan_or']),('overlay DS plans','_native_gpt61sol_ovl'),('overlay own',['_native_gpt61sol_ovlownplan','_native_gpt61sol_ovlownplan_or'])]
for m in ('argon','sol'):
    print('=====',m)
    for nm,suf in arms(m):
        sufs=suf if isinstance(suf,list) else [suf]
        out=[];tot_e=tot_m=0;N=0;allE=0;ans=0
        for st,n in SETS:
            D=load1([st+x for x in sufs])
            if m=='argon' and nm=='bare' and st=='vi144':
                e=sum(1.0 for k in map(str,range(1,145)) if off.get(k,{}).get('correct'))
                D2=None
            else:
                e=sum(s(D,str(k)) for k in range(1,n+1)) if False else sum(s(D,k) for k in D)
            mr=sum(s(D,k,1) for k in D)
            ans+=sum(1 for r in D.values() if not r.get('error') and (r.get('prediction') or r.get('first_answer')))
            if st=='vi144':
                if m=='argon' and nm=='bare':
                    per=[k for k in cap if cap[k]=='perception']; pe=sum(1 for k in per if off.get(k,{}).get('correct'))
                else:
                    per=[k for k in cap if cap[k]=='perception']; pe=sum(s(D,k) for k in per)
                out.append(f"VI {100*e/144:.1f} (perc {100*pe/33:.1f})")
            elif st=='vstat_ytnum100': out.append(f"YTnum {100*e/100:.0f}/{100*mr/100:.1f}")
            else: out.append(f"{'YTmcq' if st=='vstat_yt100' else 'Self'} {100*(e if st=='vstat_yt100' else mr)/100:.1f}")
            if st!='vi144': tot_e+=e; tot_m+=mr
            allE+=e
        print(f"{nm:17s} answered {ans:3d}/444 | "+' | '.join(out)+f" | VSTAT {100*tot_e/300:.1f}/{100*tot_m/300:.1f} | all {100*allE/444:.1f}")
print('===== argon matched (overlay own answered)')
tot={};
for st,n in SETS:
    O=load1([st+'_native_argon_ovlownplan']); T=load1([st+'_native_argon_v5ownplan'])
    ks=[k for k,r in O.items() if not r.get('error') and (r.get('prediction') or r.get('first_answer'))]
    i=1 if st in ('vstat_ytnum100','vstat_selfrec100') else 0
    a=sum(s(T,k,i) for k in ks); b=sum(s(O,k,i) for k in ks)
    line=f"{st:18s} n={len(ks):3d} text own {100*a/len(ks):.1f}  overlay own {100*b/len(ks):.1f}"
    if st=='vi144':
        p=[k for k in ks if cap[k]=='perception']; line+=f"  | perception n={len(p)}: text {100*sum(s(T,k) for k in p)/max(len(p),1):.1f} overlay {100*sum(s(O,k) for k in p)/max(len(p),1):.1f}"
    print(line)
    for D,nm in ((T,'t'),(O,'o')):
        tot[nm]=tot.get(nm,0)+sum(s(D,k) for k in ks)
    tot['n']=tot.get('n',0)+len(ks)
print(f"pooled exact n={tot['n']}: text own {100*tot['t']/tot['n']:.1f} overlay own {100*tot['o']/tot['n']:.1f}")
