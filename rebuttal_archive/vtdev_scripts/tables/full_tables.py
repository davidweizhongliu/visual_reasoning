exec(open('allres.py').read().split("SETS=")[0])
SETS=[('vi144','VI'),('vstat_ytnum100','YT numeric'),('vstat_yt100','YT MCQ'),('vstat_selfrec100','Self-rec.')]
MODELS={
 'Sol':[('Bare',['_native_gpt61sol_bare'],False),('Text',['_native_gpt61sol_v5ownplan','_native_gpt61sol_v5ownplan_or'],False),
        ('Overlay',['_native_gpt61sol_ovlownplan','_native_gpt61sol_ovlownplan_or'],False),('Flat tools',['_native_gpt61sol_flatown','_native_gpt61sol_flatown_or'],True)],
 'Argon':[('Bare',['_native_argon_bare'],False),('Text',['_native_argon_v5ownplan'],False),('Overlay',['_native_argon_ovlownplan'],True)]}
def answered(D): return {k for k,r in D.items() if not r.get('error') and (r.get('prediction') or r.get('first_answer'))}
for model,arms in MODELS.items():
    D={(st,nm):load1([st+x for x in suf]) for st,_ in SETS for nm,suf,_ in arms}
    K={}
    for st,_ in SETS:
        ks=set(D[(st,'Text')].keys())
        for nm,_,partial in arms:
            if partial: ks&=answered(D[(st,nm)])
        K[st]=sorted(ks,key=int)
    for MET,lab in [(0,'EXACT'),(1,'MRA')]:
        def val(st,nm,k):
            if model=='Argon' and nm=='Bare' and st=='vi144': return 1.0 if off.get(k,{}).get('correct') else 0.0
            return s(D[(st,nm)],k,MET)
        rows=[]
        def row(l,items):
            if not items: return
            c=[100*sum(val(st,nm,k) for st,k in items)/len(items) for nm,_,_ in arms]; rows.append((l,len(items),c))
        for st,l in SETS:
            row(l,[(st,k) for k in K[st]])
            if st=='vi144': row('  VI perception',[(st,k) for k in K[st] if cap[k]=='perception'])
        row('VSTAT pooled',[(st,k) for st,_ in SETS[1:] for k in K[st]])
        row('All pooled',[(st,k) for st,_ in SETS for k in K[st]])
        print(f'## {model} {lab}'); print('|Benchmark|n|'+'|'.join(a for a,_,_ in arms)+'|')
        for l,n,c in rows:
            b=max(c); print(f"|{l}|{n}|"+'|'.join((f"**{x:.1f}**" if abs(x-b)<1e-9 else f"{x:.1f}") for x in c)+'|')
