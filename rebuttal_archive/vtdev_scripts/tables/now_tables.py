exec(open('allres.py').read().split("SETS=")[0])
MET=1  # MCQ exact, numeric MRA
SETS=[('vi144','VI'),('vstat_ytnum100','YT numeric'),('vstat_yt100','YT MCQ'),('vstat_selfrec100','Self-rec.')]
bare_ds={str(i+1):r for i,r in enumerate(cs)}
def ans(D): return {k for k,r in D.items() if not r.get('error') and (r.get('prediction') or r.get('first_answer'))}
def ds(st,a):
    m={'Bare':(None,'%s_bare_01'),'Text':('vi144_vtools_v05','%s_vtools_v05_01'),'Overlay':('vi144_vtools_v05ovl_02','%s_v05ovl_01'),
       'Flat tools':('vi144_vtools_v05models_03','%s_v05models_01'),'Video plan':('vi144_vtools_v05planagent_01','%s_v05planagent_01')}[a]
    f=m[0] if st=='vi144' else m[1]%st
    return None if f is None else load1(f)
def sol(st,a):
    s={'Bare':['_native_gpt61sol_bare'],'Text':['_native_gpt61sol_v5ownplan','_native_gpt61sol_v5ownplan_or'],'Overlay':['_native_gpt61sol_ovlownplan','_native_gpt61sol_ovlownplan_or'],
       'Flat tools':['_native_gpt61sol_flatown','_native_gpt61sol_flatown_or'],'Video plan':['_native_gpt61sol_vplanown','_native_gpt61sol_vplanown_or']}[a]
    return load1([st+x for x in s])
def arg(st,a):
    s={'Bare':'_native_argon_bare','Text':['_native_argon_v5ownplan','_native_argon_v5ownplan_vertex'],'Overlay':'_native_argon_ovlownplan','Flat tools':'_native_argon_flatown_ovl','Video plan':'_native_argon_vplanown_ovl'}.get(a)
    return load1([st+x for x in (s if isinstance(s,list) else [s])]) if s else {}   # 2026-12-07: Text adds the q14 Vertex rerun dir
PEND={}
MODELS=[('DeepSeek',ds,['Bare','Text','Overlay','Flat tools','Video plan']),('Sol',sol,['Bare','Text','Overlay','Flat tools','Video plan']),('Argon',arg,['Bare','Text','Overlay','Flat tools','Video plan'])]
for name,f,arms in MODELS:
    D={(st,a):f(st,a) for st,_ in SETS for a in arms}
    def val(st,a,k):
        d=D[(st,a)]
        if name=='DeepSeek' and a=='Bare' and st=='vi144': return float(bare_ds[k]['bare1_correct'])
        if name=='Argon' and a=='Bare' and st=='vi144': return 1.0 if off.get(k,{}).get('correct') else 0.0
        return s(d,k,MET)
    N={'vi144':144}; 
    keys={st:[str(k) for k in range(1,145)] if st=='vi144' else sorted(D[(st,'Text')].keys(),key=int) for st,_ in SETS}
    done={}
    for a in arms:
        if name in('DeepSeek','Argon') and a=='Bare': done[a]=444; continue
        P={}   # 2026-12-06 21:25: the 5 Argon overlay reruns are done (were pending here)
        done[a]=sum(len((set(D[(st,a)])-P.get(st,set())) & set(keys[st])) for st,_ in SETS)
        PEND[(name,a)]=P
    print(f'\n## {name}'); print('|Row|'+'|'.join(arms)+'|'); print('|'+'---|'*(len(arms)+1))
    def row(lab,items):
        c=[]
        for a in arms:
            if done[a]<444: c.append('—'); continue
            c.append(100*sum(val(st,a,k) for st,k in items)/len(items))
        nums=[x for x in c if x!='—']; b=max(nums)
        print(f'|{lab}|'+'|'.join(x if x=='—' else (f'**{x:.1f}**' if abs(x-b)<1e-9 else f'{x:.1f}') for x in c)+'|')
    for st,lab in SETS:
        row(lab,[(st,k) for k in keys[st]])
        if st=='vi144': row('VI perception',[(st,k) for k in keys[st] if cap[k]=='perception'])
    row('VSTAT pooled',[(st,k) for st,_ in SETS[1:] for k in keys[st]])
    row('All pooled',[(st,k) for st,_ in SETS for k in keys[st]])
    print('|Finished|'+'|'.join(f'{done[a]}/444' for a in arms)+'|')
    for a in arms:
        if 0<done[a]<444:
            items=[(st,k) for st,_ in SETS for k in keys[st] if k in D[(st,a)] and k not in PEND[(name,a)].get(st,set())]
            print(f'\n{name} {a} so far, same {len(items)} questions: '+', '.join(f"{b} {100*sum(val(st,b,k) for st,k in items)/len(items):.1f}" for b in arms if done[b]==444 or b==a))
