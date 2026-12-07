MET=1
exec(open('allres.py').read().split("SETS=")[0])
SETS=[('vi144','VI'),('vstat_ytnum100','YT numeric'),('vstat_yt100','YT MCQ'),('vstat_selfrec100','Self-rec.')]
arms=[('Bare',{'vi144':None,'*':'%s_bare_01'}),('Text v5',{'vi144':'vi144_vtools_v05','*':'%s_vtools_v05_01'}),('Overlay',{'vi144':'vi144_vtools_v05ovl_02','*':'%s_v05ovl_01'}),('Video plan',{'vi144':'vi144_vtools_v05planagent_01','*':'%s_v05planagent_01'}),('Flat tools',{'vi144':'vi144_vtools_v05models_03','*':'%s_v05models_01'})]
D={}
for nm,m in arms:
    for st,_ in SETS:
        f=m.get(st,m['*']); D[(st,nm)]=(load1(f % st) if '%' in f else load1(f)) if f else None
bare={str(i+1):r for i,r in enumerate(cs)}
def val(st,nm,k):
    if D[(st,nm)] is None: return float(bare[k]["bare1_correct"])
    return s(D[(st,nm)],k,MET)
keys={}
for st,_ in SETS:
    keys[st]=[str(k) for k in range(1,145)] if st=='vi144' else sorted(D[(st,'Text v5')].keys(),key=int)
rows=[]
def row(lab,items):
    c=[100*sum(val(st,nm,k) for st,k in items)/len(items) for nm,_ in arms]; rows.append((lab,len(items),c))
for st,lab in SETS:
    row(lab,[(st,k) for k in keys[st]])
    if st=='vi144': row('  VI perception',[(st,k) for k in keys[st] if cap[k]=='perception'])
row('VSTAT pooled',[(st,k) for st,_ in SETS[1:] for k in keys[st]])
row('All pooled',[(st,k) for st,_ in SETS for k in keys[st]])
print('|Benchmark|n|'+'|'.join(a for a,_ in arms)+'|')
for lab,n,c in rows:
    b=max(c); print(f"|{lab}|{n}|"+'|'.join((f"**{x:.1f}**" if abs(x-b)<1e-9 else f"{x:.1f}") for x in c)+'|')
for nm,_ in arms:
    for st,_ in SETS:
        d=D[(st,nm)]
        if d is not None and len(d)!=len(keys[st]): print('rows',nm,st,len(d))
