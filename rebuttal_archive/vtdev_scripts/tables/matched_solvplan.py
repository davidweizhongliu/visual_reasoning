exec(open('/tmp/claude-1000/s/668411226546/scratchpad/allres.py').read().split("SETS=")[0])
SETS=[('vi144','VI'),('vstat_ytnum100','YT numeric'),('vstat_yt100','YT MCQ'),('vstat_selfrec100','Self-rec.')]
arms=[('Bare',['_native_gpt61sol_bare']),('Text',['_native_gpt61sol_v5ownplan','_native_gpt61sol_v5ownplan_or']),('Overlay',['_native_gpt61sol_ovlownplan','_native_gpt61sol_ovlownplan_or']),('Flat',['_native_gpt61sol_flatown','_native_gpt61sol_flatown_or']),('Video plan',['_native_gpt61sol_vplanown','_native_gpt61sol_vplanown_or'])]
O={st:load1([st+x for x in arms[4][1]]) for st,_ in SETS}
K={st:[k for k,r in O[st].items() if not r.get('error') and (r.get('prediction') or r.get('first_answer'))] for st,_ in SETS}
D={(st,nm):load1([st+x for x in suf]) for st,_ in SETS for nm,suf in arms}
def val(st,nm,k):
    if False: return 1.0 if off.get(k,{}).get('correct') else 0.0
    return s(D[(st,nm)],k,1)
rows=[]
def row(label,items):
    n=len(items)
    if not n: return
    cells=[100*sum(val(st,nm,k) for st,k in items)/n for nm,_ in arms]
    rows.append((label,n,cells))
for st,lab in SETS:
    row(lab,[(st,k) for k in K[st]])
    if st=='vi144':
        row('  VI perception',[(st,k) for k in K[st] if cap[k]=='perception'])
row('VSTAT pooled',[(st,k) for st,_ in SETS[1:] for k in K[st]])
row('All pooled',[(st,k) for st,_ in SETS for k in K[st]])
print('|Benchmark|n|'+'|'.join(a for a,_ in arms)+'|')
for lab,n,c in rows:
    b=max(c); print(f"|{lab}|{n}|"+'|'.join((f"**{x:.1f}**" if x==b else f"{x:.1f}") for x in c)+'|')
