exec(open('/tmp/claude-1000/s/668411226546/scratchpad/allres.py').read().split("SETS=")[0])
SETS=[('vi144','VI'),('vstat_ytnum100','YT numeric'),('vstat_yt100','YT MCQ'),('vstat_selfrec100','Self-rec.')]
arms=[('Bare','_native_argon_bare'),('Text DS','_native_argon_v5'),('Text own','_native_argon_v5ownplan'),('Ovl DS','_native_argon_ovl'),('Ovl own','_native_argon_ovlownplan')]
O={st:load1(st+'_native_argon_ovlownplan') for st,_ in SETS}
K={st:[k for k,r in O[st].items() if not r.get('error') and (r.get('prediction') or r.get('first_answer'))] for st,_ in SETS}
D={(st,nm):load1(st+suf) for st,_ in SETS for nm,suf in arms}
def val(st,nm,k):
    if nm=='Bare' and st=='vi144': return 1.0 if off.get(k,{}).get('correct') else 0.0
    return s(D[(st,nm)],k,1)
rows=[]
def row(label,items):
    n=len(items); cells=[100*sum(val(st,nm,k) for st,k in items)/n for nm,_ in arms]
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
