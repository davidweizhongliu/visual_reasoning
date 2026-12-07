exec(open('now_tables.py').read().split("PEND={}")[0])
P={'vi144':{'92'},'vstat_ytnum100':{'288','1385'},'vstat_selfrec100':{'833','816'}}
arms=['Bare','Text','Overlay']
D={(st,a):arg(st,a) for st,_ in SETS for a in arms}
def val(st,a,k):
    if a=='Bare' and st=='vi144': return 1.0 if off.get(k,{}).get('correct') else 0.0
    return s(D[(st,a)],k,MET)
keys={st:[k for k in ([str(i) for i in range(1,145)] if st=='vi144' else sorted(D[(st,'Text')],key=int)) if k not in P.get(st,set())] for st,_ in SETS}
def row(lab,items):
    c=[100*sum(val(st,a,k) for st,k in items)/len(items) for a in arms]; b=max(c)
    print(f'|{lab}|{len(items)}|'+'|'.join(f'**{x:.1f}**' if abs(x-b)<1e-9 else f'{x:.1f}' for x in c)+'|')
print('|Row|n|Bare|Text|Overlay|')
for st,lab in SETS:
    row(lab,[(st,k) for k in keys[st]])
    if st=='vi144': row('VI perception',[(st,k) for k in keys[st] if cap[k]=='perception'])
row('VSTAT pooled',[(st,k) for st,_ in SETS[1:] for k in keys[st]])
row('All pooled',[(st,k) for st,_ in SETS for k in keys[st]])
