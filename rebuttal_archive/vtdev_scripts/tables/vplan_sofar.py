src=open('now_tables.py').read()
src=src.replace("MODELS=[('DeepSeek',ds,","MODELS=[('Argon',arg,['Bare','Text','Overlay','Flat tools','Video plan'])]\n_X=[('DeepSeek',ds,")
src=src.split("    print(f'\\n## {name}')")[0]
exec(src)
for name,f,arms in MODELS:
    D={(st,a):f(st,a) for st,_ in SETS for a in arms}
    def val(st,a,k):
        if a=='Bare' and st=='vi144': return 1.0 if off.get(k,{}).get('correct') else 0.0
        return s(D[(st,a)],k,MET)
    keys={st:[str(k) for k in range(1,145)] if st=='vi144' else sorted(D[(st,'Text')].keys(),key=int) for st,_ in SETS}
    A=['Bare','Text','Overlay','Video plan']
    got={st:[k for k in keys[st] if k in D[(st,'Video plan')]] for st,_ in SETS}
    print('|Row|N|'+'|'.join(A)+'|'); print('|'+'---|'*(len(A)+2))
    def row(lab,items):
        c=[100*sum(val(st,a,k) for st,k in items)/len(items) for a in A]; b=max(c)
        print(f'|{lab}|{len(items)}|'+'|'.join(f'**{x:.1f}**' if abs(x-b)<1e-9 else f'{x:.1f}' for x in c)+'|')
    for st,lab in SETS:
        row(lab,[(st,k) for k in got[st]])
        if st=='vi144': row('VI perception',[(st,k) for k in got[st] if cap[k]=='perception'])
    row('VSTAT pooled',[(st,k) for st,_ in SETS[1:] for k in got[st]])
    row('All pooled',[(st,k) for st,_ in SETS for k in got[st]])
    print('left per set:', {lab: len(keys[st])-len(got[st]) for st,lab in SETS})
