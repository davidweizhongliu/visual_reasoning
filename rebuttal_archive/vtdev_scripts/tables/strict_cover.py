import re
src=open('now_tables.py').read().split('PEND={}')[0]
exec(src)
def ok(r): return not r.get('error') and (r.get('prediction') or r.get('first_answer'))
def ruled(r): return bool(re.search(r'input token count exceeds|oversize|^exit 134|context overflow',str(r.get('error'))))
for name,f,arms in [('DeepSeek',ds,['Text','Overlay','Flat tools','Video plan']),('DeepSeek bare',ds,['Bare']),('Sol',sol,['Bare','Text','Overlay','Flat tools','Video plan']),('Argon',arg,['Text','Overlay','Flat tools','Video plan'])]:
    for a in arms:
        tot={'ok':0,'ruled':0,'errorOnly':[],'missing':0}
        for st,_ in SETS:
            D=f(st,a)
            if D is None: tot['missing']='n/a (official/csv)'; continue
            want=[str(k) for k in range(1,145)] if st=='vi144' else sorted(f(st,'Text').keys(),key=int)
            for k in want:
                r=D.get(k)
                if r is None: tot['missing']+=1 if isinstance(tot['missing'],int) else 0
                elif ok(r): tot['ok']+=1
                elif ruled(r): tot['ruled']+=1
                else: tot['errorOnly'].append((st,k,str(r.get('error'))[:60]))
        print(f"{name:13s} {a:11s} ok {tot['ok']} ruled {tot['ruled']} missing {tot['missing']} errorOnly {len(tot['errorOnly'])}", tot['errorOnly'][:12])
