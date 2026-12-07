exec(open('/tmp/claude-1000/s/668411226546/scratchpad/allres.py').read().split("SETS=")[0])
SETS=[('vi144',144),('vstat_ytnum100',100),('vstat_yt100',100),('vstat_selfrec100',100)]
per=[k for k in cap if cap[k]=='perception']
tt={'a':0,'b':0,'n':0}
for st,n in SETS:
    O=load1(st+'_native_argon_ovlownplan'); T=load1(st+'_native_argon_v5'); OD=load1(st+'_native_argon_ovl'); TO=load1(st+'_native_argon_v5ownplan')
    ks=[k for k,r in O.items() if not r.get('error') and (r.get('prediction') or r.get('first_answer'))]
    i=1 if st in ('vstat_ytnum100','vstat_selfrec100') else 0
    f=lambda D,K=ks: 100*sum(s(D,k,i) for k in K)/len(K)
    line=f"{st:17s} n={len(ks):3d} textDS {f(T):.1f} textOwn {f(TO):.1f} ovlDS {f(OD):.1f} ovlOwn {f(O):.1f}"
    if st=='vi144':
        p=[k for k in ks if k in per]; g=lambda D: 100*sum(s(D,k) for k in p)/len(p)
        line+=f" | perc n={len(p)} textDS {g(T):.1f} textOwn {g(TO):.1f} ovlDS {g(OD):.1f} ovlOwn {g(O):.1f}"
    print(line)
    tt['a']+=sum(s(T,k) for k in ks); tt['b']+=sum(s(O,k) for k in ks); tt['n']+=len(ks)
    tt.setdefault('c',0); tt['c']+=sum(s(TO,k) for k in ks); tt.setdefault('d',0); tt['d']+=sum(s(OD,k) for k in ks)
n=tt['n']; print(f"pooled exact n={n}: textDS {100*tt['a']/n:.1f} textOwn {100*tt['c']/n:.1f} ovlDS {100*tt['d']/n:.1f} ovlOwn {100*tt['b']/n:.1f}")
print('--- pooled MRA (MCQ: exact)')
arms=[('textDS','_native_argon_v5'),('textOwn','_native_argon_v5ownplan'),('ovlDS','_native_argon_ovl'),('ovlOwn','_native_argon_ovlownplan'),('bare','_native_argon_bare')]
Os={st:load1(st+'_native_argon_ovlownplan') for st,_ in SETS}
ks={st:[k for k,r in Os[st].items() if not r.get('error') and (r.get('prediction') or r.get('first_answer'))] for st,_ in SETS}
for nm,suf in arms:
    m=sum(s(load1(st+suf),k,1) for st,_ in SETS for k in ks[st]); n=sum(len(v) for v in ks.values())
    mv=sum(s(load1(st+suf),k,1) for st,_ in SETS if st!='vi144' for k in ks[st]); nv=sum(len(ks[st]) for st,_ in SETS if st!='vi144')
    fm=sum(s(load1(st+suf),str(k),1) for st,N in SETS for k in range(1,N+1)); fv=sum(s(load1(st+suf),str(k),1) for st,N in SETS if st!='vi144' for k in range(1,N+1))
    print(f"{nm:8s} matched: all {100*m/n:.1f} (n{n}) VSTAT {100*mv/nv:.1f} (n{nv}) | full: all444 {100*fm/444:.1f} VSTAT300 {100*fv/300:.1f}")
print('--- full sets, pooled MRA')
for nm,suf in arms[:3]+arms[4:]:
    tot=0;v=0
    for st,N in SETS:
        D=load1(st+suf)
        if nm=='bare' and st=='vi144': x=sum(1.0 for k in cap if off.get(k,{}).get('correct'))
        else: x=sum(s(D,k,1) for k in D)
        tot+=x; v+= x if st!='vi144' else 0
    print(f"{nm:8s} all444 MRA {100*tot/444:.1f}  VSTAT300 MRA {100*v/300:.1f}")
