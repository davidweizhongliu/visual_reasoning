import json,sys
sys.path.insert(0,'/mnt/video/visual_reasoning/harness')
exec(open('/tmp/claude-1000/s/668411226546/scratchpad/acc.py').read().split("off=json")[0])
sets=['vstat_yt100','vstat_selfrec100','vstat_ytnum100']
for nm,suf in [('bare','_native_argon_bare'),('oldDS','_native_argon_v5'),('own','_native_argon_v5ownplan')]:
    tot=[0,0];n=0;miss=0
    for s in sets:
        D=load(s+suf); n+=100; miss+=100-len(D)
        for r in D.values():
            e,m=sc(r) if not r.get('error') else (0,0); tot[0]+=e; tot[1]+=m
    print(f"{nm:6s} n={n} missing={miss} MRA={100*tot[1]/n:.1f} exact={100*tot[0]/n:.1f}")
own=load('vi144_native_argon_v5ownplan'); print('vi own rows',len(own), 'q12' , own.get('12',{}).get('error'))
