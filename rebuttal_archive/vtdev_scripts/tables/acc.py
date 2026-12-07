import json,sys,re
sys.path.insert(0,'/mnt/video/visual_reasoning/harness')
from score import _numeric_mra,_extract_last_integer
R='/mnt/video/visual_reasoning/runs/'
def load(d):
    out={}
    try:
        for l in open(R+d+'/predictions.jsonl'):
            r=json.loads(l); out[str(r['index'])]=r
    except FileNotFoundError: pass
    return out
def sc(r):
    p=r.get('first_answer') if r.get('first_answer') is not None else r.get('prediction')
    g=r['answer']
    if r['answer_type']=='mcq':
        e=float(str(p).strip().upper()[:1]==str(g).strip().upper()[:1]) if p else 0.0; return e,e
    pi=_extract_last_integer(str(p)) if p is not None else None
    gi=_extract_last_integer(str(g))
    e=float(pi is not None and pi==gi)
    try: m=_numeric_mra(pi,gi) if pi is not None else 0.0
    except Exception: m=0.0
    return e,m
off=json.load(open('/mnt/video/vtdev/lb_official_v1_1/argon_per_question.json'))
for s in ['vi144','vstat_yt100','vstat_selfrec100','vstat_ytnum100']:
    own=load(s+'_native_argon_v5ownplan'); old=load(s+'_native_argon_v5'); bare=load(s+'_native_argon_bare')
    ks=[k for k in own if k in old]
    def avg(D,i,ks=ks): v=[sc(D[k])[i] for k in ks if k in D]; return 100*sum(v)/len(v) if v else float('nan'), len(v)
    line=f"{s:18s} n={len(own):3d} common={len(ks):3d}"
    if s=='vi144':
        o=[1.0 if off[k]['correct'] else 0.0 for k in ks if k in off]; line+=f" official={100*sum(o)/len(o):.1f}"
    for nm,D in [('bare',bare),('oldDS',old),('own',own)]:
        e,n1=avg(D,0); m,_=avg(D,1); line+=f" | {nm} ex={e:.1f} mra={m:.1f} (n{n1})"
    print(line)
