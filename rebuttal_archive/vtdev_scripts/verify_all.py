"""Recompute every headline number from raw prediction files. Rule: per question, the first row with an answer and no
error; if none, the last row (API failures retried; oversized requests not rerun, per the user). VSTAT scored with harness/score.py (no time limit). Video-Index baselines as in Table 1."""
import json,glob,csv,sys,math
import numpy as np
from math import comb
sys.path.insert(0,'/mnt/video/visual_reasoning/harness'); import score; score.LIMIT_S=10**12
R='/mnt/video/visual_reasoning/runs'; S='/tmp/claude-1000/-home-ubuntu/55f69d30-c60e-4bc5-8985-4fa3003e6d64/scratchpad'
CH=S+'/carbon_hf'
def rows(p):
    out={}
    for l in open(p):
        x=json.loads(l); i=int(x['index'])
        # first answered row: API failures (logged or silent) are retried; oversized-request failures were never rerun
        ok=lambda r: r.get('prediction') not in (None,'') and not r.get('error')
        if i not in out or not ok(out[i]): out[i]=x
    return out
def mcn(a,b):
    n=a+b
    return 1.0 if n==0 else min(1.0,2*sum(comb(n,i) for i in range(min(a,b)+1))/2**n)
MODELS=['argon','deepseek','gpt61sol','gpt61terra','hydrogen','gem38flash','gem36flash','carbon']
NAME=dict(argon='Gemini 4 Argon',deepseek='DeepSeek V4.1 Flash',gpt61sol='GPT-6.1 Sol',gpt61terra='GPT-6.1 Terra',hydrogen='Gemini 4 Hydrogen',gem38flash='Gemini 3.8 Flash',gem36flash='Gemini 3.6 Flash',carbon='Gemini 4 Carbon')
# ---------------- Video-Index ----------------
items=[json.loads(l) for l in open('/mnt/video/visual_reasoning/datasets/video_index_v1_1/items/test.jsonl')]
im=json.load(open('/mnt/video/visual_reasoning/datasets/video_index_v1_1/index_map.json'))
cap={im[q['item_id']]:q['capability_group'] for q in items}
import os
VI_LIMIT=float(os.environ.get('VI_LIMIT','1e12'))
def corr(rs): return {i:bool(x.get('correct')) and (x.get('wall_seconds') or 0)<=VI_LIMIT for i,x in rs.items()}
def lb(name,fill=None):
    out={}
    for f in glob.glob(f'{S}/lb/{name}/*/result.json'):
        x=json.load(open(f)); i=im[x['item_id']]; out[i]=bool(x.get('correct'))
        if fill is not None and x.get('status')=='timeout': out[i]=fill[i]
    return out
ds={}
keep=[r for r in csv.DictReader(open('/mnt/video/vtdev/secrets/reviews/vidx_bare_deepseek_per_question.csv')) if int(r['index']) not in {72,73,74,75,100,150}]
for k,r in enumerate(keep,1): ds[k]=r['bare1_correct']=='1'
VI={}
VI['argon']=(corr(rows(f'{R}/vi144_native_argon_v5/predictions.jsonl')),lb('gemini-4-argon'))
VI['deepseek']=(corr(rows(f'{R}/vi144_vtools_v05/predictions.jsonl')),ds)
VI['gpt61sol']=(corr(rows(f'{R}/vi144_native_gpt61sol_v5/predictions.jsonl')),corr(rows(f'{R}/vi144_native_gpt61sol_bare/predictions.jsonl')))
VI['gpt61terra']=(corr(rows(f'{R}/vi144_native_gpt61terra_v5/predictions.jsonl')),corr(rows(f'{R}/vi144_native_gpt61terra_bare/predictions.jsonl')))
VI['hydrogen']=(corr(rows(f'{R}/vi144_native_hydrogen_v5/predictions.jsonl')),corr(rows(f'{R}/vi144_native_hydrogen_bare064/predictions.jsonl')))
VI['gem38flash']=(corr(rows(f'{R}/vi144_native_gem38flash_v5/predictions.jsonl')),lb('gemini-3.8-flash',corr(rows(f'{R}/vi144_native_gem38flash_bare_lbtimeouts/predictions.jsonl'))))
VI['gem36flash']=(corr(rows(f'{R}/vi144_native_gem36flash_v5/predictions.jsonl')),lb('gemini-3.6-flash',corr(rows(f'{R}/vi144_native_gem36flash_bare_lbtimeouts/predictions.jsonl'))))
VI['carbon']=(corr(rows(f'{CH}/video_index_native/vi144_native_carbon_v5/predictions.jsonl')),corr(rows(f'{CH}/video_index_native/vi144_native_carbon_bare/predictions.jsonl')))
print(f'=== Video-Index 1.1 (n=144 per model), time limit {VI_LIMIT:g} s ===')
for m in MODELS:
    a,b=VI[m]; assert len(a)==144 and len(b)==144,(m,len(a),len(b))
    w=sum(a[i] and not b[i] for i in a); l=sum(b[i] and not a[i] for i in a)
    print(f'{NAME[m]:20s} MA {sum(a.values()):3d} base {sum(b.values()):3d} diff {sum(a.values())-sum(b.values()):+d}  disc {w}/{l} p={mcn(w,l):.3f}')
def pooled(sel,label):
    A=sum(VI[m][0][i] for m in MODELS for i in sel); B=sum(VI[m][1][i] for m in MODELS for i in sel)
    w=sum(VI[m][0][i] and not VI[m][1][i] for m in MODELS for i in sel); l=sum(VI[m][1][i] and not VI[m][0][i] for m in MODELS for i in sel)
    N=len(sel)*len(MODELS); dp=(w-l)/N; se=math.sqrt(w+l-(w-l)**2/N)/N
    print(f'{label:22s} MA {A}/{N} ({100*A/N:.1f}%) base {B}/{N} ({100*B/N:.1f}%) diff {100*dp:+.1f} pts CI [{100*(dp-1.96*se):+.1f},{100*(dp+1.96*se):+.1f}] disc {w}/{l} McNemar p={mcn(w,l):.3f}')
    return A,B
allq=list(range(1,145)); pooled(allq,'pooled all')
for c in ['perception','temporal','spatial_physical','reasoning_knowledge']: pooled([i for i in allq if cap[i]==c],'pooled '+c)
print('perception per model (n=33):')
P=[i for i in allq if cap[i]=='perception']
for m in MODELS:
    a,b=VI[m]; A=sum(a[i] for i in P); B=sum(b[i] for i in P)
    print(f'   {NAME[m]:20s} {A}/33 vs {B}/33  diff {100*(A-B)/33:+.1f} pts')
# question-level
d=np.array([sum(int(VI[m][0][i])-int(VI[m][1][i]) for m in MODELS) for i in allq],float); M=len(MODELS)
rng=np.random.default_rng(0)
bs=[rng.choice(d,len(d)).mean() for _ in range(20000)]; lo,hi=np.percentile(bs,[2.5,97.5])
print(f'question-clustered overall: {100*d.mean()/M:+.2f} pts CI [{100*lo/M:+.1f},{100*hi/M:+.1f}]')
isp=np.array([cap[i]=='perception' for i in allq])
def signflip(x,N=100000):
    o=abs(x.sum()); return np.mean([abs((rng.choice([-1,1],len(x))*x).sum())>=o for _ in range(N)])
print(f'perception vs zero, question sign-flip p={signflip(d[isp]):.3f}')
obs=d[isp].mean()-d[~isp].mean(); cnt=np.mean([abs((lambda p:d[p].mean()-d[~p].mean())(rng.permutation(isp)))>=abs(obs)-1e-12 for _ in range(100000)])
print(f'perception minus others: {100*obs/M:+.1f} pts, label permutation p={cnt:.3f}')
loo=[]
for m in MODELS:
    dd=np.array([sum(int(VI[x][0][i])-int(VI[x][1][i]) for x in MODELS if x!=m) for i in allq],float)
    loo.append((m,100*(dd[isp].mean()-dd[~isp].mean())/(M-1)))
print('leave-one-model-out contrast:',' '.join(f'{m}:{v:+.1f}' for m,v in loo))
late=[(m,i) for m in MODELS for i,x in (rows(f'{R}/vi144_native_{m}_v5/predictions.jsonl').items() if m not in('deepseek','carbon') else []) if x.get('correct') and (x.get('wall_seconds') or 0)>3600]
print('VI MA correct answers after 3600 s:',late)
# ---------------- VSTAT ----------------
def vs(m,kind,arm):
    if m=='deepseek':
        n={'ytnum':'vstat_ytnum100','selfrec':'vstat_selfrec100','mcq':'vstat_yt100'}[kind]
        return rows(f"{R}/{n}_{'vtools_v05_01' if arm=='v5' else 'bare_01'}/predictions.jsonl")
    n={'ytnum':'vstat_ytnum100','selfrec':'vstat_selfrec100','mcq':'vstat_yt100'}[kind]+f'_native_{m}_{arm}'
    for base in (R,CH+'/vstat'):
        p=f'{base}/{n}/predictions.jsonl'
        if glob.glob(p): return rows(p)
    raise FileNotFoundError(n)
def official(rs):
    num=score.numeric_scores(rs); mcq={i:bool(r.get('correct')) for i,r in rs.items() if i not in num}
    return num,mcq
print('\n=== VSTAT YouTube numeric (n=100) ===')
TW=TL=TA=TB=0; mra_a=[];mra_b=[]
for m in MODELS:
    na,_=official(vs(m,'ytnum','v5')); nb,_=official(vs(m,'ytnum','bare')); assert len(na)==len(nb)==100,(m,len(na),len(nb))
    ea={i:v[1] for i,v in na.items()}; eb={i:v[1] for i,v in nb.items()}
    w=sum(ea[i] and not eb[i] for i in ea); l=sum(eb[i] and not ea[i] for i in ea); TW+=w;TL+=l;TA+=sum(ea.values());TB+=sum(eb.values())
    ma=100*np.mean([v[0] for v in na.values()]); mb=100*np.mean([v[0] for v in nb.values()]); mra_a.append(ma);mra_b.append(mb)
    print(f'{NAME[m]:20s} exact {sum(ea.values())} vs {sum(eb.values())} ({sum(ea.values())-sum(eb.values()):+d})  disc {w}/{l} p={mcn(w,l):.3f}   MRA {ma:.1f} vs {mb:.1f} ({ma-mb:+.1f})')
print(f'pooled exact {TA}/800 ({TA/8:.2f}%) vs {TB}/800 ({TB/8:.2f}%) diff {(TA-TB)/8:+.2f} pts disc {TW}/{TL} p={mcn(TW,TL):.3f};  mean MRA {np.mean(mra_a):.1f} vs {np.mean(mra_b):.1f}')
print('\n=== VSTAT self-recorded (n=100; official score = (MCQ correct + sum of numeric MRA)/100) ===')
sa=[];sb=[]
for m in MODELS:
    out=[]
    for arm in ('v5','bare'):
        num,mcq=official(vs(m,'selfrec',arm)); assert len(num)+len(mcq)==100,(m,arm,len(num),len(mcq))
        out.append(100*(sum(mcq.values())+sum(v[0] for v in num.values()))/100)
    sa.append(out[0]);sb.append(out[1])
    print(f'{NAME[m]:20s} score {out[0]:.1f} vs {out[1]:.1f} ({out[0]-out[1]:+.1f})')
print(f'mean score {np.mean(sa):.2f} vs {np.mean(sb):.2f} diff {np.mean(sa)-np.mean(sb):+.2f}')
print('\n=== VSTAT YouTube MCQ (n=100) ===')
for m in MODELS:
    a={i:bool(r.get('correct')) for i,r in vs(m,'mcq','v5').items()}; b={i:bool(r.get('correct')) for i,r in vs(m,'mcq','bare').items()}
    assert len(a)==len(b)==100,(m,len(a),len(b))
    w=sum(a[i] and not b[i] for i in a); l=sum(b[i] and not a[i] for i in a)
    print(f'{NAME[m]:20s} {sum(a.values())} vs {sum(b.values())} disc {w}/{l} p={mcn(w,l):.3f}')
