"""Full per-benchmark accuracy tables (markdown) for the rebuttal results doc. Numbers straight from the run files via
now_tables.py's loaders. Unanswered or pending questions count as wrong; pending ones are listed separately."""
import re
exec(open('now_tables.py').read().split('PEND={}')[0])
def okr(r): return r is not None and not r.get('error') and (r.get('prediction') or r.get('first_answer'))
SOLX={'Text (DeepSeek plans)':['_native_gpt61sol_v5'],'Overlay (DeepSeek plans)':['_native_gpt61sol_ovl']}
ARGX={'Text (DeepSeek plans)':['_native_argon_v5'],'Overlay (DeepSeek plans)':['_native_argon_ovl']}
def sol2(st,a): return load1([st+x for x in SOLX[a]]) if a in SOLX else sol(st,a)
def arg2(st,a): return load1([st+x for x in ARGX[a]]) if a in ARGX else arg(st,a)
MAIN=['Bare','Text','Overlay','Flat tools','Video plan']
MODELS=[('DeepSeek V4.1 Flash (dsh)',ds,MAIN,'DeepSeek'),('GPT-6.1 Sol (Codex CLI)',sol2,MAIN+list(SOLX),'Sol'),('Gemini 4 Argon (Gemini CLI)',arg2,MAIN+list(ARGX),'Argon')]
per=[k for k in cap if cap[k]=='perception']
out=[]
for title,f,arms,name in MODELS:
    D={(st,a):f(st,a) for st,_ in SETS for a in arms}
    keys={st:[str(k) for k in range(1,145)] if st=='vi144' else sorted(D[(st,'Text')].keys(),key=int) for st,_ in SETS}
    def v(st,a,k,m):
        if a=='Bare' and st=='vi144' and name=='DeepSeek': return float(bare_ds[k]['bare1_correct'])
        if a=='Bare' and st=='vi144' and name=='Argon': return 1.0 if off.get(k,{}).get('correct') else 0.0
        return s(D[(st,a)],k,m)
    def row(items,m): return [100*sum(v(st,a,k,m) for st,k in items)/len(items) for a in arms]
    ROWS=[('VI (144)',[('vi144',k) for k in keys['vi144']],1),('VI perception (33)',[('vi144',k) for k in per],1),
       ('YT numeric, MRA (100)',[('vstat_ytnum100',k) for k in keys['vstat_ytnum100']],1),
       ('YT numeric, exact (100)',[('vstat_ytnum100',k) for k in keys['vstat_ytnum100']],0),
       ('YT MCQ (100)',[('vstat_yt100',k) for k in keys['vstat_yt100']],1),
       ('Self-recorded, MRA (100)',[('vstat_selfrec100',k) for k in keys['vstat_selfrec100']],1),
       ('Self-recorded, exact (100)',[('vstat_selfrec100',k) for k in keys['vstat_selfrec100']],0),
       ('VSTAT pooled (300)',[(st,k) for st in ('vstat_ytnum100','vstat_yt100','vstat_selfrec100') for k in keys[st]],1),
       ('All pooled (444)',[(st,k) for st,_ in SETS for k in keys[st]],1)]
    out.append(f'### {title}\n\n| Row | '+' | '.join(arms)+' |\n|---|'+'---|'*len(arms))
    for lab,items,m in ROWS:
        vals=row(items,m); best=max(vals)
        out.append(f'| {lab} | '+' | '.join(('**%.1f**' if abs(x-best)<1e-9 else '%.1f')%x for x in vals)+' |')
    ans=[]
    for a in arms:
        n=0
        for st,_ in SETS:
            if a=='Bare' and st=='vi144' and name in('DeepSeek','Argon'): n+=144; continue
            n+=sum(1 for k in keys[st] if okr(D[(st,a)].get(k)))
        ans.append(str(n))
    out.append('| Answered | '+' | '.join(ans)+' |\n')
print('\n'.join(out))
