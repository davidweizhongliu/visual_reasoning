import json,glob,sys,collections
R='/mnt/video/visual_reasoning/runs'
ds=json.load(open('/mnt/video/visual_reasoning/scripts/cache/question_plan.json')) if glob.glob('/mnt/video/visual_reasoning/scripts/cache/question_plan.json') else {}
def norm(p): return json.dumps(p,sort_keys=True,ensure_ascii=False)
dsv={norm(v) for v in ds.values()} if isinstance(ds,dict) else set()
for pf,runs in [('_argon_plans.json',['vi144_native_argon_ovlownplan','vstat_ytnum100_native_argon_ovlownplan','vstat_yt100_native_argon_ovlownplan','vstat_selfrec100_native_argon_ovlownplan']),
                ('_sol_plans.json',['vi144_native_gpt61sol_flatown','vi144_native_gpt61sol_flatown_or','vstat_ytnum100_native_gpt61sol_flatown','vstat_ytnum100_native_gpt61sol_flatown_or','vstat_yt100_native_gpt61sol_flatown','vstat_yt100_native_gpt61sol_flatown_or','vstat_selfrec100_native_gpt61sol_flatown','vstat_selfrec100_native_gpt61sol_flatown_or'])]:
  own={norm(v) for v in json.load(open(f'{R}/{pf}')).values()}
  c=collections.Counter()
  for r in runs:
    for f in glob.glob(f'{R}/{r}/traces/q*/overview_log.txt'):
      l=open(f).readline()
      if not l.startswith('plan: '): c['no plan line']+=1; continue
      p=norm(json.loads(l[6:]))
      c['in own file' if p in own else 'NOT in own file']+=1
      if p in dsv and p not in own: c['DeepSeek-only plan']+=1
      if p in dsv and p in own: c['own plan identical to DeepSeek']+=1
  print(pf, dict(c), '| DeepSeek cache entries:',len(dsv))
