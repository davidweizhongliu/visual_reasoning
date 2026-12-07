import json,sys,re,glob,collections
runs=sys.argv[1:]
pat=re.compile(r'(/mnt/video[^\s\'"\;|)]*|/home/ubuntu[^\s\'"\;|)]*|~/[^\s\'"\;|)]*|\.\./[^\s\'"\;|)]*|/tmp/claude[^\s\'"\;|)]*)')
bad=re.compile(r'datasets|hf_keyscan|huggingface|secrets|\.claude|predictions|gold|answer|label|_plans|question_plans|visual_reasoning/runs|vtdev|paper|scripts/cache',re.I)
hits=collections.Counter(); ex={}
nq=0
for r in runs:
  for f in glob.glob(f'/mnt/video/visual_reasoning/runs/{r}/traces/q*/**/stdout*.jsonl',recursive=True):
    nq+=1
    for ln in open(f,errors='replace'):
      try: e=json.loads(ln)
      except: continue
      cmds=[]
      it=e.get('item') or {}
      if it.get('type')=='command_execution': cmds.append(it.get('command',''))
      if e.get('type')=='tool_use': cmds.append(json.dumps(e.get('parameters',{})))
      for c in cmds:
        for p in pat.findall(c):
          if bad.search(p):
            k=(r.split('_native')[0], p[:90]); hits[k]+=1; ex.setdefault(k,(f,c[:200]))
print('trace files scanned:',nq)
for k,v in hits.most_common(40): print(v,k, '\n     e.g.',ex[k][1].replace('\n',' ')[:200])
