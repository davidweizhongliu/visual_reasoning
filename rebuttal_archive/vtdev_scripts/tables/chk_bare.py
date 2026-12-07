exec(open('matched_sol.py').read().split("rows=[]")[0])
B=D[('vi144','Bare')]
allk=[str(k) for k in range(1,145)]
sub=K['vi144']; rest=[k for k in allk if k not in sub]
f=lambda ks: (sum(s(B,k) for k in ks), len(ks))
print('bare rows',len(B),'errors',sum(1 for r in B.values() if r.get('error')))
print('bare all 144: %d/%d'%f(allk),' answered-subset: %d/%d'%f(sub),' rest: %d/%d'%f(rest))
import subprocess
# multiple rows per index in bare file?
import collections,json
c=collections.Counter(json.loads(l)['index'] for l in open(R+'vi144_native_gpt61sol_bare/predictions.jsonl'))
print('indices with >1 row',sum(1 for v in c.values() if v>1))
