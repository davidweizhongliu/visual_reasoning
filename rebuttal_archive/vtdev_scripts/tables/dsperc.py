exec(open('/tmp/claude-1000/s/668411226546/scratchpad/allres.py').read().split("SETS=")[0])
import csv
bare={str(i+1):r for i,r in enumerate(cs)}
per=[k for k in cap if cap[k]=='perception']
print('bare VI',round(100*sum(int(bare[k]['bare1_correct']) for k in cap)/144,1),'perc',round(100*sum(int(bare[k]['bare1_correct']) for k in per)/33,1))
for nm,d in [('text v5','vi144_vtools_v05'),('overlay','vi144_vtools_v05ovl_02'),('video plan','vi144_vtools_v05planagent_01'),('flat tools _03','vi144_vtools_v05models_03'),('no overview','vi144_vtools_v05noov_01')]:
    D=load1(d); print(f"{nm:15s} rows {len(D)} VI {100*sum(s(D,k) for k in cap)/144:.1f} perc {100*sum(s(D,k) for k in per)/33:.1f}")
