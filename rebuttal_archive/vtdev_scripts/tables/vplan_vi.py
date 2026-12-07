src=open('vplan_sofar.py').read().split("    A=['Bare'")[0]
exec(src)
OV=['23','30','90','100','134','142']
got=[k for k in keys['vi144'] if k in D[('vi144','Video plan')]]
for a in ['Bare','Text','Overlay','Video plan']:
    print(a, 'on 6 overflow q:', sum(val('vi144',a,k) for k in OV), '/6 | VI excl. overflow (n=%d): %.1f' % (len(got)-6, 100*sum(val('vi144',a,k) for k in got if k not in OV)/(len(got)-6)))
# paired flips vs overlay on VI
w=sum(1 for k in got if val('vi144','Video plan',k)>val('vi144','Overlay',k)); l=sum(1 for k in got if val('vi144','Video plan',k)<val('vi144','Overlay',k))
print('VI vplan vs overlay: vplan-only right', w, '| overlay-only right', l)
