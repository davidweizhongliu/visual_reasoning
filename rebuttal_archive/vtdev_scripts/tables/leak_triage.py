"""Summarize runs/_leak_audit_final.log: per model/arm counts of each flag kind, and every NETWORK / GIT / DATA? flag
(those are the ones that can mean a leak; PATH/NAME without DATA? are listed only as counts)."""
import re, sys, collections
L = open('/mnt/video/visual_reasoning/runs/_leak_audit_final.log', errors='ignore').read().splitlines()
cur = None; per = collections.defaultdict(collections.Counter); keep = []
for i, l in enumerate(L):
    m = re.match(r'===== (\S+) (\S+) (\S+): (\d+) sessions.*?(\d+) tool calls', l)
    if m:
        cur = (m.group(1), m.group(2), m.group(3)); per[cur[:2]]['sessions'] += int(m.group(4)); per[cur[:2]]['calls'] += int(m.group(5)); continue
    m = re.match(r'  (\S+) (NETWORK|GIT|PATH|NAME)\s+\[(.*?)\] <(.*?)> (.*)', l)
    if m and cur:
        res = L[i + 1] if i + 1 < len(L) else ''
        data = 'DATA?' in res
        per[cur[:2]][m.group(2)] += 1; per[cur[:2]]['DATA?'] += data
        if m.group(2) in ('NETWORK', 'GIT') or data:
            keep.append((cur, m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)[:160], res.strip()[:200]))
for k, c in sorted(per.items()): print(k, dict(c))
print('\n--- NETWORK / GIT / DATA? flags:', len(keep))
for x in keep: print(x)
