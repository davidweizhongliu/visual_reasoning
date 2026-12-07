"""(2026-11-25: sk- and hf_ patterns require a non-key character before them; Codex encrypted_content blobs
contain "-sk-..." and "_hf_..." by chance.) Scan staged files for credentials: exact values from every secrets file plus common key patterns. Exit 1 on any hit."""
import os,re,glob,sys
vals=set()
for f in glob.glob(os.path.expanduser('~/.secrets/*.env*'))+glob.glob('/mnt/video/vtdev/secrets/*.env*'):  # 2026-12-07: also expired/replaced keys
    for m in re.finditer(r"([A-Za-z_]*)\s*=\s*'?([^'\s]+)'?",open(f).read()):
        v=m.group(2)
        if re.search(r'EXPIR|_TIME$|_URL$',m.group(1)): continue   # 2026-12-07: timestamps/URLs are not secrets (MODEL_PROXY_EXPIRY_TIME tripped the scan)
        if len(v)>=20 and not v.startswith('http'): vals.add(v.encode())
pats=[re.compile(rb'-----BEGIN [A-Z ]*PRIVATE KEY-----'),re.compile(rb'(?<![A-Za-z0-9_\-+/])ya29\.[A-Za-z0-9_\-]{20,}'),re.compile(rb'(?<![A-Za-z0-9_\-+/])AIza[0-9A-Za-z_\-]{35}(?![A-Za-z0-9_\-+/=])'),re.compile(rb'(?i)authorization:\s*bearer\s+(?!vertex-relay)[A-Za-z0-9._\-]{20,}'),re.compile(rb'(?i)x-goog-api-key"?\s*[:=]\s*"?(?!vertex-relay|x\b)[A-Za-z0-9._\-]{20,}'),re.compile(rb'(?<![A-Za-z0-9_\-])AKIA[0-9A-Z]{16}'),re.compile(rb'kaggleweb:[A-Za-z0-9+/=]{20,}'),  # 2026-12-07: + private-key blocks, Google OAuth (ya29.), Google API keys, bearer/api-key headers, AWS
      re.compile(rb'(?<![A-Za-z0-9_\-])sk-[A-Za-z0-9_\-]{20,}'),re.compile(rb'(?<![A-Za-z0-9_\-])hf_[A-Za-z0-9]{20,}'),re.compile(rb'(?<![A-Za-z0-9_\-])gh[pousr]_[A-Za-z0-9]{20,}')]
n=hits=0
for root in sys.argv[1:]:
    for p in ([root] if os.path.isfile(root) else glob.glob(root+'/**/*',recursive=True)):
        if os.path.isdir(p) or p.endswith(('.jpg','.png','.mp4','.jpeg','.webp')): continue
        n+=1; s=open(p,'rb').read()
        if any(v in s for v in vals) or any(q.search(s) for q in pats): hits+=1; print('HIT',p)
print(f'scanned {n} text files against {len(vals)} secret values + key patterns: {hits} hits'); sys.exit(1 if hits else 0)
