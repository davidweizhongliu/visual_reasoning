"""Upload staged parts (paths under _hf_stage/) to the HF runs repo, with retries; parts already in _hf_upload.done are
skipped, except README.md, which is always re-uploaded.
  python _hf_upload_parts.py README.md vstat/vstat50_bare_01 vstat/vstat50_bare_01.log ...
"""
import os as _os
if not _os.environ.get('HF_TOKEN') and _os.path.exists(_os.path.expanduser('~/.secrets/hf.env')):   # token lives in ~/.secrets (2026-11-15)
    _os.environ['HF_TOKEN'] = open(_os.path.expanduser('~/.secrets/hf.env')).read().split("'")[1]
import os
import sys
import time

from huggingface_hub import HfApi

api = HfApi()
repo = 'dl3533/vt-harness-runs'
info = api.repo_info(repo, repo_type='dataset')
assert info.private or info.gated, 'repo is neither private nor gated: stopping'
done = set(open('_hf_upload.done').read().split()) if os.path.exists('_hf_upload.done') else set()
for p in sys.argv[1:]:
    if p in done and p != 'README.md':
        print(f'skip {p} (already uploaded)', flush=True)
        continue
    for attempt in range(5):
        try:
            t = time.time()
            if os.path.isdir(f'_hf_stage/{p}'):
                api.upload_folder(repo_id=repo, repo_type='dataset', folder_path=f'_hf_stage/{p}', path_in_repo=p,
                                  commit_message=f'add {p}')
            else:
                api.upload_file(repo_id=repo, repo_type='dataset', path_or_fileobj=f'_hf_stage/{p}', path_in_repo=p,
                                commit_message=f'add {p}')
            print(f'ok {p} ({time.time() - t:.0f} s)', flush=True)
            if p != 'README.md':
                open('_hf_upload.done', 'a').write(p + '\n')
            break
        except Exception as e:  # noqa: BLE001
            print(f'retry {p}: {type(e).__name__}: {str(e)[:300]}', flush=True)
            time.sleep(30)
    else:
        print(f'FAILED {p}', flush=True)
print('UPLOAD DONE', flush=True)
