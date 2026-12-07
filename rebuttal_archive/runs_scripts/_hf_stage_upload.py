import os, time
from huggingface_hub import HfApi
api = HfApi()
repo = 'dl3533/vt-harness-runs'
info = api.repo_info(repo, repo_type='dataset')
assert info.private or info.gated, 'repo is neither private nor gated: stopping'
print('repo private:', info.private, 'gated:', info.gated, flush=True)
parts = ['README.md', 'bare'] + [f'{d}/{x}' for d in ('hss44', 'video_index') for x in sorted(os.listdir(f'_hf_stage/{d}'))]
done = set(open('_hf_upload.done').read().split()) if os.path.exists('_hf_upload.done') else set()
for p in parts:
    if p in done:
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
            open('_hf_upload.done', 'a').write(p + '\n')
            break
        except Exception as e:
            print(f'retry {p}: {type(e).__name__}: {str(e)[:300]}', flush=True)
            time.sleep(30)
    else:
        print(f'FAILED {p}', flush=True)
print('UPLOAD DONE', flush=True)
