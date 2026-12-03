#!/usr/bin/env python3
"""Re-push Gemini 3.8 Flash v5 to HF after its 43 Whisper redos (the user, 2026-11-14). Waits until the queue lists
the run in _queue_done.txt, stages it (hard links; files with a key are redacted copies), replaces the 43 trace folders
on HF (no stale files left in them), uploads the old versions under _broken_whisper_20261114/, updates the README row,
and verifies every file size.  python3 runs/_hf_repush_gem38flash.py   (tmux window hf_flash)"""
import os as _os
if not _os.environ.get('HF_TOKEN') and _os.path.exists(_os.path.expanduser('~/.secrets/hf.env')):   # token lives in ~/.secrets (2026-11-15)
    _os.environ['HF_TOKEN'] = open(_os.path.expanduser('~/.secrets/hf.env')).read().split("'")[1]
import glob
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

R = Path('/mnt/video/visual_reasoning/runs')
RUN = 'vi144_native_gem38flash_v5'
BASE = f'video_index_native/{RUN}'
PY = '/mnt/video/visual_reasoning/harness/.venv/bin/python'

while RUN not in (R / '_queue_done.txt').read_text().split() if (R / '_queue_done.txt').exists() else True:
    time.sleep(120)
print('redo finished', time.strftime('%H:%M UTC'), flush=True)

redo = json.load(open(R / RUN / '_broken_whisper_20261114' / 'redo_indices.json'))
rows = {}
for line in open(R / RUN / 'predictions.jsonl'):
    x = json.loads(line)
    if x['index'] not in rows or not x.get('error'):
        rows[x['index']] = x
right = sum(bool(x.get('correct')) for x in rows.values())
na = sorted(i for i, x in rows.items() if not x.get('prediction'))
late = sorted(i for i, x in rows.items() if (x.get('wall_seconds') or 0) > 3600)
print(f'score {right}/144, no answers {na}, over 3600 s {late}', flush=True)

stage = R / '_hf_stage' / 'video_index_native' / RUN
shutil.rmtree(stage, ignore_errors=True)
stage.mkdir(parents=True)
subprocess.run(['cp', '-al', str(R / RUN / 'predictions.jsonl'), str(R / RUN / 'run.json'), str(R / RUN / 'traces'),
                str(R / RUN / '_broken_whisper_20261114'), str(stage)], check=True)
shutil.copy2(R / f'{RUN}.log', R / '_hf_stage' / 'video_index_native' / f'{RUN}.log')
keys = set()
for f in [Path.home() / '.secrets/kaggle.env', Path.home() / '.secrets/deepseek.env',
          *Path.home().glob('.secrets/kaggle.env.expired-*')]:
    keys |= set(re.findall(r"KEY='?([^'\s]+)'?", f.read_text()))
pat = re.compile(r'((?:[A-Z_]*(?:KEY|TOKEN|SECRET))=)[^\s"\\]+')
fixed = 0
for p in [*stage.rglob('*'), R / '_hf_stage' / 'video_index_native' / f'{RUN}.log']:
    if not p.is_file() or p.stat().st_size > 300_000_000:
        continue
    try:
        s = p.read_text(errors='strict')
    except Exception:
        continue
    if any(k in s for k in keys):
        for k in keys:
            s = s.replace(k, '<REDACTED>')
        s = pat.sub(r'\1<REDACTED>', s)
        p.unlink()                                   # staged file is a hard link: never edit the original
        p.write_text(s)
        fixed += 1
left = sum(1 for p in stage.rglob('*') if p.is_file() and p.stat().st_size < 300_000_000
           and any(k in p.read_text(errors='ignore') for k in keys))
print(f'redacted {fixed} staged files; files still containing a key: {left}', flush=True)
assert left == 0

readme = (R / '_hf_README.md').read_text()
readme = re.sub(r'(\| `video_index_native/vi144_native_gem38flash_v5` \| Gemini 3\.8 Flash, Gemini CLI 0\.64\.0, v5 \| )[^\n]*',
                lambda m: m.group(1) + f"{right}/144 (leaderboard bare: 54/144); "
                + (f"no answers: q{', q'.join(map(str, na))}" if na else 'no unanswered questions')
                + "; the 43 questions that hit our agent environment's broken faster-whisper (PyAV 19 incompatibility) "
                  "were redone after the fix; the earlier results and traces are in `_broken_whisper_20261114/` |", readme)
(R / '_hf_README.md').write_text(readme)
shutil.copy2(R / '_hf_README.md', R / '_hf_stage' / 'README.md')

from huggingface_hub import HfApi                    # noqa: E402
api = HfApi()
info = api.repo_info('dl3533/vt-harness-runs', repo_type='dataset')
assert info.private or info.gated, 'repo is neither private nor gated: stopping'
for attempt in range(5):
    try:
        api.upload_folder(repo_id='dl3533/vt-harness-runs', repo_type='dataset', folder_path=str(stage),
                          path_in_repo=BASE, delete_patterns=[f'traces/q{i:04d}/*' for i in redo],
                          commit_message=f'{RUN}: 43 questions redone after the faster-whisper fix')
        api.upload_file(repo_id='dl3533/vt-harness-runs', repo_type='dataset',
                        path_or_fileobj=str(R / '_hf_stage' / 'video_index_native' / f'{RUN}.log'),
                        path_in_repo=f'{BASE}.log', commit_message=f'{RUN}.log')
        api.upload_file(repo_id='dl3533/vt-harness-runs', repo_type='dataset',
                        path_or_fileobj=str(R / '_hf_stage' / 'README.md'), path_in_repo='README.md',
                        commit_message='README: Gemini 3.8 Flash v5 after the faster-whisper redo')
        break
    except Exception as e:  # noqa: BLE001
        print('retry:', type(e).__name__, str(e)[:200], flush=True)
        time.sleep(60)
hf = {f.path[len(BASE) + 1:]: f.size for f in api.list_repo_tree('dl3533/vt-harness-runs', repo_type='dataset',
                                                                path_in_repo=BASE, recursive=True)
      if getattr(f, 'size', None) is not None}
local = {str(p.relative_to(stage)): p.stat().st_size for p in stage.rglob('*') if p.is_file()}
miss = [k for k, v in local.items() if hf.get(k) != v]
extra = [k for k in hf if k not in local]
print(f'VERIFY: local {len(local)}, on HF {len(hf)}, missing or different {len(miss)} {miss[:3]}, '
      f'on HF but not local {len(extra)} {extra[:3]}', flush=True)
print('REPUSH DONE', flush=True)
