"""One-off (2026-11-19): put back into runs/ what the paper's analysis reads but this VM lacks: the Gemini 4 Carbon
runs (made on the second VM) and the DeepSeek Perception-as-Text agent sessions whose local copies were removed.
Existing local files are never overwritten."""
import os
os.environ.setdefault('HF_TOKEN', open(os.path.expanduser('~/.secrets/hf.env')).read().split("'")[1])
from huggingface_hub import snapshot_download
R = '/mnt/video/visual_reasoning/runs'; STAGE = R + '/_hf_restore_20261119'
full = {'video_index_native': ['vi144_native_carbon_v5', 'vi144_native_carbon_bare'],
        'vstat': ['vstat_ytnum100_native_carbon_v5', 'vstat_ytnum100_native_carbon_bare', 'vstat_selfrec100_native_carbon_bare']}
sessions = {'video_index': ['vi144_vtools_v05'], 'vstat': ['vstat_ytnum100_vtools_v05_01', 'vstat_yt86_vtools_v05_01', 'vstat50_vtools_v05_01']}
pats = [f'{g}/{n}/*' for g, ns in full.items() for n in ns] + [f'{g}/{n}/**' for g, ns in full.items() for n in ns]
pats += [f'{g}/{n}/traces/*/session.jsonl' for g, ns in sessions.items() for n in ns]
snapshot_download('dl3533/vt-harness-runs', repo_type='dataset', local_dir=STAGE, allow_patterns=pats, max_workers=16)
for g, ns in list(full.items()) + list(sessions.items()):
    for n in ns:
        src = f'{STAGE}/{g}/{n}'
        for dp, _, fs in os.walk(src):
            for f in fs:
                dst = R + '/' + n + dp[len(src):] + '/' + f
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True); os.link(dp + '/' + f, dst)
        print('restored', n, flush=True)
print('RESTORE DONE', flush=True)
