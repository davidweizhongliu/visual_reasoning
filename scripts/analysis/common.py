"""Shared inputs and helpers for the paper's analysis scripts (scripts/analysis/*.py).

Reads local files only (override the locations with environment variables):
  VT_RUNS      run folders, one per run (default runs/ in this repository; harness/download.sh tables fills it)
  the Video-Index leaderboard's official trace archives in datasets/video_index_v1_1/traces/ (baselines marked with a
               dagger in Table 1), read in place
  VT_DS_BARE   the DeepSeek bare Video-Index per-question file (default
               /mnt/video/vtdev/secrets/reviews/vidx_bare_deepseek_per_question.csv; also on the HF repo under bare/)
Everything under /mnt/video/vtdev is hidden from agents by the run sandbox (it holds answer-bearing files).

Scoring rules (paper Sec. 4.4): per question, the first row with an answer and no error, else the last row (API failures
are retried; requests over the provider's 100 MiB limit count as unanswered and were not rerun); no time limit.
Video-Index questions are numbered by index_map.json (not test.jsonl line order).
"""
import csv
import json
import os
import sys
import tarfile
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
RUNS = os.environ.get('VT_RUNS', f'{ROOT}/runs')
DS_BARE = os.environ.get('VT_DS_BARE', '/mnt/video/vtdev/secrets/reviews/vidx_bare_deepseek_per_question.csv')
if 'VT_DS_BARE' not in os.environ and not os.path.exists(DS_BARE):   # runs downloaded with download_runs.py
    DS_BARE = f'{RUNS}/bare/vidx_bare_deepseek_per_question.csv'
VI_DIR = f'{ROOT}/datasets/video_index_v1_1'
sys.path.insert(0, f'{ROOT}/harness')
import score  # noqa: E402  (harness/score.py: VSTAT exact match and MRA)
score.LIMIT_S = 10 ** 12   # no time limit

MODELS = ['deepseek', 'gem36flash', 'gem38flash', 'argon', 'carbon', 'hydrogen', 'gpt61sol', 'gpt61terra']
NAME = dict(deepseek='DeepSeek-V4.1-Flash-1017', gem36flash='Gemini 3.6 Flash', gem38flash='Gemini 3.8 Flash',
            argon='Gemini 4 Argon', carbon='Gemini 4 Carbon', hydrogen='Gemini 4 Hydrogen', gpt61sol='GPT-6.1 Sol',
            gpt61terra='GPT-6.1 Terra')
LB_NAME = dict(argon='gemini-4-argon', gem38flash='gemini-3.8-flash', gem36flash='gemini-3.6-flash')


def run_path(name):
    p = f'{RUNS}/{name}'
    if not os.path.exists(f'{p}/predictions.jsonl'):
        sys.exit(f'run {name} not found in {RUNS}')
    return p


def ok(r):
    return r.get('prediction') not in (None, '') and not r.get('error')


# Answers obtained with leaked gold answers count as wrong (the user, 2026-11-20). The leakage audit
# (scripts/analysis/leak_audit.py) found that during the 2026-11-15 redo of Gemini 3.8 Flash's Video-Index run, the agent
# read gold answers from /mnt/video/cache/hf_keyscan (a local copy of the runs repo the sandbox did not hide):
# q64 (grep for the question text printed other runs' predictions with the answer) and q121 (opened another run's
# predictions.jsonl). Both answers were correct.
LEAKED = {'vi144_native_gem38flash_v5': {64, 121}}


def rows(name_or_path):
    p = name_or_path if name_or_path.endswith('.jsonl') else run_path(name_or_path) + '/predictions.jsonl'
    out = {}
    for line in open(p):
        x = json.loads(line)
        i = int(x['index'])
        if i not in out or not ok(out[i]):
            out[i] = x
    for i in LEAKED.get(os.path.basename(os.path.dirname(p)), ()):
        if i in out:
            out[i] = dict(out[i], correct=False, leaked=True)
    return out


def correct(rs):
    return {i: bool(x.get('correct')) for i, x in rs.items()}


def mcnemar(a, b):
    """Exact two-sided McNemar p from the discordant counts."""
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


# ---------------- Video-Index ----------------
def vi_items():
    items = [json.loads(line) for line in open(f'{VI_DIR}/items/test.jsonl')]
    im = json.load(open(f'{VI_DIR}/index_map.json'))
    return items, im


def vi_capability():
    items, im = vi_items()
    return {im[q['item_id']]: q['capability_group'] for q in items}


def leaderboard(model, fill=None):
    """Official leaderboard correctness per question; timed-out questions come from `fill` (our completion run)."""
    _, im = vi_items()
    out = {}
    with tarfile.open(f'{VI_DIR}/traces/{LB_NAME[model]}.tar.gz') as t:
        res = [json.load(t.extractfile(x)) for x in t
               if x.isfile() and len(x.name.split('/')) == 3 and x.name.endswith('/result.json')]
    assert len(res) == 144, (model, len(res))
    for x in res:
        i = im[x['item_id']]
        out[i] = bool(x.get('correct'))
        if fill is not None and x.get('status') == 'timeout':
            out[i] = fill[i]
    return out


def deepseek_vi_bare():
    keep = [r for r in csv.DictReader(open(DS_BARE)) if int(r['index']) not in {72, 73, 74, 75, 100, 150}]
    assert len(keep) == 144
    return {k: r['bare1_correct'] == '1' for k, r in enumerate(keep, 1)}


# Run names per (model, set, arm). Video-Index baselines: leaderboard (Argon, both Flash models), the DeepSeek
# per-question file, our own runs otherwise.
def vi_pair(m):
    ours = {'deepseek': 'vi144_vtools_v05'}.get(m, f'vi144_native_{m}_v5')
    return ours, {'hydrogen': 'vi144_native_hydrogen_bare064', 'deepseek': None}.get(m, f'vi144_native_{m}_bare')


def vi_correct(m):
    """(ours, base) correctness dicts over the 144 Video-Index questions, as in Table 1."""
    ours_name, base_name = vi_pair(m)
    ours = correct(rows(ours_name))
    if m == 'argon':
        base = leaderboard('argon')
    elif m in ('gem38flash', 'gem36flash'):
        base = leaderboard(m, correct(rows(f'vi144_native_{m}_bare_lbtimeouts')))
    elif m == 'deepseek':
        base = deepseek_vi_bare()
    else:
        base = correct(rows(base_name))
    assert len(ours) == 144 and len(base) == 144, (m, len(ours), len(base))
    return ours, base


def vstat_pair(m, s):
    """s in ytnum100, yt100 (YouTube MCQ), selfrec100."""
    if m == 'deepseek':
        return f'vstat_{s}_vtools_v05_01', f'vstat_{s}_bare_01'
    return f'vstat_{s}_native_{m}_v5', f'vstat_{s}_native_{m}_bare'


def selfrec_official(rs):
    """VSTAT's official self-recorded score: (MCQ correct + sum of numeric MRA) / number of questions."""
    num = score.numeric_scores(rs)
    mcq = [bool(x.get('correct')) for i, x in rs.items() if i not in num]
    return 100 * (sum(mcq) + sum(v[0] for v in num.values())) / len(rs)
