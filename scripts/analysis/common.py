"""Shared inputs, run mapping and scoring rules for the analysis scripts (scripts/analysis/*.py).

The reported analysis covers three models (DeepSeek V4.1 Flash, GPT-6.1 Sol, Gemini 4 Argon) x five arms (Bare, Text,
Overlay, Flat tools, Video plan), every arm with plans written by the model itself, on the main 444 questions
(Video-Index v1.1, 144; VSTAT YouTube numeric, YouTube multiple choice and self-recorded, 100 each); see
docs/REBUTTAL_RESULTS_20261207.md. Sol and Argon also have two reference columns from earlier runs that used DeepSeek's
cached plans (REF_ARMS); they are shown, never tested. Every other run on Hugging Face (other models, the held-out set,
earlier DeepSeek-plan arms) is outside the reported analysis.

Reads local files only (override the locations with environment variables):
  VT_RUNS      run folders, one per run (default runs/ in this repository; harness/download.sh tables fills it with
               each run's predictions.jsonl and run.json, see fetch_runs.py)
  VT_DS_BARE   DeepSeek's per-question Video-Index bare result (our own run, not the leaderboard) (default <VT_RUNS>/bare/, as downloaded)
  datasets/video_index_v1_1  Video-Index questions (capability labels, index_map.json) and the leaderboard's
               gemini-4-argon trace archive (Argon's official Video-Index result)

Scoring (as in the results doc):
  - per question, the first valid row (no error, an answer); else the first row. A row whose error is an oversized
    request ("input token count exceeds") is final: it counts as answered-and-wrong and a later row does not replace it.
  - questions ruled wrong (scoring_inputs/oversize_wrong.json: Gemini context overflow) score 0 whatever was answered.
  - the scored answer is first_answer (the answer before the check turn, for runs that had one), else prediction.
  - multiple choice: first letter of the answer vs. the gold letter. Numeric: last integer, exact match and VSTAT's
    official MRA (harness/score.py). Pooled rows: MCQ exact, numeric MRA.
  - a row with an error or no answer scores 0; a missing question scores 0. No time limit.
  - Video-Index Bare for Argon: the official leaderboard result, not our run. DeepSeek: our own bare run (VT_DS_BARE).
    Sol: our own run with the leaderboard's protocol.
"""
import csv
import json
import os
import sys
import tarfile
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get('VT_RUNS', f'{ROOT}/runs')
DS_BARE = os.environ.get('VT_DS_BARE', f'{RUNS}/bare/vidx_bare_deepseek_per_question.csv')
VI_DIR = f'{ROOT}/datasets/video_index_v1_1'
sys.path.insert(0, f'{ROOT}/harness')
from score import _extract_last_integer, _numeric_mra  # noqa: E402  (VSTAT's official numeric scoring)

MODELS = ['deepseek', 'gpt61sol', 'argon']
NAME = dict(deepseek='DeepSeek V4.1 Flash (dsh)', gpt61sol='GPT-6.1 Sol (Codex CLI)', argon='Gemini 4 Argon (Gemini CLI)')
SHORT = dict(deepseek='DeepSeek', gpt61sol='Sol', argon='Argon')
ARMS = ['Bare', 'Text', 'Overlay', 'Flat tools', 'Video plan']
REF_ARMS = ['Text (DeepSeek plans)', 'Overlay (DeepSeek plans)']   # Sol and Argon only; reference, not tested
MAIN_ARM = dict(deepseek='Text', gpt61sol='Text', argon='Overlay')
SETS = [('vi144', 'VI'), ('vstat_ytnum100', 'YT numeric'), ('vstat_yt100', 'YT MCQ'), ('vstat_selfrec100', 'Self-recorded')]
VSTAT = [s for s, _ in SETS[1:]]

# Run folders per (model, arm); '{s}' is the set. Several folders = one run split over routes (Sol: Kaggle proxy, then
# OpenRouter `_or`; Argon Text: the Video-Index q14 rerun through Vertex AI), read in this order.
_DS = {'Bare': (None, ['{s}_bare_01']),
       'Text': (['vi144_vtools_v05'], ['{s}_vtools_v05_01']),
       'Overlay': (['vi144_vtools_v05ovl_02'], ['{s}_v05ovl_01']),
       'Flat tools': (['vi144_vtools_v05models_03'], ['{s}_v05models_01']),
       'Video plan': (['vi144_vtools_v05planagent_01'], ['{s}_v05planagent_01'])}
_SOL = {'Bare': ['_bare'], 'Text': ['_v5ownplan', '_v5ownplan_or'], 'Overlay': ['_ovlownplan', '_ovlownplan_or'],
        'Flat tools': ['_flatown', '_flatown_or'], 'Video plan': ['_vplanown', '_vplanown_or'],
        'Text (DeepSeek plans)': ['_v5'], 'Overlay (DeepSeek plans)': ['_ovl']}
_ARGON = {'Bare': None, 'Text': ['_v5ownplan'], 'Overlay': ['_ovlownplan'], 'Flat tools': ['_flatown_ovl'],
          'Video plan': ['_vplanown_ovl'], 'Text (DeepSeek plans)': ['_v5'], 'Overlay (DeepSeek plans)': ['_ovl']}


def arms(m):
    return ARMS + (REF_ARMS if m != 'deepseek' else [])


def run_names(m, s, a):
    """Run folders of model m, set s, arm a; None where the official leaderboard result is used instead."""
    if m == 'deepseek':
        vi, vs = _DS[a]
        return vi if s == 'vi144' else [x.format(s=s) for x in vs]
    if m == 'gpt61sol':
        return [f'{s}_native_gpt61sol{x}' for x in _SOL[a]]
    if a == 'Bare':
        return None if s == 'vi144' else [f'{s}_native_argon_bare']
    names = [f'{s}_native_argon{x}' for x in _ARGON[a]]
    if a == 'Text' and s == 'vi144':
        names.append('vi144_native_argon_v5ownplan_vertex')   # q14 rerun (its first session ended on an API error)
    return names


def all_runs():
    """Every run folder the scripts read, in a stable order."""
    out = []
    for m in MODELS:
        for a in arms(m):
            for s, _ in SETS:
                for n in run_names(m, s, a) or []:
                    if n not in out:
                        out.append(n)
    return out


def hf_group(name):
    """Folder of the run in the Hugging Face runs repo."""
    if name.startswith('vi144_vtools'):
        return 'video_index'
    return 'video_index_native' if name.startswith('vi144_native') else 'vstat'


# Ruling of 2026-12-06: Gemini context overflow counts as wrong and was not rerun; any later answer is ignored.
OVERSIZE = {k: set(v) for k, v in json.load(open(f'{HERE}/scoring_inputs/oversize_wrong.json')).items()
            if not k.startswith('_')}


def valid(r):
    return r is not None and not r.get('error') and bool(r.get('prediction') or r.get('first_answer'))


def load(names):
    """question index -> scored row, over one or more run folders (see the scoring rules above)."""
    rows = {}
    for n in names:
        p = f'{RUNS}/{n}/predictions.jsonl'
        if not os.path.exists(p):
            sys.exit(f'run {n} not found in {RUNS} (bash harness/download.sh tables)')
        for line in open(p):
            r = json.loads(line)
            k = int(r['index'])
            ok = valid(r) or 'input token count exceeds' in str(r.get('error'))   # an oversized request is final
            if k not in rows or (ok and not rows[k][1]):
                rows[k] = (r, ok)
    for n in names:
        for k in OVERSIZE.get(n, ()):
            if k in rows:
                rows[k] = (dict(rows[k][0], prediction=None, first_answer=None, error='oversize: context overflow (ruling)'), False)
    return {k: v[0] for k, v in rows.items()}


def score(r):
    """(exact, MRA) of one row; MCQ: both = letter match. 0 for an error or a missing row."""
    if not r or r.get('error'):
        return 0.0, 0.0
    p = r.get('first_answer') if r.get('first_answer') is not None else r.get('prediction')
    g = r['answer']
    if r['answer_type'] == 'mcq':
        e = float(str(p).strip().upper()[:1] == str(g).strip().upper()[:1]) if p else 0.0
        return e, e
    pi = _extract_last_integer(str(p)) if p is not None else None
    gi = _extract_last_integer(str(g))
    e = float(pi is not None and pi == gi)
    try:
        mra = _numeric_mra(pi, gi) if pi is not None else 0.0
    except Exception:
        mra = 0.0
    return e, mra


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


def leaderboard(lb_name):
    """Official leaderboard correctness per question (Video-Index trace archive)."""
    _, im = vi_items()
    with tarfile.open(f'{VI_DIR}/traces/{lb_name}.tar.gz') as t:
        res = [json.load(t.extractfile(x)) for x in t
               if x.isfile() and len(x.name.split('/')) == 3 and x.name.endswith('/result.json')]
    assert len(res) == 144, (lb_name, len(res))
    return {im[x['item_id']]: bool(x.get('correct')) for x in res}


def deepseek_vi_bare():
    """DeepSeek's per-question Video-Index bare result: our own run, not the leaderboard (the file numbers the 150
    questions of a pre-release version)."""
    keep = [r for r in csv.DictReader(open(DS_BARE)) if int(r['index']) not in {72, 73, 74, 75, 100, 150}]
    assert len(keep) == 144
    return {k: r['bare1_correct'] == '1' for k, r in enumerate(keep, 1)}


# ---------------- per-model data ----------------
class Model:
    """All arms of one model: per-question (exact, MRA) scores over the 444 questions, answered counts."""

    def __init__(self, m, with_ref=True):
        self.m, self.arms = m, (arms(m) if with_ref else ARMS)
        self.rows = {(s, a): (load(run_names(m, s, a)) if run_names(m, s, a) is not None else None)
                     for s, _ in SETS for a in self.arms}
        self.keys = {s: list(range(1, 145)) if s == 'vi144' else sorted(self.rows[(s, 'Text')]) for s, _ in SETS}
        assert all(len(self.keys[s]) == 100 for s in VSTAT), (m, {s: len(v) for s, v in self.keys.items()})
        self.items = [(s, k) for s, _ in SETS for k in self.keys[s]]
        self.official = None
        if m == 'deepseek':
            self.official = deepseek_vi_bare()
        elif m == 'argon':
            self.official = leaderboard('gemini-4-argon')

    def value(self, s, a, k, metric):
        """metric 0 = exact, 1 = MRA (MCQ: exact)."""
        if s == 'vi144' and a == 'Bare' and self.official is not None:
            return float(self.official[k])
        return score(self.rows[(s, a)].get(k))[metric]

    def answered(self, a):
        n = 0
        for s, _ in SETS:
            if self.rows[(s, a)] is None:
                n += len(self.keys[s])
            else:
                n += sum(valid(self.rows[(s, a)].get(k)) for k in self.keys[s])
        return n


if __name__ == '__main__' and sys.argv[1:] == ['--list-runs']:
    for n in all_runs():
        print(f'{hf_group(n)}/{n}')
