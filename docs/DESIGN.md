# Design of the `vt` harness

How the code that produced the paper's runs is organised, and why. For commands, see the [README](../README.md).

## What a run does

One run = one model, one arm, one question set. For each question the runner:

1. **Plans** (Perception-as-Text arms only). One text-only LLM call reads the question, never the video or the answer,
   and names what to prepare: things to track, the moment the question hinges on, whether hands, on-screen text or
   motion matter (`run_eval.question_plan`). Plans are cached per question (`runs/_cache/question_plan.json`); the
   reported runs' plans are in `harness/question_plans.json`.
2. **Prepares the overview** (`run_eval.prepare_overview`): sweep pages over the whole clip, camera motion, a change
   timeline, people and posture, replays, origins, close-ups of the planned moment, a speech transcript, plus the
   passes the plan asks for. Each pass is a `vt` command run by the runner; results go to `./overview/` in the agent's
   workspace as text files and images.
3. **Runs the agent** in its own CLI (dsh, Gemini CLI or Codex) inside a bubblewrap sandbox, with the video, the
   overview and `vt` on its PATH. The agent decides what to call.
4. **Consistency check**: the session is resumed with every measurement the agent received and the overview images
   it never opened, and asked to keep or revise its answer. The answer after this turn is scored; the one before it
   is kept as `first_answer` in `predictions.jsonl`. A session that ended without an answer is resumed once to ask for
   one (`resumed_for_answer`). What the turn changed and why later runs skip it (`--no-check`): [CHECK_TURN.md](CHECK_TURN.md).
5. **Records** the row (`runs/<name>/predictions.jsonl`), the full session (`traces/qNNNN/`) and the configuration with
   a hash of the harness source (`run.json`).

The baseline arm skips 1, 2 and 4 and has no `vt`: it is the agent CLI with the Video-Index leaderboard's prompt and
settings, plus a shell with ffmpeg and Python (OpenCV, NumPy, local Whisper).

## Components

| Piece | Where | Notes |
|---|---|---|
| `vt` commands (23) | `harness/vtools/cli.py` and one module per family (`instances`, `contact`, `motion`, `camera`, `read`, ...) | grouped by what the agent wants to know; each prints text (and saves images) |
| GPU tool server | `harness/vtools/server.py` | one per GPU, outside the sandbox; holds SAM 3, SigLIP 2, MoGe-3, Depth Anything V2, ViTPose, OCR, Whisper; `vt` in the sandbox forwards model calls to it |
| dsh runner | `harness/run_eval.py` | DeepSeek; also provides sandbox, overview, check turn and scoring helpers to `native.py` |
| native-CLI runner | `harness/native.py` | Gemini CLI and Codex; builds prompts from the leaderboard's own (`datasets/lbprompts/`), same overview and check as `run_eval.py` |
| Sandbox | `run_eval.sandbox_cmd` | hides datasets, other runs, secrets, caches; the agent sees only its workspace |
| Scoring | `harness/score.py` | MCQ: letter match; VSTAT numeric: last integer, exact match and VSTAT's MRA |

## Arms and switches

| Arm | dsh (`run_eval.py`) | Gemini / Codex (`native.py`) |
|---|---|---|
| Baseline | no flags | no `--v5` |
| Perception-as-Text | `--vtools --overview --origins --reconcile --speech-overview` | `--v5` |
| Overlays (Table 5) | the above `--observation overlay` | `--v5 --observation overlay` |
| Overlays, rebuttal runs | — | `--v5 --observation overlay --no-check` (branch `native-overlay`) |

**Overlays** (`harness/vtools/observe.py`): every measured value is removed from the text the agent receives (`vt`
outputs and overview files) and drawn on frames instead. The arm is sealed: the agent's `vt` is a standard-library
client (`harness/bin_sealed/`) that sends commands to the server, which draws the overlays; the measuring code and its
environment are hidden from the agent.

## Data

- **Video-Index 1.1**: `Video-Index/Video-Index-v1-1` at a pinned revision, converted to the runner's layout
  (`scripts/evaluation/convert_video_index.py`). Questions are numbered by `index_map.json`. Its `traces/` hold the
  leaderboard's official runs, used as three baselines and as the source of the native prompts.
- **VSTAT**: `nyu-visionx/vstat` at a pinned revision, read as published; YouTube clips fetched with VSTAT's own
  downloader (`scripts/evaluation/download_vstat.py`). The question sets are frozen in
  `scripts/evaluation/frozen_samples/` (seeded draws, recorded with the dataset revision and annotation hash).
- **HSS-44**: the development set (`frozen_samples/hss_video44.json`); not evaluated in the paper.

## Scoring rules

Per question, the first row with an answer and no error (API failures were retried; requests over the proxy's
100 MiB limit count as unanswered and were not rerun). No time limit, except that DeepSeek sessions stop after one
hour. Two answers obtained with leaked answer files count as wrong (`LEAKED` in `scripts/analysis/common.py`; see the
supplement's errata). The one-hour leaderboard rule is reported as a sensitivity check.

## Analysis

`scripts/analysis/common.py` maps each (model, set, arm) to its run and applies the scoring rules; one script per table
or test reads the runs from `runs/` (`VT_RUNS`). `scripts/reproduce_tables.sh` runs them all and compares the output
with `results/expected_tables.txt`. The runs are on Hugging Face; `harness/download.sh tables` fetches what the analysis
needs (scores and session logs) and flattens the repo's benchmark folders into `runs/`.

## History and branches

Each experiment was developed on its own branch so that code in use by running jobs stayed fixed: `native-cli`,
`ablation-observation` (overlays) and their merge `native-overlay` are all merged into `main`. `ablation-actions`
(the same models as flat model-level commands) is not part of the paper and stays separate. `scripts/vm/` and
`scripts/runs/` are the setup and queue scripts of the machines the runs used; deviations from the protocol and fixes
to third-party software are listed in the supplement and in `scripts/patches/apply_patches.py`.
