# Perception-as-Text: the `vt` harness

Code, data pointers and run records for *Perception-as-Text: An Agent-Computer Interface for Video Reasoning*. An agent
answers questions about a video in its own command-line interface (dsh, Gemini CLI or Codex); the harness adds a `vt`
command whose specialist models report measurements as text, an overview of the video prepared before the agent
starts, and a consistency check after its answer. How the pieces fit together: [docs/DESIGN.md](docs/DESIGN.md).

There are two ways to reproduce the paper:

| | What you get | Needs | Time |
|---|---|---|---|
| **A. Recompute the numbers** | every table and test in the paper and supplement, from the released runs | `uv`, a Hugging Face login | ~30 min |
| **B. Rerun the agents** | new runs of any model, set and arm | Linux, NVIDIA GPU, API keys (below) | hours per run |

Everything below runs from the repository root.

## A. Recompute every number in the paper

```bash
bash harness/download.sh tables      # dataset metadata + the reported runs' scores and session logs (no videos)
bash scripts/reproduce_tables.sh     # writes results/tables.txt and checks it against results/expected_tables.txt
```

- Needs only [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`) and a Hugging Face
  login (`HF_TOKEN=...`, or `uvx hf auth login`) with access to `Video-Index/Video-Index-v1-1` and to the runs repo
  (`VT_RUNS_REPO`, default `dl3533/vt-harness-runs`). No install step, no GPU, no model API keys.
- `results/tables.txt` lists, per script: Tables 1 and 3 and the per-model tests (`main_results.py`), Table 2
  (`tasks.py`), Table 4 and tool-use rates (`tool_use.py`), the held-out test (`heldout.py`), Table 5
  (`overlays.py`), the supplement's Table 6 intervals (`table6_cis.py`), and the analyses without the consistency
  check and with a question-level tool-use split (`check_and_split.py`). All tests are seeded, so the output is
  identical on every machine.
- The numbers include the corrections in the supplement's errata (two leaked answers count as wrong:
  `LEAKED` in `scripts/analysis/common.py`). `scripts/analysis/leak_audit.py` reruns the leakage audit over the same
  session logs.

## B. Rerun the agents

### 1. Install (once)

```bash
bash harness/install.sh          # tool environment (torch, SAM 3, MoGe, ...), the agent's Python, the dsh agent CLI
bash harness/install_native.sh   # Gemini CLI 0.57.0 / 0.64.0 and Codex 0.154.0, pinned and patched (Gemini/GPT runs)
```

Needs on PATH: `ffmpeg`, `bwrap` (bubblewrap), `uv`, `node`/`npm`, `git`, and an NVIDIA driver with CUDA 12.8
(Ubuntu: `sudo apt install ffmpeg bubblewrap git`, Node from nvm, uv from astral.sh). Agents run in a bubblewrap
sandbox, which needs unprivileged user namespaces (Ubuntu 24.04:
`sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0`).

### 2. Download (once)

```bash
bash harness/download.sh         # tool models, Video-Index (with videos), VSTAT, HSS; ~65 GB
bash harness/install_native.sh   # again, now that Video-Index is there: extracts the leaderboard prompts
```

Hugging Face access to the gated `facebook/sam3`, `Video-Index/Video-Index-v1-1` and `ScaleAI/HSS` is needed.
VSTAT's YouTube clips are fetched from YouTube with VSTAT's own downloader and redaction script, for the questions in
the frozen samples only; sources that have become private or removed since 2026-11-11 cannot be fetched (the script
lists them).

### 3. API keys

- **DeepSeek** (DeepSeek-V4.1-Flash-1017 in dsh): `DEEPSEEK_API_KEY`.
- **Gemini and GPT** (in Gemini CLI and Codex): the runs went through Kaggle's model proxy, `MODEL_PROXY_URL` and
  `MODEL_PROXY_API_KEY` (`harness/native.py` does not call the providers' APIs directly).

Keep keys in files outside the repository (e.g. `~/.secrets/*.env`, hidden from agents by the sandbox) and `source`
them; the agent CLI needs its key in its environment, so use keys made for these runs.

### 4. Run

Seed the runner's cache with the question plans the reported runs used (the overview passes are then the same):

```bash
mkdir -p runs/_cache && cp harness/question_plans.json runs/_cache/question_plan.json
```

**DeepSeek-V4.1-Flash-1017** (`harness/run_eval.py`; one-hour limit per question, as in the paper):

```bash
cd harness
V5="--vtools --overview --origins --reconcile --speech-overview"         # Perception-as-Text
# Video-Index, Perception-as-Text | baseline | overlays (Table 5)
.venv/bin/python run_eval.py --dataset ../datasets/video_index_v1_1 --all --name vi_text $V5 --workers 8
.venv/bin/python run_eval.py --dataset ../datasets/video_index_v1_1 --all --name vi_base --workers 8
.venv/bin/python run_eval.py --dataset ../datasets/video_index_v1_1 --all --name vi_ovl  $V5 --observation overlay --workers 8
# VSTAT: the same with --dataset ../datasets/vstat and a frozen sample
.venv/bin/python run_eval.py --dataset ../datasets/vstat --name ytnum_text $V5 --workers 8 \
    $(python3 ../scripts/evaluation/sample_args.py vstat_youtube_numeric100)
```

**Gemini and GPT** (`harness/native.py`, the Video-Index leaderboard protocol; no time limit):

```bash
cd harness
# --v5 adds Perception-as-Text; without it, the baseline. --observation overlay: the overlay arm (with --v5).
.venv/bin/python native.py --agent gemini --model gemini-4-argon --name vi_argon_text --v5 --all --workers 8
.venv/bin/python native.py --agent codex  --model gpt-6.1-sol --name ytnum_sol_base \
    --bench vstat --sample vstat_youtube_numeric100 --workers 8
NATIVE_GEMINI_CLI=064 .venv/bin/python native.py --agent gemini --model gemini-4-hydrogen --nudge \
    --name selfrec_hydrogen_text --v5 --bench vstat --sample vstat_selfrecorded100 --workers 8
```

| Model | Agent / CLI | Extra flags (both arms) |
|---|---|---|
| DeepSeek-V4.1-Flash-1017 | `run_eval.py` (dsh 0.2.1-rc.2) | |
| Gemini 4 Argon | `native.py --agent gemini --model gemini-4-argon` | (Gemini CLI 0.57.0, chosen automatically) |
| Gemini 3.8 / 3.6 Flash | `--model gemini-3.8-flash` / `gemini-3.6-flash` | (0.64.0, chosen automatically) |
| Gemini 4 Hydrogen / Carbon | `--model gemini-4-hydrogen` / `gemini-4-carbon` | `--nudge`, `NATIVE_GEMINI_CLI=064` |
| GPT-6.1 Sol / Terra | `native.py --agent codex --model gpt-6.1-sol` / `gpt-6.1-terra` | |

Sets: Video-Index `--all`; VSTAT `--bench vstat --sample` `vstat_youtube_numeric100`, `vstat_youtube100`,
`vstat_selfrecorded100`, or the held-out `vstat_youtube_numeric_heldout393`. Runs go to `runs/<name>/` and resume
when restarted with the same `--name`. Gemini 3.8/3.6 Flash and Argon's Video-Index baselines in the paper are the
leaderboard's official runs, read from Video-Index's own trace archives.

**Score a run:** `harness/.venv/bin/python harness/score.py runs/<name>` (accuracy; VSTAT exact match and MRA).
To put your runs into the paper's tables, give them the reported runs' names (see `scripts/analysis/common.py`).

What is pinned: Python packages, agent CLI versions, every model revision (`harness/models.json`), dataset revisions,
and the question plans. What is not: the served models behind the API names, and sampling. Agent runs are noisy (two
baseline DeepSeek runs on Video-Index disagreed on 23 of 144 questions), so a rerun lands near, not on, a reported
number.

## Layout

| Path | What |
|---|---|
| `harness/run_eval.py` | runner for dsh: sandbox, `vt` servers, overview, agent turn, consistency check |
| `harness/native.py` | runner for Gemini CLI and Codex, reusing `run_eval.py`'s sandbox, overview and check |
| `harness/vtools/`, `harness/bin/vt` | the `vt` commands (`vt --help` is what the agent reads) and the GPU server |
| `harness/vtools/observe.py`, `harness/bin_sealed/` | the overlay arm (`--observation overlay`): measurements drawn on frames, sealed client |
| `harness/prompt_vtools.txt`, `harness/agent/` | the paragraph added to the agent's prompt; sandbox and agent configuration |
| `harness/install*.sh`, `download.sh`, `score.py` | install, download, score |
| `scripts/analysis/` | every table and test in the paper (`scripts/reproduce_tables.sh` runs them all) |
| `scripts/evaluation/` | dataset conversion, downloads, frozen samples (`frozen_samples/*.json`) |
| `scripts/patches/apply_patches.py` | fixes to third-party code (faster-whisper/PyAV; Gemini CLI), applied by the installers |
| `scripts/vm/`, `scripts/runs/` | the setup and queue scripts of the machines the reported runs used (not needed above) |
| `results/expected_tables.txt` | the output `scripts/reproduce_tables.sh` must reproduce |

The flat-tools ablation (the same specialist models as separate model-level commands) is on branch
`ablation-actions`; it is not part of the paper.
