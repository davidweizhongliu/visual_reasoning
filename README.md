# Perception-as-Text: the `vt` harness

Code, data pointers and run records for *Perception-as-Text: An Agent-Computer Interface for Video Reasoning*. An
agent answers questions about a video in its own command-line interface (dsh, Gemini CLI or Codex); the harness adds
a `vt` command whose specialist models report measurements as text, an overview of the video prepared before the
agent starts, and a consistency check after its answer. How the pieces fit together: [docs/DESIGN.md](docs/DESIGN.md).

Only want the paper's numbers? Skip to [Reproduce the tables](#reproduce-the-tables-no-gpu): no GPU, no API keys.

## 1. Download

```bash
git clone https://github.com/davidweizhongliu/visual_reasoning.git
cd visual_reasoning
```

## 2. Install (one command)

### Prerequisites

Two things the install cannot provide, because they are system software:

| Needs | Why | Check | If missing (administrator) |
|---|---|---|---|
| **NVIDIA GPU with a driver supporting CUDA 12.8** (driver 570 or newer) | the `vt` model servers; about 12-16 GB of GPU memory per server | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` prints 570 or higher (the `nvidia-smi` header shows the CUDA version it supports, 12.8 or higher) | install or update the NVIDIA driver |
| **bubblewrap with unprivileged user namespaces** | every agent runs in a sandbox that hides answers, keys and other runs | `bwrap --dev-bind / / --unshare-pid --proc /proc true && echo ok` | `sudo apt install bubblewrap`; on Ubuntu 24.04 also `sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0` |

Plus Linux (x86-64 or ARM64), `git` and internet access. Everything else (uv, Node 26.13.0, an ffmpeg that decodes
H.264) is installed by `install.sh` into `harness/.tools` when the machine lacks it, without administrator rights.

### Install

```bash
bash install.sh                 # everything; add --no-native if you only run DeepSeek
```

This creates the tools' environment `harness/.venv` (torch for CUDA 12.8, SAM 3, MoGe, ...; package in
`harness/pyproject.toml`, exact pins in `harness/requirements-vt.txt`), the agent's own Python `harness/agent-env`
(`harness/requirements-agent.txt`), the pinned dsh agent CLI, and, unless `--no-native`, the pinned and patched
Gemini CLI 0.57.0 / 0.64.0 and Codex 0.154.0. It also creates `config.yaml` from `config.example.yaml`. It checks
both prerequisites and says what to ask for if one is missing; rerunning it is safe and quick.

## 3. Configure

Edit `config.yaml` (gitignored; every option is documented in [config.example.yaml](config.example.yaml)):

| Section | What |
|---|---|
| `paths` | output folder for runs, datasets folder, caches, agent CLI home |
| `keys` | **files** holding your API keys, outside the repository (e.g. `~/.secrets/deepseek.env` with `export DEEPSEEK_API_KEY=...`, `chmod 600`). The keys never go in `config.yaml`. |
| `routes` | Gemini/GPT through Kaggle's model proxy (as in the paper) or GPT through OpenRouter |
| `gpu` | GPUs for the `vt` model servers, servers per GPU |
| `slurm` | run the `vt` model servers as a SLURM job instead (account, partition, QOS, GPUs, time limit); see [below](#vt-servers-on-a-slurm-gpu-node) |
| `cpu`, `run` | threads per process, questions in parallel, time limit per question |
| `sandbox` | extra paths agents must not see |

Keys needed: `DEEPSEEK_API_KEY` for DeepSeek; `MODEL_PROXY_URL` and `MODEL_PROXY_API_KEY` for Gemini and GPT (the
paper's runs went through Kaggle's model proxy), or `OPENROUTER_API_KEY` with `routes.gpt: openrouter`. Agents run in a
sandbox that hides the key files, `config.yaml`, the datasets and other runs. An environment variable that is already
set overrides `config.yaml`. Check what it sets with `./vt-eval config` (key values are never printed).

Then download the data and model weights (once, about 65 GB; Hugging Face access to the gated `facebook/sam3`,
`Video-Index/Video-Index-v1-1` and `ScaleAI/HSS` is needed, e.g. `uvx hf auth login`):

```bash
./vt-eval download
```

VSTAT's YouTube clips are fetched with VSTAT's own downloader and redaction script, for the questions in the frozen
samples only; sources made private or removed since 2026-11-11 cannot be fetched (the script lists them).

## 4. Run

Every evaluation is one command: a model, an arm and a set.

```bash
./vt-eval list                                                     # the models, arms and sets below
./vt-eval run --model deepseek --arm text --set video-index        # a run
./vt-eval run --model argon --arm overlay --set vstat-mc --dry-run # print the command it would run
./vt-eval run --model sol --arm base --set vstat-numeric -- --index 34 --index 38   # only some questions
./vt-eval score video-index_deepseek_text                          # accuracy; VSTAT exact match and MRA
```

Runs go to `<paths.runs>/<set>_<model>_<arm>/` (or `--name`) and resume when restarted with the same name.

| Arm (`--arm`) | What the agent gets |
|---|---|
| `base` | baseline: its own CLI and shell only |
| `text` | **Perception-as-Text**: `vt` (measurements as text), the prepared overview, the consistency check |
| `overlay` | ablation: the same measurements drawn on frames instead of returned as text |
| `flat` | ablation: the same models as 13 flat model-level commands with raw outputs (DeepSeek only) |

| Model (`--model`) | Paper name | Agent CLI |
|---|---|---|
| `deepseek` | DeepSeek-V4.1-Flash-1017 | dsh 0.2.1-rc.2 (`harness/run_eval.py`) |
| `argon`, `gem38flash`, `gem36flash` | Gemini 4 Argon, Gemini 3.8 / 3.6 Flash | Gemini CLI (`harness/native.py`) |
| `hydrogen`, `carbon` | Gemini 4 Hydrogen / Carbon | Gemini CLI 0.64.0, `--nudge` (added automatically) |
| `sol`, `terra` | GPT-6.1 Sol / Terra | Codex |

| Set (`--set`) | Questions |
|---|---|
| `video-index` | Video-Index 1.1, 144 |
| `vstat-numeric`, `vstat-mc`, `vstat-selfrec` | VSTAT YouTube numeric, YouTube multiple choice, self-recorded; 100 each |
| `vstat-heldout` | VSTAT held-out YouTube numeric, 393 |
| `hss` | HSS video subset, 44 (the development set) |

### vt servers on a SLURM GPU node

On a cluster whose GPUs come from a scheduler, run from a login node and let the `vt` model servers run as a SLURM
job (arms `text`, `overlay` and `flat`; `base` needs no GPU):

```bash
./vt-eval run --model deepseek --arm text --set vstat-mc --slurm   # or set slurm.enabled: true in config.yaml
```

The runner and agents stay on the login node, which needs internet for the model APIs. Only the servers go to the GPU
node, which needs no internet: it loads models from the Hugging Face cache and videos from the shared file system,
so both must be on a file system the node mounts. The run waits for the job to start, then uses it. The job is
cancelled when the run ends, or ends at `slurm.time`, so set that longer than the run.

The servers listen on the node's network address and accept only requests carrying a random token made for the run,
which is part of the server address the agents get. The login node must be able to reach compute-node ports. Check
with `sbatch --test-only` which account, partition and QOS starts soonest.

### The paper's experiments

| Experiment | Commands |
|---|---|
| Main results (Tables 1, 3) | `./vt-eval run --model M --arm base` and `--arm text`, for every model `M`, on `video-index`, `vstat-numeric`, `vstat-mc`, `vstat-selfrec` |
| Overlay ablation | `./vt-eval run --model M --arm overlay` for `deepseek`, `argon`, `sol` on the same four sets |
| Flat-tools ablation | `./vt-eval run --model deepseek --arm flat` on the same four sets |
| Held-out replication | `./vt-eval run --model argon --arm base`, `text`, `overlay` with `--set vstat-heldout` |

For example, every DeepSeek arm on Video-Index:

```bash
for arm in base text overlay flat; do ./vt-eval run --model deepseek --arm $arm --set video-index; done
```

Notes:
- Gemini 4 Argon and Gemini 3.8 / 3.6 Flash's Video-Index baselines in the paper are the leaderboard's official runs,
  read from Video-Index's own trace archives; rerunning them is optional.
- The overlay runs made after 2026-11-25 skipped the consistency check (pre-registration amendment 2): add
  `-- --no-check` to match them. Overlay and text arms are compared on the answer before the check turn either way.
- What is pinned: Python packages, agent CLI versions, every model revision (`harness/models.json`), dataset revisions
  and the question plans (`./vt-eval run` seeds them, so the prepared overviews match the paper's). What is not: the
  served models behind the API names, and sampling. Agent runs are noisy (two baseline DeepSeek runs on Video-Index
  disagreed on 23 of 144 questions), so a rerun lands near, not on, a reported number.
- To put your runs into the paper's tables, give them the reported runs' names (`--name`; see
  `scripts/analysis/common.py`).

## Reproduce the tables (no GPU)

Every table and test in the paper and supplement, from the released runs (on Hugging Face:
`dl3533/vt-harness-runs`). Needs only [uv](https://docs.astral.sh/uv/) and a Hugging Face login with access to
`Video-Index/Video-Index-v1-1` and the runs repo; no install step, no GPU, no API keys. About 30 minutes.

```bash
bash harness/download.sh tables      # dataset metadata + the reported runs' scores and session logs (no videos)
bash scripts/reproduce_tables.sh     # writes results/tables.txt and checks it against results/expected_tables.txt
```

`results/tables.txt` lists, per script: Tables 1 and 3 and the per-model tests (`main_results.py`), Table 2
(`tasks.py`), Table 4 and tool-use rates (`tool_use.py`), the held-out test (`heldout.py`), Table 5 (`overlays.py`),
the supplement's Table 6 intervals (`table6_cis.py`), and the analyses without the consistency check and with a
question-level tool-use split (`check_and_split.py`). All tests are seeded, so the output is identical on every
machine. The numbers include the corrections in the supplement's errata (two leaked answers count as wrong: `LEAKED`
in `scripts/analysis/common.py`); `scripts/analysis/leak_audit.py` reruns the leakage audit.

## Layout

| Path | What |
|---|---|
| `install.sh`, `config.example.yaml`, `vt-eval` | install, configuration, the one command for every run |
| `harness/run_eval.py` | runner for dsh: sandbox, `vt` servers, overview, agent turn, consistency check |
| `harness/native.py` | runner for Gemini CLI and Codex, reusing `run_eval.py`'s sandbox, overview and check |
| `harness/vt_eval.py`, `harness/config.py` | `vt-eval`'s model / arm / set presets, and `config.yaml` -> environment |
| `harness/vtools/`, `harness/bin/vt` | the `vt` commands (`vt --help` is what the agent reads) and the GPU server |
| `harness/vtools/observe.py`, `harness/bin_sealed/` | overlay ablation: measurements drawn on frames, sealed client |
| `harness/vtools/vm.py`, `harness/bin_tools/` | flat-tools ablation: the models as flat commands, sealed client |
| `harness/prompt_vtools.txt`, `prompt_tools.txt`, `agent/` | the paragraph added to the agent's prompt; sandbox and agent configuration |
| `harness/install*.sh`, `download.sh`, `score.py`, `native_cli_pins/` | installers, downloads, scoring, pinned agent CLIs |
| `scripts/analysis/` | every table and test in the paper (`scripts/reproduce_tables.sh` runs them all) |
| `scripts/evaluation/` | dataset conversion, downloads, frozen samples (`frozen_samples/*.json`) |
| `scripts/patches/apply_patches.py` | fixes to third-party code (faster-whisper/PyAV; Gemini CLI), applied by the installers |
| `docs/` | design notes, the check turn, pre-registrations and rebuttal results |
| `archive/` | the setup and queue scripts of the machines the reported runs used (provenance; not needed above) |
