# Perception-as-Text: the `vt` harness

Code, data pointers and run records for *Perception-as-Text: An Agent-Computer Interface for Video Reasoning*. An
agent answers questions about a video in its own command-line interface (dsh, Gemini CLI or Codex); the harness adds
a `vt` command whose specialist models report measurements as text, and an overview of the video prepared before the
agent starts from a plan the same model writes from the question. How the pieces fit together:
[docs/DESIGN.md](docs/DESIGN.md). Final results: [docs/REBUTTAL_RESULTS_20261207.md](docs/REBUTTAL_RESULTS_20261207.md)
(read its "Corrections and disclosures" section).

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
| `routes` | how Gemini and GPT are reached: Kaggle's model proxy, OpenRouter, OpenAI's API (GPT) or Vertex AI (Gemini, through a local relay) |
| `gpu` | GPUs for the `vt` model servers, servers per GPU |
| `slurm` | run the `vt` model servers as a SLURM job instead (account, partition, QOS, GPUs, time limit); see [below](#vt-servers-on-a-slurm-gpu-node) |
| `cpu`, `run` | threads per process, questions in parallel, time limit per question |
| `sandbox` | extra paths agents must not see |

Keys needed, by route: `DEEPSEEK_API_KEY` for DeepSeek; `MODEL_PROXY_URL` and `MODEL_PROXY_API_KEY` for Kaggle's model
proxy (`kaggle`, the default for Gemini and GPT); `OPENROUTER_API_KEY` for `openrouter`; `OPENAI_API_KEY` for
`routes.gpt: openai`; for `routes.gemini: vertex`, a Google Cloud service-account key file given to the relay
(`VERTEX_SA_FILE=<key file> python3 archive/runs/_vertex_relay.py 47900`, started before the run; the agents never see
the key). Which routes the reported runs used is listed under [The paper's experiments](#the-papers-experiments).
Agents run in a sandbox that hides the key files, `config.yaml`, the datasets and other runs. An environment variable that is already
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
./vt-eval run --model argon --arm overlay --set vstat-mc --dry-run # print the command it would run (no cost)
./vt-eval run --model sol --arm base --set vstat-numeric -- --index 34 --index 38   # only some questions
./vt-eval score video-index_deepseek_text                          # accuracy; VSTAT exact match and MRA
```

Runs go to `<paths.runs>/<set>_<model>_<arm>/` (or `--name`) and resume when restarted with the same name.

| Arm (`--arm`) | What the agent gets |
|---|---|
| `base` | baseline: its own CLI and shell only |
| `text` | **Perception-as-Text**: `vt` (measurements as text) and the overview, prepared from a plan the same model wrote from the question text alone |
| `overlay` | ablation: the same measurements drawn on frames instead of returned as text |
| `flat` | ablation: the same models as flat model-level commands, in each model's ablation mode (DeepSeek and Sol: raw outputs; Argon: drawn on frames) |
| `videoplan` | planning ablation: the plan is written by an agent of the same model that may watch the video first (Argon: overlay mode) |

Every arm except `base` uses the answering model's own plan: DeepSeek's text plans are seeded from
`harness/question_plans.json`, Sol's and Argon's are `harness/plans/{sol,argon}.json` (made by `harness/make_plans.py`
with the same prompt). `native.py` refuses to start a `--v5` run without a plan source: before 2026-12-05 it silently
used DeepSeek's plans for every model, and those runs are not reported (`--deepseek-plans` reproduces them).

| Model (`--model`) | Paper name | Agent CLI |
|---|---|---|
| `deepseek` | DeepSeek-V4.1-Flash-1017 | dsh 0.2.1-rc.2 (`harness/run_eval.py`) |
| `sol` | GPT-6.1 Sol | Codex 0.154.0 (`harness/native.py`) |
| `argon` | Gemini 4 Argon | Gemini CLI 0.57.0 (`harness/native.py`) |

| Set (`--set`) | Questions |
|---|---|
| `video-index` | Video-Index 1.1, 144 |
| `vstat-numeric`, `vstat-mc`, `vstat-selfrec` | VSTAT YouTube numeric, YouTube multiple choice, self-recorded; 100 each |
| `hss` | HSS video subset, 44 (the development set) |

### vt servers on a SLURM GPU node

On a cluster whose GPUs come from a scheduler, the `vt` model servers can run as a SLURM job while the runner and
agents stay on a machine with internet access for the model APIs (arms other than `base`):

```bash
./vt-eval serve start      # submit the candidates in slurm.candidates; the first to start holds the servers
./vt-eval serve add        # queue candidates added to config.yaml since, keeping the queued ones' place
./vt-eval serve status     # which candidate is serving, on which node
./vt-eval run --model deepseek --arm text --set vstat-mc --slurm   # any number of runs attach to it
./vt-eval serve stop       # cancel it (it also ends at its time limit)
```

`slurm.candidates` lists several job shapes (account, partition, QOS, GPUs, CPUs, memory, time, servers per GPU);
all are submitted, the first to start cancels the others. Without `serve start`, a `--slurm` run submits a job of
its own (the single-job settings in `slurm:`) and cancels it when it ends.

The job does the run's computing, not only the GPU models: every `vt` command, the overview, the transcript index,
and the agents' own `ffmpeg`/`ffprobe` and `faster_whisper` run there. The agent cannot tell: inside its sandbox
the stand-ins (`harness/agent_remote/`) are mounted over the real files at their usual paths, its `VT_SERVER` is
an ordinary local address (a relay in the runner), and its commands, environment, files and outputs are the same
as in a run without `--slurm`. A command that names a file outside the agent's working folder, or pipes, runs
locally instead (ffmpeg with 2 threads). Stopping a command (`timeout`, Ctrl-C, dsh's SIGTERM and SIGKILL) stops
it in the job too, with the same exit code and output files. The machine running the agents mostly waits on the
model APIs.
(`native.py --slurm` sends the vt commands to the job but does not mount the stand-ins.)

The GPU node needs no internet: it loads models from the Hugging Face cache and videos from the shared file system,
so both must be on a file system it mounts, and the machine running the agents must reach its ports. Its servers
accept only requests carrying a random token; only the relay holds it, never the agents.

Check your cluster's rules for long-running processes on the machine that runs the agents.

### The paper's experiments

Every reported result is one model x arm x set: `deepseek`, `sol`, `argon` x `base`, `text`, `overlay`, `flat`,
`videoplan` x `video-index`, `vstat-numeric`, `vstat-mc`, `vstat-selfrec`. For example, every arm of one model:

```bash
for arm in base text overlay flat videoplan; do ./vt-eval run --model sol --arm $arm --set video-index; done
```

Notes:
- Argon's Video-Index baseline is the leaderboard's official result (rerunning it is optional). DeepSeek and Sol are
  not on the leaderboard: DeepSeek's baseline is our own bare run (`bare/vidx_bare_deepseek_per_question.csv` in the runs on Hugging Face,
  fetched into `runs/bare/` by `harness/download.sh tables`; column `bare1_correct`, run on a 150-question pre-release and filtered to these 144), and Sol's is our own run with the
  leaderboard's protocol.
- Time limits as reported: DeepSeek 3600 s per question except its video plan (none); Sol and Argon none. Routes
  (`routes:` in config.yaml): Sol's arms used OpenAI directly and OpenRouter, Argon's the Kaggle proxy and Vertex AI.
- No arm runs the consistency check (check turn) any more: the method's answer is the one before it, which is what
  the paper reports. The paper's earlier text runs did run it; their first answers are what is compared. To get it
  back on a DeepSeek run, add `-- --reconcile`.
- What is pinned: Python packages, agent CLI versions, every model revision (`harness/models.json`), dataset revisions
  and each model's question plans (so the prepared overviews match the paper's). What is not: the
  served models behind the API names, and sampling. Agent runs are noisy (two baseline DeepSeek runs on Video-Index
  disagreed on 23 of 144 questions), so a rerun lands near, not on, a reported number.
- To put your runs into the paper's tables, give them the reported runs' names (`--name`; see
  `scripts/analysis/common.py`).

## Reproduce the tables (no GPU)

Every reported table and test, from the released runs (on Hugging Face: `dl3533/vt-harness-runs`). Needs only
[uv](https://docs.astral.sh/uv/) and a Hugging Face login with access to `Video-Index/Video-Index-v1-1` and the runs
repo; no install step, no GPU, no API keys. Downloads about 12 MB (predictions and run.json files) and takes minutes.

```bash
bash harness/download.sh tables      # Video-Index metadata + the reported runs' predictions (no videos, no traces)
bash scripts/reproduce_tables.sh     # writes results/tables.txt and checks it against results/expected_tables.txt
```

`results/tables.txt` lists, per script: the results tables of `docs/REBUTTAL_RESULTS_20261207.md`
(`final_tables.py`), the tests of `docs/REBUTTAL_SIGNIFICANCE_20261207.md` (`significance.py`), Table 2 (`tasks.py`)
and session times (`session_time.py`). All tests are seeded, so the output is identical on every machine.
`scripts/analysis/common.py` maps each model, set and arm to its run folders and holds the scoring rules;
`scripts/analysis/leak_audit.py` reruns the leakage audit (it needs the session traces).

## Layout

| Path | What |
|---|---|
| `install.sh`, `config.example.yaml`, `vt-eval` | install, configuration, the one command for every run |
| `harness/run_eval.py` | runner for dsh: sandbox, `vt` servers, plan, overview, agent turn, optional check turn |
| `harness/native.py` | runner for Gemini CLI and Codex, reusing `run_eval.py`'s sandbox and overview |
| `harness/plans/`, `harness/make_plans.py`, `harness/question_plans.json` | each model's own question plans (Sol, Argon; DeepSeek) |
| `harness/vt_eval.py`, `harness/config.py` | `vt-eval`'s model / arm / set presets, and `config.yaml` -> environment |
| `harness/vtools/`, `harness/bin/vt` | the `vt` commands (`vt --help` is what the agent reads) and the GPU server |
| `harness/vtools/observe.py`, `harness/bin_sealed/` | overlay ablation: measurements drawn on frames, sealed client |
| `harness/vtools/vm.py`, `harness/bin_tools/`, `bin_tools_sealed/` | flat-tools ablation: the models as flat commands (raw outputs; or drawn by `vtools/observe_flat.py`) |
| `harness/prompt_vtools.txt`, `prompt_tools.txt`, `agent/` | the paragraph added to the agent's prompt; sandbox and agent configuration |
| `harness/install*.sh`, `download.sh`, `score.py`, `native_cli_pins/` | installers, downloads, scoring, pinned agent CLIs |
| `scripts/analysis/` | every table and test in the paper (`scripts/reproduce_tables.sh` runs them all) |
| `scripts/evaluation/` | dataset conversion, downloads, frozen samples (`frozen_samples/*.json`) |
| `scripts/patches/apply_patches.py` | fixes to third-party code (faster-whisper/PyAV; Gemini CLI), applied by the installers |
| `docs/` | design notes, the check turn, pre-registrations and rebuttal results |
| `archive/` | the setup and queue scripts of the machines the reported runs used, and a pre-registration that never ran (provenance) |

Each arm was run from a worktree of its own branch; all of them are merged here: `native-cli` (Sol and Argon Text,
Sol's video plan), `native-overlay` (Overlay, Argon's video plan), `native-flatovl` (Argon's flat tools),
`native-tools` (Sol's flat tools), `ablation-observation` and `ablation-actions` (DeepSeek). The launchers, job lists
and scoring scripts of the December reruns are on branch `rebuttal-archive-20261207`.
