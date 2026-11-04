# Setup

What has to exist on a machine (written for Della) before the VideoQA harnesses run. Paths are the current
Della ones; the launchers name absolute paths under `/scratch/gpfs/KARTHIKN/dl3533`. Section 6 sets up another
machine with the same layout under a different root, in three commands.

## 1. Repository and data

```bash
git clone git@github.com:davidweizhongliu/visual_reasoning.git && cd visual_reasoning
git lfs install && git lfs pull      # the training research cache (scripts/evaluation/results/research_cache/training)
git submodule update --init models/sam3 models/Open-d4rt models/WASB-SBDT models/deepseek-harness
```

Datasets are not in git: clone `nyu-visionx/vstat` (train-77 is `datasets/fable_test_data`) and Video-Index v1.1
(`datasets/video_index_v1_1`) from Hugging Face into `datasets/`. Model checkpoints (`*.pt`, `*.ckpt`, ...) are
ignored too: SAM3 and Open-D4RT checkpoints go under their `models/` folders as their READMEs describe.

## 2. Environments

| What | Used by | How to create |
|---|---|---|
| `tools/video_mcp_v2/.venv` | every MCP tool server and launcher | `python3 -m venv tools/video_mcp_v2/.venv && tools/video_mcp_v2/.venv/bin/pip install -r tools/video_mcp_v2/requirements-lock.txt` (`requirements.txt` is the unpinned list; `requirements-specialists*.txt` add the optional specialist tools) |
| conda env `dsh` | the DeepSeek agent CLI | `conda env create -f env/conda-dsh.yml -p <conda>/envs/dsh` (Node 26). `dsh` itself is the npm package `@deepseek-ai/dsh`, fetched by `npx` on first use into the npm cache: launchers use `0.2.1-rc.2` (`DSH_PACKAGE`) and `config.yaml` the latest (`0.2.1-rc.5` now). Point `DSH_BIN_DIR` at the env's `bin` if it is not at the default path |
| conda env `sam3` | SAM3 tracking jobs | `conda env create -f env/conda-sam3.yml` |
| conda env `d4rt` | Open-D4RT jobs | `conda env create -f env/conda-d4rt.yml` |
| Whisper toolbox | `--whisper` (Video-Index protocol) | `pip install --target <scratch>/pylibs/whisper -r env/requirements-whisper.txt`, and the models `Systran/faster-whisper-large-v3` and `Systran/faster-whisper-small` in `HF_HOME` (the shim runs them offline) |

External models picked by the expanding harness (WASB, RTMPose, ...) need no setup: the model builder installs each
one from its recorded plan into `tools/video_mcp_inference/jobs/<hash>/build` and hardlinks the files into
`env_store/` to save file count.

## 3. Credentials and run settings

- `export DEEPSEEK_API_KEY=...` in the shell that launches runs; it is never written to the repo.
- Or OpenRouter instead of DeepSeek's API: export only `OPENROUTER_API_KEY=...` (with both keys set, choose with
  `VR_LLM_ROUTE=openrouter`). The model is the same, DeepSeek V4.1 Flash with thinking at effort "high"
  (`scripts/evaluation/openrouter.patch.yml`; the switch is `scripts/evaluation/inference/llm_route.py`). Before
  the first run:
  1. In the OpenRouter account settings, restrict allowed providers to **DeepSeek**. OpenRouter otherwise picks
     a host per request, most of which serve fp4/fp8 quantizations, and dsh cannot send per-request routing.
  2. `bash scripts/setup/check_site.sh` sends one tiny request with an image. It must report the model "served by
     DeepSeek" and an answer of red.
  3. Run one bare question and check its trace's `model_served` is `deepseek/deepseek-v4.1-flash-1017` and that the
     agent described frames it read (dsh's own image path is only exercised by a real run).

  Routed: research, download, inference and answer stages of the expanding pipeline, the bare runner
  (`agent_evaluation.py`) and the answer stage's logic review. Not routed: the per-question workflow harnesses
  (`agent_evaluation_v2_workflow_*`), which still need `DEEPSEEK_API_KEY`.
- Hugging Face downloads use the token from `hf auth login` when a model needs one.
- One GPU job at a time on the login node: the batch driver sets `VR_LOCAL_GPU_SLOTS=1`, and model builds take the
  same slot (`/tmp/vr-gpu-slots-<uid>`).

## 4. Answer isolation

Every agent (bare, workflow and the expanding research, download, inference and answer stages) runs
through `scripts/evaluation/sandboxed_npx`, set as `agents.deepseek.cmd` in `config.yaml`: bubblewrap (`bwrap`, user
namespaces) gives the agent a view of the filesystem with every answer-bearing location blanked: `datasets/`, the
Hugging Face dataset caches, all of `results/` except the research cache and each expanding question's own stage
folder (`q<N>/` without `answer/`, `pipeline.json` and grade logs), `question_harnesses/`, `PROJECT_OVERVIEW.md`,
`scripts/evaluation/docs/`, `tools/run_archives/`, `~/.claude` and the Claude scratchpads. The evaluator runs
outside the sandbox and still reads the answers for grading. Check the agent's view with
`VR_SANDBOX_CHECK=1 scripts/evaluation/sandboxed_npx bash -c 'ls .../datasets'` (it should be empty).

## 5. File-count housekeeping

The KARTHIKN fileset has a shared 100M file limit. Between expanding batches run
`tools/video_mcp_v2/.venv/bin/python scripts/evaluation/gc_model_builds.py --apply` (interrupted builds, env-store
files no build uses, idle agent folders); `run_vidx_expanding_batches.sh` does this after every batch. Check usage
with `checkquota`.

## 6. Another machine

`scripts/setup/` recreates Della's layout under any root `<root>`, so a run (for example half 2 of the Video-Index
expanding evaluation) behaves as on Della:

```bash
# 1. clone at exactly <root>/visual_reasoning (add -b portable until that branch is merged)
git clone git@github.com:davidweizhongliu/visual_reasoning.git <root>/visual_reasoning
cd <root>/visual_reasoning
# 2. a Hugging Face token with access to the gated facebook/sam3. Without an hf CLI on the host, run
#    setup_site.sh once (it stops at the SAM3 download), then tools/video_mcp_v2/.venv/bin/hf auth login
hf auth login
# 3. set up (resumable: rerun after a failure; ~35 GB of videos, ~18 GB of checkpoints)
bash scripts/setup/setup_site.sh
# 4. check: one line per item; it must end "all required checks passed"
bash scripts/setup/check_site.sh
# 5. run half 2 inside tmux, in a shell where you have exported DEEPSEEK_API_KEY (or OPENROUTER_API_KEY, section 3) yourself
#    (a session started with `tmux new '<command>'` does not inherit it); rerunning the same command resumes
bash scripts/evaluation/run_vidx_expanding_continuous.sh 2 2>&1 | tee vidx_h2.log
#    v2 research stage instead (same questions; run folder vidx_rest_expanding_v2_whisper_01_h2):
#    bash scripts/evaluation/run_vidx_expanding_continuous.sh 2 v2 2>&1 | tee vidx_v2_h2.log
#    all 150 questions (the 20 + both halves; run folder vidx_all_expanding_v2_whisper_01), 8 at a time:
#    VR_WORKERS=8 bash scripts/evaluation/run_vidx_expanding_continuous.sh all v2 2>&1 | tee vidx_v2_all.log
# 6. when it finishes (it grades itself), copy results/expanded/agent_traces/<run folder>/
#    back to the same path on Della to compare with half 1
```

Updating a machine that is already set up: `relocate.py` edits files in place, so on that machine `git status` shows
every relocated file as modified, and `git pull` refuses when the pulled commit changes one of them ("Your local
changes to the following files would be overwritten"). Those local changes are only the path rewrite, so discard
them for exactly the files git names, pull, and rerun setup, which relocates the pulled files again (including new
ones) and skips every finished step:

```bash
git pull                          # if refused: git checkout -- <each file it names>, then git pull again
bash scripts/setup/setup_site.sh  # re-relocates; finished steps are skipped
bash scripts/setup/check_site.sh
```

Do not keep real edits in relocated files on that machine: the discard above would drop them. Files under
`scripts/setup/` are never relocated, so they always pull cleanly.

What `setup_site.sh` does, in order (each step is skipped when its result exists):

1. `relocate.py --root <root>` rewrites `/scratch/gpfs/KARTHIKN/dl3533` to `<root>` in the repository's text files
   (not results, `models/` or notes), and Della's Anaconda `python3` (the agent's own Python) to
   `<root>/agent_python/bin/python3`. Below `<root>`: `conda/envs/{dsh,sam3,d4rt}`, `hf_cache` (`HF_HOME`), `dsh_home`,
   `pylibs/whisper`, `agent_python`, `.uv/bin/uv`.
2. Git LFS research cache; submodules `models/sam3`, `models/Open-d4rt`.
3. `tools/video_mcp_v2/.venv` (Python 3.14, `requirements-lock.txt`); `agent_python` (Python 3.14,
   `env/requirements-agent-python.txt`: Della's Anaconda base package set, wheels only); the Whisper toolbox.
4. Conda envs from `env/conda-*.yml` (the sam3/d4rt torch wheels come from the PyTorch cu128/cu124 indexes; `sam3` is
   installed editable from the submodule) and `@deepseek-ai/dsh@0.2.1-rc.2` into the npm cache.
5. Checkpoints at Della's revisions: `facebook/sam3` (`3c879f3...`), `Lijiaxin0111/OpenD4RT`
   `checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG`, `Systran/faster-whisper-{large-v3,small}`.
6. Video-Index v1.1 at revision `cafb5bd...`, converted by `convert_video_index.py` and checked against Della's
   `vstat_qa_clean.json` sha256, so question indices match.

The host needs conda (or mamba), git-lfs, `bwrap` with unprivileged user namespaces (the answer sandbox; checked),
ffmpeg, an NVIDIA GPU whose driver supports CUDA 12.8, and network access to api.deepseek.com (or openrouter.ai), npm, Hugging Face,
GitHub and PyPI (the agents research and install models).

GPU: without `sbatch` on the PATH the Video-Index launcher sets `VR_GPU_QUEUE=local` and no limit on the number of
GPU jobs (64 slots, shared by SAM3, D4RT and model builds): each job only waits until `VR_LOCAL_MIN_FREE_GPU_MIB`
(20000) of GPU memory is free. Jobs that start together can both see the same free memory, so raise that floor if a
burst runs out of memory. GPU jobs run on the host only, and one that does not finish within the local cap
(`VR_LOCAL_GPU_MAX_SECONDS`, 2 h; model builds' full local run `VR_MODEL_BUILDER_LOCAL_MAX_SECONDS`, 15 min) fails
instead of going to Slurm. `VR_WORKERS=8` runs 8 questions at once (default 4). A host with `sbatch` is treated like
Della (1 slot); export `VR_LOCAL_GPU_SLOTS` there if the GPU is yours alone.

The halves are frozen in `scripts/evaluation/vidx_rest_halves.json`. The expanding pipeline WRITES the research cache
(`results/research_cache/training`): it publishes new research and recipe entries and deletes the ones they supersede,
so each machine's cache drifts from the committed one during a run, and later questions on that machine reuse what
earlier ones found. The two halves therefore start from different caches. Copy the half-2 results folder back to
compare; do not commit either machine's changed cache without deciding which entries to keep.

For the 104 VideoIndex questions outside the original 46-question measurement group, use:

```bash
export OPENROUTER_API_KEY=...  # or use the key already exported in your shell
bash scripts/evaluation/run_vidx_remaining104_v5_snapshot.sh
```

This launches full v5 with shell and Whisper, 10 parallel questions, and local GPU jobs.
It creates `results/research_cache/vidx_remaining104_v5_previdx_snapshot_01` from commit
`f4c303c99f2e06f446c235ec4bd2ce1ebe66eb19`: the October 31, 2026, 00:35 UTC snapshot
from before the first VideoIndex run. Every initial file is verified against its Git blob
or Git LFS SHA-256 and recorded in `snapshot_origin.json`. The existing `training` cache
is never used by this launcher. Add `--prepare-only` to create the cache without evaluation.

The new run base is `vidx_remaining104_v5_previdx_snapshot_01`. Subsequent invocations resume
that run and its evolving working cache; they do not reset it between questions or resumes.
Unmarked existing caches and simultaneous invocations are refused. Stop any previous launcher
and its remaining jobs before starting this replacement if they share the GPU. This does not
retroactively change results produced by `vidx_remaining104_v5_openrouter_01`.
