# Setup

What has to exist on a machine (written for Della) before the VideoQA harnesses run. Paths are the current
Della ones; most launchers hardcode `/scratch/gpfs/KARTHIKN/dl3533`, so a new location needs those paths changed.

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
