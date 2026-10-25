# Model inference after acquisition

This stage consumes the completed `downloads.json`, the matching probe requirements
and the source video. DeepSeek reads the selected repository's pinned documentation
and implementation, writes a model adapter, and submits it through the existing
`video_mcp_v2` Slurm executor. Model selection is entirely report-driven. There is
no model-specific adapter or checkpoint choice hardcoded into this stage.

From the `visual_reasoning` repository:

```bash
bash scripts/evaluation/run_deepseek_model_inference.sh \
  --downloads scripts/evaluation/results/model_downloads/volleyball74_downloads_01 \
  --index 74 \
  --tag volleyball74_inference_01
```

The launcher uses the existing `DEEPSEEK_API_KEY` in your shell. Add `--dry-run` to
verify the selection, source-video hash and checkpoint hashes without API calls,
downloads, environment installation or Slurm submission. `--model owner/repo` is
repeatable; omitting it runs all models in each selected completed download row.
Omit `--index` to process all completed rows in that download report.

## Configuration and execution

[`model_inference.yaml`](../../scripts/evaluation/model_inference.yaml) controls:

- Three question workers by default; `--workers` or `WORKERS` overrides this.
- Four hours of wall time across queue waits and agent turns; `--timeout` or
  `TIMEOUT` overrides it. Use `--timeout 90000` for long Slurm queues.
- Source-video directory and the source frame interval (default: every frame).
- Slurm queue mode: `triple` uses pli, gpu-test and pli-lc through the existing queue
  selection mechanism. It cancels pending duplicate candidates after selection;
  candidates that start simultaneously can both run, as in the existing harness.
- Three distinct integration attempts per selected model.
- Per-build source download limit and job directory.

It references [`model_downloads.yaml`](../../scripts/evaluation/model_downloads.yaml)
for the managed checkpoint directory, currently `models/downloaded_models`, with
the existing 500 GB quota. Inference verifies and mounts those files read-only;
it does not download additional checkpoints or copy them into each job. HF
repositories fetch source/config/tokenizer files and use the acquired weights at
their documented paths. GitHub repositories use a pinned source archive. Build
environments, source archives, copied videos and predictions live in the job
directory and are **outside the checkpoint-store quota**. There is no automatic
deletion or eviction of existing models or jobs.

The online build stage installs declared PyPI packages, documented requirements
and selected editable repositories. Compute nodes have no outbound network, so it
runs on the submitting (login) host as a detached process, logged to `build.log`
in the job directory; status polls submit Slurm only after the build completes,
and a build killed by a host reboot restarts on the next poll. It has no
source-video mount. After the build, a smoke test runs the job's own offline
script on the login host on the first `smoke_test.frames` frames, on the host GPU
when one is available and permitted, else on CPU (skipped if the agent declares
`requires_cuda` and there is no GPU). After it passes, the full interval also runs
there for up to `smoke_test.local_run_max_seconds`; only a timeout or failure leads
to Slurm submission. Build and smoke-test
failures return their traceback immediately and use a separate attempt allowance. The offline inference stage, the only part that runs on
Slurm, receives the built environment, one video and selected checkpoint files. The agent has no unrestricted shell, filesystem, web-search, dataset-answer
or weight-download tools. It can read documentation and follow documented model
dependencies under the existing dataset/VSTAT restrictions.

If a run times out, is interrupted or encounters a provider error, rerun **the same
command and tag**. Workspaces, submitted requests and Slurm job IDs persist; the
agent polls existing work. Stopping the agent does not cancel submitted GPU jobs.

### Model environments

Both `model_inference_submit` and the shared `model_builder_submit` accept an
`environment` object. New requests use an **isolated uv environment** by default,
with Python 3.11 (operator default in `model_inference.yaml`). They do not inherit
packages from the D4RT conda environment. The agent must inspect the repository's
environment requirements and declare torch, numpy and other dependencies explicitly.

For a repository using Python 3.10, pass:

```json
{"environment": {"manager": "uv", "python": "3.10"}}
```

Keep using `packages`, `requirement_files`, and `editable_repositories` to declare
pip dependencies. A Python patch version can be selected too. uv downloads its
managed Python into `<request>/build/python`, so the runtime remains available
when the same build is mounted read-only at `/build` on an offline compute node.
Documented PyTorch wheel variants can be selected with
`pip_indexes: ["https://download.pytorch.org/whl/cu121"]`; choose a variant compatible
with the repository and compute-node driver, not merely the example here.

For a repository that supplies a conda environment:

```json
{"environment": {"manager": "conda", "file": {"repository_id": "Q_selected", "path": "environment.yml"}}}
```

Alternatively, specify `python`, `conda_packages`, and `channels` directly.
Supported channels are `conda-forge`, `pytorch`, and `nvidia`; the default is
conda-forge. `defaults` is rejected in channel lists and package specifications,
including repository YAML files. Installer defaults are disabled and YAML
`nodefaults` is accepted. YAML conda and pip dependencies are installed together
with explicitly declared requirements. YAML `name` and `prefix` do not control
the destination; it is always `<request>/build/venv`. URLs, shell commands,
arbitrary channels and YAML environment-variable injection are not accepted.
If Python is omitted with a YAML file, the file must specify it. Set `cuda_version`
(for example `"12.1"`) when the conda solver needs a CUDA virtual-package target
on the build host; this does not install or validate the compute-node driver.
Conda activation is captured during setup and applied during offline inference.

Before smoke testing or Slurm submission, both backends check any installed
PyTorch build with GPUs hidden. It must have CUDA support, compiled `sm_80` and
`sm_90` architectures, and CUDA <=13.0 (the operator-verified cluster ceiling).
For PyTorch versions whose `get_arch_list()` returns an empty list without a GPU,
the check reads the underlying compiled architecture flags. CPU-only, incompatible,
or unverifiable builds fail with a dependency-repair message. Environments without
PyTorch skip this check. Results are stored in `torch_compatibility.json`, included
in the build manifest, and exposed by `model_inference_logs`.

Conda must select an explicit CUDA build, such as `pytorch-gpu` or
`pytorch=*=cuda*`; `CONDA_OVERRIDE_CUDA`/`cuda_version` alone does not ensure GPU
PyTorch. Old Dockerfile pins must also meet the A100/H100 build requirements.
This metadata check does not prove that an adapter actually uses the GPU or that
all third-party CUDA extensions are compatible; inference still needs validation.

`environment.conda_python` in the operator YAML selects a Python installation
containing conda. When null, the executor uses `VR_BUILDER_CONDA_PYTHON` or the MCP
runner's base Python. That installer is mounted read-only for setup. It is not
needed inside the inference sandbox. `inference_catalog.environment_options`
reports these capabilities and `model_inference_logs` exposes the resolved environment.

Each build records `environment.resolved.json` (Python, platform, installer
versions and requested specification), `environment.lock.txt` (resolved pip
packages), and, for conda, `conda-explicit.txt` with exact conda package artifacts.
The source/provenance hash inventory skips the top-level `python/` and `venv/`
trees; the runtime version is recorded once in `environment.resolved.json`.
The specification and environment executor version enter the request cache key.
Existing request IDs reuse their built environments; changing Python/packages
creates a new request. This is per-request reuse, not a global environment cache.
Existing plans without an environment specification retain legacy base-environment
behavior so they can finish or resume. Environments and runtime downloads remain
outside the 500 GB checkpoint quota, like the existing build directories.

Offline regression tests are in `test_inference.py`, `test_sandbox.py`, and
`../video_mcp_v2/test_model_environment.py`. For real installer validation without
Slurm or paid API calls (downloads small runtimes/packages):

```bash
cd tools/video_mcp_inference
VR_TEST_MODEL_ENVIRONMENTS=1 ../video_mcp_v2/.venv/bin/python -m unittest test_environment_sandbox -v
```
Workers and timeout may change on resume. Changing models, interval, queue settings
or source files requires a new tag. A per-tag lock prevents concurrent launchers.

Queue waiting is owned by the Python runner. After the agent submits jobs and
ends its turn, the runner reloads the saved requests and polls Slurm every 30
seconds without API calls. Once all requests are terminal, a fresh agent invocation
reads the saved workspace to inspect successful results or diagnose failures.
The same happens on restart: pending work is awaited before launching an agent.
Each invocation has a separate `attempt_NNN` trace. Provider errors stop the run;
two clean agent exits without saved inference progress/report also stop it, and a
bounded turn allowance prevents endless continuation. `workspace/runner_state.json`
records whether the runner is waiting, invoking the agent, or has a validated report.
The wall-time limit still applies, and host reboots still require a same-tag restart.

The sandbox mounts the runner's resolved base Python installation at `/runner_python`
and its venv at `/runner_venv`. It invokes the base executable directly and loads
the venv's packages with an isolated bootstrap. Neither the venv's absolute Python
symlink nor the host's `/usr/licensed`/automount layout needs to resolve inside the
sandbox. Python path overrides are not passed to the model build/inference process.
`inference_catalog.executor_versions` compares submitted and current worker/wrapper
hashes. Updating the wrapper does not update scripts already copied into Slurm;
failed requests can be replaced with the new executor after their jobs are terminal.

## Outputs and validation

The question-organized, indented report is:

```text
scripts/evaluation/results/model_inference/<tag>/inference.json
```

Each model entry contains its name, concrete checkpoint, prediction directory,
source/prediction hashes, and a sampled assessment (`useful`, `uncertain`, or
`unusable`). Blocked models have a reason and next action. A `complete` stage means
execution and inspection finished; it does not imply useful predictions or correct
dataset answers. This stage does not answer or grade the question.

Each result directory contains `predictions.json`, `manifest.json`, and the build
manifest. Per-question workspaces preserve documentation, adapter requests,
inspection images and validation records. `attempt_NNN/stdout.txt` and `stderr.txt`
retain each agent invocation; Slurm build/inference logs remain in the job directory
and are exposed through `model_inference_logs`.

Adapters implement the documented CLI in `inference_stage.py` and emit one ordered
record for every requested source frame, including explicit unavailable records.
The worker checks coverage, ordering, finite JSON values and hashes. The agent must
compare predictions against at least three clean source frames (or all if fewer)
before recording usefulness. This is a sampled visual check, not a measured
accuracy score. Large segmentation or reconstruction outputs must be summarized
into compact per-frame measurements; the current result contract is JSON, at most
20 MB, and does not export arbitrary sidecar binaries or annotated videos.

## Implementation

- `scripts/evaluation/inference/model_inference.py`: launcher, concurrency, resume,
  restricted DSH profile and ordinary JSON report.
- `handoff.py`: verifies acquisition/probe/video provenance and stages the workspace
  without copying gold answers.
- `orchestration.py`: queue polling without API calls, agent continuation, deadline,
  interruption, and no-progress limits.
- `server.py`: MCP allowlist for repository instructions, video inspection, Slurm
  submission/status/logs/results, sampled validation and final report.
- `inference_stage.py`: adapter contract, checkpoint selection checks, attempt limit
  and report assembly.
- `video_mcp_v2/model_builder_jobs.py`, `model_builder_worker.py`,
  `run_model_builder.sbatch`: shared execution, cached file mounts, build and inference.

Offline tests (no API requests, downloads or Slurm jobs):

```bash
tools/video_mcp_v2/.venv/bin/python -m unittest discover \
  -s tools/video_mcp_inference -p 'test_*.py' -v
```
