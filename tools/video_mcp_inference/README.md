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
and selected editable repositories. It has no source-video mount. The offline
inference stage receives the built environment, one video and selected checkpoint
files. The agent has no unrestricted shell, filesystem, web-search, dataset-answer
or weight-download tools. It can read documentation and follow documented model
dependencies under the existing dataset/VSTAT restrictions.

If a run times out, is interrupted or encounters a provider error, rerun **the same
command and tag**. Workspaces, submitted requests and Slurm job IDs persist; the
agent polls existing work. Stopping the agent does not cancel submitted GPU jobs.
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
