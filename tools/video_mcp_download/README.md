# Model weight acquisition after the requirements probe

This stage takes the probe's accepted model selections, reads their pinned GitHub
or Hugging Face documentation, identifies the exact checkpoint and companion
configuration files, and downloads them into a shared model store. It does not
install dependencies, execute repository scripts, load checkpoints, run inference,
or answer the evaluation question. No model name or task domain is hardcoded.

## Configuration

Edit [`scripts/evaluation/model_downloads.yaml`](../../scripts/evaluation/model_downloads.yaml):

```yaml
storage:
  directory: ../../models/downloaded_models
  max_gb: 500
network:
  timeout_seconds: 120
agent:
  workers: 3
  timeout_seconds: 3600
selection:
  include_conditional: false
```

Relative paths resolve against the YAML file. The default folder is
`visual_reasoning/models/downloaded_models`, alongside the existing model folders.
The limit is **500 decimal GB total**, shared across questions and runs. It counts
all regular files in that managed directory, including incomplete transfers and
manifests. Existing models elsewhere under `models/` are outside this new store's
quota and are not moved, overwritten or deleted. Each artifact lives in a stable
hash-named subdirectory with its documented filename and a `manifest.json`.

Use `--config /absolute/path/to/config.yaml` (or `VR_MODEL_DOWNLOAD_CONFIG`) to
choose another directory/budget. Do not edit the configuration during a running
job. `--workers`, `--timeout`, `WORKERS` and `TIMEOUT` can override the agent
settings; default concurrency is three. Network timeout is per network read;
agent timeout is the overall question-stage deadline.

## Run

From `visual_reasoning`, preview the exact selection without API calls or downloads:

```bash
bash scripts/evaluation/run_deepseek_model_downloads.sh \
  --probe scripts/evaluation/results/requirements_probe/needs_probe_staged_volleyball74_01 \
  --index 74 --dry-run
```

Launch using the existing `DEEPSEEK_API_KEY` in your shell:

```bash
bash scripts/evaluation/run_deepseek_model_downloads.sh \
  --probe scripts/evaluation/results/requirements_probe/needs_probe_staged_volleyball74_01 \
  --index 74 --tag volleyball74_downloads_01
```

The probe argument accepts a run directory, its `reports.json`, or `reports.jsonl`.
`models.json` is a display view and does not contain the full provenance required
here. The source trace workspaces must still contain `model_repositories.json`.
Only completed reports with the current quality/research policy are accepted.
The download agent receives saved model requirements/documentation, not videos or
gold answers. The original probe continues to expose no download tools.

Default selection includes recommended `shortlist` candidates. Use
`--include-conditional` to also acquire conditional recommendations, and repeat
`--model owner/repository` to restrict to particular selected models. For the saved
question-74 probe, default selection is `nttcom/WASB-SBDT`; MixSort is conditional.
The checkpoint is chosen by reading documentation, not by this launcher.

Results are ordinary indented JSON at
`scripts/evaluation/results/model_downloads/<tag>/downloads.json`, organized by
question and readable model name. Each model records the chosen checkpoint,
rationale, document citations, source repository/revision or URL, local file paths,
byte sizes, SHA-256 hashes, cache reuse, and download/blocked status. Detailed plans,
tool state, preserved DSH sessions and stdout/stderr are retained in `traces/`.
No JSONL report is emitted.

Reuse the same tag to resume failed/blocked attempts; completed files are reused
after size/hash checks. Use a new tag when changing the configuration or selected
models. No automatic repair/reviewer loop runs in this stage.

## Tools and behavior

1. `download_catalog` returns selected models, saved document identifiers and capacity.
2. `model_repository_files/read/follow`, `documentation_read`, and
   `document_read/search/links` expose the selected repositories and explicitly
   linked technical dependencies. Download scripts are read as text, never run.
3. `model_download_plan` requires a checkpoint name, variant-fit explanation and
   documented source for each required weight/config file. For model-zoo tables,
   the agent must align both model row and domain column. An external URL must
   occur in the cited document, or combine an HTTPS directory link, checkpoint name
   and extension all present in that same document. The latter is checked with a
   streamed request that closes without reading the weights before saving the plan.
   Names or URL pieces from different documents cannot be combined. A repository-file
   request uses its pinned revision.
4. `model_download_start` starts acquisition; `model_download_status` can wait up
   to 20 seconds per call. Download byte transfers serialize under a cross-process
   lock while the agents can research separate models concurrently.
5. `submit_download_report` verifies local file hashes and requires every selected
   model to be complete or explicitly blocked. A failed download never counts as
   success. `model_download_blocked` records an access/quota/documentation issue
   and the next action needed.

Hugging Face files are selected explicitly at immutable commit revisions. HF LFS
SHA-256 and size metadata are checked when available, following the Hub's
[revision-pinned download interface](https://huggingface.co/docs/huggingface_hub/guides/download).
`model_repository_follow_id` accepts a quoted full model ID, or an owner-prefix
template and quoted model name from the same cited file. It confirms the model
exists on the Hub before pinning it. These composition checks read documentation
as text; they never execute download scripts. Citation and license requirements,
destination restrictions, and file verification still apply.
Transfers stream through our byte counter instead of an unrestricted repository
snapshot, avoiding downloads to an unaccounted global HF cache. Existing HF_TOKEN
or local HF authentication is used only for requests to huggingface.co; credentials
are omitted on cross-host redirects.

Documented public HTTPS checkpoints, GitHub files/release links, and individual
Google Drive file links are supported. Drive confirmation forms are handled for
the same file ID. HTML/login pages, Git LFS pointer text, truncated transfers and
hash mismatches are rejected. Shared Drive folder discovery, browser login flows,
manual license acceptance and arbitrary download-script execution are not supported;
the agent must find a documented individual file or report the blocker. Archives
are stored as bytes without extraction or checkpoint deserialization.

Dataset/VSTAT exclusions and public HTTPS destination checks apply to downloads
and every redirect. The probe's stricter artifact ban remains intact. The model
storage location and capacity are operator settings, not agent tool arguments.

The store reserves manifest space, checks declared sizes, and checks each chunk
**before writing**. Unknown content length therefore cannot bypass the limit.
Failed transfers remove their own partial; abrupt process termination may leave
a counted partial that is replaced when that same artifact is retried. Existing
files are never automatically evicted. This is an application quota for this
downloader, not a filesystem quota against other programs writing into the folder.
The older v2 specialist/model-builder caches are separate execution paths. The
[model inference stage](../video_mcp_inference/README.md) now consumes this stage's
`downloads.json`, reuses its verified weights, builds a documented adapter and runs
it through the existing Slurm executor.

```bash
bash scripts/evaluation/run_deepseek_model_inference.sh \
  --downloads scripts/evaluation/results/model_downloads/volleyball74_downloads_01 \
  --index 74 --tag volleyball74_inference_01
```

## Verification

```bash
cd tools/video_mcp_download
../video_mcp_v2/.venv/bin/python -m unittest -v test_downloads.py
```

Tests mock network/model calls and cover quota enforcement, process concurrency,
cached-file integrity, failed-transfer cleanup, documented-source checks, pinned
HF metadata, Google Drive confirmation, redirect credentials, dataset blocks, and
the actual MCP tool schema. Live inference remains a separate validation step.
