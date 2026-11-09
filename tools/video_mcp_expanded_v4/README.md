# Final answering adapter and expanded evaluation pipeline

This server adds completed external-model measurements to the existing source-video,
SAM3, D4RT, motion/audio, arithmetic and event/evidence tools. Model discovery,
checkpoint selection and initial integration remain separate stages. During QA,
prepared specialized models can run again on requested frame intervals. No model is hardcoded.

## Answer using the current inference run

Once the inference stage has produced a completed `inference.json`:

```bash
cd /scratch/gpfs/KARTHIKN/dl3533/visual_reasoning
bash scripts/evaluation/run_deepseek_expanded.sh \
  --inference scripts/evaluation/results/model_inference/volleyball74_inference_01 \
  --index 74 --tag volleyball74_answer_01
```

This runs final answering only. `--dry-run` verifies the complete handoff and source
video without API requests or Slurm submissions. A missing/pending inference report
is an error; it does not silently answer without the requested measurements.

Answers use the existing grading-compatible record format:

```text
scripts/evaluation/results/expanded/agent_predictions_deepseek_<tag>.jsonl
scripts/evaluation/results/expanded/agent_predictions_deepseek_<tag>.json
scripts/evaluation/results/expanded/agent_traces/deepseek_<tag>/
```

The indented JSON is for browsing. The JSONL feeds the existing strict and MRA
graders. Default concurrency is three question workers. `--workers`, `--timeout`,
`--dataset` and repeated `--index` are supported. A tag is bound to its report and
question selection. Resume the same tag after interruption: completed answers are
reused, and failed answer records/traces are archived under `results/expanded/retries`
before being retried. This retries final answering; any SAM3/D4RT jobs created by a
failed answer still follow their existing request-cache behavior.

## Full sequence, including grading

For a fresh evaluation of every available question in `fable_test_data`:

```bash
bash scripts/evaluation/run_deepseek_expanded_pipeline.sh --tag expanded_full_01
```

Use `--index 74` for one question, or repeat `--index` for a subset. Preview with
`--dry-run`. The pipeline uses three workers in each stage and executes:

```text
ranked requirements/model research -> checkpoint acquisition -> Slurm inference
-> final answering with model measurements -> strict grading + MRA grading
```

To reuse the current volleyball work after inference finishes:

```bash
bash scripts/evaluation/run_deepseek_expanded_pipeline.sh \
  --probe scripts/evaluation/results/requirements_probe/needs_probe_staged_volleyball74_01 \
  --downloads scripts/evaluation/results/model_downloads/volleyball74_downloads_01 \
  --inference scripts/evaluation/results/model_inference/volleyball74_inference_01 \
  --index 74 --tag volleyball74_expanded_01
```

To queue that continuation yourself **while inference is still running**, open a
new tmux window, export `DEEPSEEK_API_KEY` there, and run from the repository root:

```bash
bash scripts/evaluation/run_deepseek_volleyball_continuation.sh
```

This convenience script waits for `volleyball74_inference_01` to release its run
lock, then verifies/reuses its completed outputs or resumes that same inference
tag with a 90,000-second timeout. Existing inference requests and Slurm jobs are
retained. Only successful inference proceeds to answering and both graders; a
failure stops the continuation. It does not launch a fresh probe or acquisition.
Progress is appended to
`scripts/evaluation/results/expanded_pipeline/volleyball74_expanded_01/continuation.log`.
Duplicate continuation launches are rejected. Detach with **Ctrl-b, d** to leave
it waiting/running in tmux. The wait is a local process, not a Slurm dependency job.

With `--probe` and no explicit indices, the selected dataset questions are those
covered by that report. Reusing later stages requires the earlier report paths so
the pipeline can verify model selection and retain all question-level requirements.

[`expanded_pipeline.yaml`](../../scripts/evaluation/expanded_pipeline.yaml) configures
dataset paths, workers, stage timeouts, acquisition/inference configs and graders.
The default inference timeout is 90,000 seconds to allow long queue waits; it does
not change Slurm's per-job resource/time limits. Acquisition's existing 500 GB
checkpoint-store quota still applies; build environments and result artifacts remain
outside that store quota.

Progress, commands and per-stage logs live in:

```text
scripts/evaluation/results/expanded_pipeline/<tag>/pipeline.json
scripts/evaluation/results/expanded_pipeline/<tag>/{probe,download,inference,answer,grade_strict,grade_mra}.log
```

Resume with the same pipeline command and tag. Existing stages reuse their completed
records. Unfinished/failed technical stages stop the pipeline before answering.
Explicitly documented download/integration blockers are carried into the answering
catalog; other available tools may still answer the question. Questions with no
shortlisted external model also continue with the standard tools and recorded probe
gaps. A pipeline handoff status of `not_needed` means no external model was selected;
it does not certify that all requirements are solved.

## Malformed tool JSON recovery

Research, checkpoint acquisition, inference integration and final answering use
[`json_recovery.py`](../video_mcp_v2/json_recovery.py). DSH first applies the existing
five provider retries. If these end with `MALFORMED_RESPONSE: DeepSeek Messages
stream: tool input is invalid JSON`, the runner can continue the same persisted
parent session up to twice, inside the original stage/answer timeout. The follow-up
provides parser diagnostics and asks for smaller tool calls and incremental report
patches. Completed conversation history and workspace artifacts are retained.
It does not fix or execute malformed arguments, change evidence rules or select a
different answer. Authentication errors, other provider failures, cancellation and
timeouts do not trigger this recovery.

`VR_JSON_RECOVERY_ATTEMPTS=2` is the default for new launches; `0` disables these
continuations (the provider retries still apply). Allowed values are 0 through 5.
This allowance is separate from evidence/logic repairs and inference build attempts.
Repeated failure or an unavailable/ambiguous saved session remains a stage failure
and can be resumed using the existing same-tag workflow.

Each stage's trace contains `json_recovery.json`, plus archived attempt output and
follow-up prompts under `json_recovery/` when recovery is needed. Final answering
uses `json_recovery_00.json` / `json_recovery_00/` (one per evidence attempt).
The usual `stderr.txt` includes all continuations; `stdout.txt` contains the last
attempt. DSH session logs retain the conversation and provider retries.

## Measurement tools and evidence

- `external_model_catalog(video_path)`: model names, pinned revisions, checkpoint
  variants, frame coverage, output fields, sampled validation and explicit blockers.
- `external_model_query(...)`: paginated, frame-filtered predictions. Querying numbers
  creates no source observation and does not interpolate missing frames.
- `external_model_inspect(...)`: predictions paired with clean source images, including
  optional source-pixel crops. Returns inspection IDs that work with the existing
  `record_observation`, event ledger and `submit_evidence_answer` tools.

The final adapter verifies the question key, source-video hash, prediction hash,
build manifest, submitted adapter/checkpoint plan, repository identity and frame
contract. Copies of predictions/manifests are staged into the answering workspace
and preserved in its trace. Inspection entries record the model, plan and prediction
hash, so provenance remains connected to the events and final answer after workspace
cleanup. Changed output files fail the evidence integrity check.

`useful` and `uncertain` model outputs are available for inspection. `unusable` outputs
remain visible in the catalog with their limitations but are disabled as evidence.
These ratings are sampled agent assessments, not measured accuracy. The answerer
still reasons from the source video and records ambiguities and uncertainty; it is
not required to lower a count, exclude an event or abstain because a model is unsure.

The final answering server excludes the older ad hoc specialist discovery/download
tools because acquisition has already been handled by the documented staged process.
Dataset/VSTAT web restrictions remain in the earlier research/acquisition stages.
Gold labels are used by the evaluator and graders outside the agent workspace.

## Event counts versus distinct entities

`question_contract(count_unit="events")` is the default. It counts occurrences,
including repeated actions by the same actor, without an entity registry or identity
checks. Actor identity only matters if it changes which events qualify or whether
observations show the same occurrence. Ordinary totals do not require names, jersey
numbers, or extra tracking jobs. Older saved contracts retain their original behavior.

For distinct-object/person counts, choose `count_unit="entities"`. Use `entity_ledger`
to register source-backed provisional IDs, then link qualifying event rows through
`resolve_event_candidate(entity_id=...)`. Reuse an ID when source continuity already
establishes the same entity. If separate provisional IDs might match, record a
`same`, `different`, or `unresolved` relationship with observation references.
Different actions, screen positions, or tracker IDs alone do not establish different
entities. Equality propagates through merges; inequality is not transitive.

`submit_evidence_answer(operation="count")` then counts unique entity groups rather
than event rows. An unresolved relationship between counted groups prevents an exact
count. Inspect the answer-changing link using existing evidence first, or use
`count_estimate` with a justified estimate and explain why no further productive check
remains. `entity_ledger` reports `established_distinct_subtotal` (a source-claimed
lower bound), `provisional_entity_count`, and unresolved pairs. For such estimates,
`count_summary.included_count` uses that subtotal; the best estimate is **not** forced
to the lower bound. Unknown identities are neither automatically merged nor split.
For complementary questions, establish the population and the unique participating
entities in the derivation; generic unnamed remainder slots do not prove distinctness.

The ledger validates references, grouping consistency and arithmetic, not visual
truth. The existing reviewer receives identity records only for entity-count tasks
and checks whether their visual justification supports the requested answer. The
fixed-tool harness receives the same question-dependent reasoning/review guidance;
its older evidence interface does not use the new structured entity ledger. No new
API review pass, mandatory tracker call, or automatic GPU submission is added.

## Files and tests

- `external_results.py`: source/plan validation, staging, query/inspection, evidence
  provenance and trace preservation.
- `server.py`: final MCP server; reuses v2 source/SAM3/D4RT/evidence implementations.
- `evidence_repair.py`, `v2_preserve.py`, `tracking_workflow.py`: isolated extensions
  for artifact integrity, trace preservation and final-stage instructions.
- `scripts/evaluation/inference/expanded_evaluation.py`: final-answer launcher.
- `scripts/evaluation/inference/expanded_pipeline.py`: staged orchestration and grading.

```bash
tools/video_mcp_v2/.venv/bin/python -m unittest discover \
  -s tools/video_mcp_expanded -p 'test_*.py' -v
```

Tests use synthetic video and model outputs, a local fake agent for the real evaluator
lifecycle, and a real MCP subprocess. They do not call paid APIs, download models or
submit Slurm jobs. A live model inference/answering run is still needed to assess
the selected adapter's actual accuracy on the video.

## Research cache and specialized-model reruns

```bash
bash scripts/evaluation/run_deepseek_failed10_expanded.sh \
  --tag failed10_cached_01 \
  --research-cache scripts/evaluation/results/research_cache/failed10
```

The cache path is bound to the pipeline tag. Independent discovery and a saved
candidate snapshot are required before `model_library_lookup`/`model_library_read`.
The model cannot enumerate cached alternatives. Acquisition and integration can
use `model_library_recipes` only for the exact already selected repository revision.
Source documents remain subject to dataset exclusions and ordinary quality gates.
See the root README for the cache contents, expiry and audit files.

Final QA tools:

- `external_model_catalog`: available measurements, rerun availability and requests.
- `external_model_submit`: reuse a prepared checkpoint/adapter/environment for a
  different interval or frame step; identical requests are deduplicated.
- `external_model_status`: wait for the existing request and adopt completed results.
  Omit `wait_seconds` for the configured wait, or use `0` for immediate status.
  `VR_EXTERNAL_WAIT_SECONDS` defaults to 21600 in the expanded launcher and controls
  both the blocking budget and MCP timeout (maximum 86400).
- `external_model_logs`: bounded Slurm diagnostics for requests in this question.
- `external_model_query` / `external_model_inspect`: read and inspect the returned
  model ID using the ordinary observation/event evidence workflow.

Up to 12 distinct rerun requests may be made per question, with at most one pending
request per prepared model. An execution success has an initially uncertain visual
assessment; source inspection is still required. Reruns cannot alter the adapter,
checkpoint, preprocessing or ROI. Missing/changed builds require integration again.
`external_model_recipes.json`, `model_builder_requests.json` and result hashes are
preserved with the answering trace, including pending-job metadata on interruption.
