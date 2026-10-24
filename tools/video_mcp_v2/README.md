# Video evaluation harness v2

This is an independent snapshot plus new event/reasoning and model-research tools. It does not import
from or modify `video_mcp_optional_tracking`, its launcher, or its evaluator. The
snapshot's original source hashes are in `origin_manifest.json`. SAM3 and D4RT use
the existing read-only model checkpoints and GPU Python environments; new MCP and
specialist dependencies, request caches, DSH sessions, and results are separate.

## Run

From `visual_reasoning`, with `DEEPSEEK_API_KEY` already exported:

```bash
# No inference, downloads or Slurm submissions; validates dataset selection.
DRY_RUN=1 bash scripts/evaluation/run_deepseek_fable_all_v2.sh

# One question for the first paid smoke run.
LIMIT=1 bash scripts/evaluation/run_deepseek_fable_all_v2.sh

# All 77 locally available questions; separate results and traces.
bash scripts/evaluation/run_deepseek_fable_all_v2.sh
```

`WORKERS`, `LIMIT`, `VIDEO`, `TASKS`, `QGREP`, `TAG`, `TIMEOUT`, `RESULTS_SUBDIR`, and
`PYTHON_BIN` retain their usual meanings. Results default to
`scripts/evaluation/results/fable_v2/`. Use a fixed `TAG` to resume a run. No WASB
CSV, annotated video, or precomputed WASB results are staged.

Malformed tool arguments have a separate syntax-recovery allowance: after DSH's
five provider retries fail, `VR_JSON_RECOVERY_ATTEMPTS` (default `2`, range `0`–`5`)
allows same-session continuations with parser feedback and smaller-call guidance.
These use the original answer timeout and do not change evidence/logic repair
limits or validation. See the expanded pipeline's
[recovery details and trace files](../video_mcp_expanded/README.md#malformed-tool-json-recovery).

Environments are installed with:

```bash
bash tools/video_mcp_v2/setup.sh --specialists
```

The specialist environment inherits PyTorch from the existing D4RT conda runtime,
but installs its own Transformers and associated packages. Setup does not install
into D4RT or the active MCP environment. Resolved dependencies are recorded in the
two `requirements-*-lock.txt` files. Transformers is pinned at 4.57.1; the agent
runtime is pinned at `@deepseek-ai/dsh@0.2.1-rc.2`.

## What changed

1. **Question contract.** The agent records event/quantity semantics, source interval,
   opening-action convention, output unit/rounding, and ambiguity before observations.
   Alternate interpretations/answers are retained in the trace. The dataset and its
   grading key are unchanged; ambiguous answers are not automatically accepted.
2. **Small evidence interfaces.** `record_observation` attaches matching source image
   IDs from the latest inspection call when omitted. `resolve_event_candidate` records
   candidate decisions, alternatives, source observations and possible duplicates.
   `submit_evidence_answer` computes counts, sums, means, differences and ratios;
   MCQ and other answers can use manual derivations. Numeric rounding is half-up.
   An included count cannot silently omit an included event. Zero counts still need
   source observations and coverage reasoning.
3. **Focused repair.** The supervisor asks for one productive check, then a changed
   observation/event and recomputation. Revisions require an explanation. Unresolved
   events can remain uncertain; they do not force an answer change or abstention.
   A repeated evidence/answer state stops the loop. Invalid source provenance and
   pending jobs still block acceptance. The default ceiling remains three repairs.
4. **Compact critic.** Independent review uses at most six image sheets, 24 event
   rows and 24 observations, prioritizing a current target and recording omissions.
   It requests at most two findings, 2,048 output tokens and disabled extended
   thinking. Invalid findings are discarded individually; an unsupported verdict
   with no valid findings becomes inconclusive. Transport/429/selected 5xx failures
   get one retry under the existing shared deadline. Critic outages do not erase
   productive local repair requests. No critic verdict certifies correctness.
5. **Derived signals.** `track_query` calculates velocity/acceleration, closest
   approach, direction-change candidates, region crossings and discontinuities.
   D4RT queries use one result's coordinate system; SAM3 queries use box centers.
   Derivatives never bridge missing, hidden or skipped frames. Proximity and turns
   are not contact labels. `video_audio_candidates` maps energy rises to source
   frames and explicitly reports absent audio. Synchronization and semantics still
   need source verification.
6. **Specialist models.** The broker discovers capability-specific Hugging Face
   models, returns usage-card excerpts, resolves immutable revisions, enforces a
   download-size ceiling, and hashes downloaded weights/configuration. Inference
   executes offline in separate Slurm jobs, with model/source hashes and prediction
   provenance. It uses the existing pli, gpu-test and pli-lc queue race.
7. **Selective independent derivations.** A low/medium-confidence or unresolved
   initial submission receives two fresh derivations over source observations and
   images. They do not receive the candidate answer, event decisions or each other's
   response. On disagreement, a third call adjudicates. A conflicting suggestion
   requests verification by the original agent; it never silently overrides the
   event table. This runs at most once per question. Usage is recorded separately
   as `second_opinion_usage` and in `second_opinions.json`.
8. **Repository-guided custom models.** The agent can search fixed technical
   capability categories on GitHub and Hugging Face, inspect complete pinned
   README/source/configuration files, follow repository links that appeared in a
   returned document, and author an inference adapter from those instructions.
   An online Slurm stage downloads and builds the selected repositories without
   the video or raw evaluation prompt. A second stage runs the adapter with the
   video and GPU but without a network or project-tree mount.

## Specialist scope

| Capability | Implemented adapter | Input |
|---|---|---|
| `audio_events` | Transformers audio classification | Up to 30 seconds, sliding one-second windows |
| `action_recognition` | Transformers video classification | Up to 30 seconds; classification for that window |
| `object_detection` | Transformers object detection | Up to 48 selected source frames |
| `object_state` | Transformers image classification | Up to 48 selected source frames |
| `pose` | Transformers VitPose | Up to 48 frames, 1–8 inspected person boxes in original xywh pixels |

The agent selects a discovered `model_id`, downloads it, submits an inference job,
awaits `specialist_status`, then reads `specialist_results`. These outputs propose
observations; the agent must inspect the relevant source frames before using them
as event evidence. A failed job is reported explicitly. No weights are downloaded
or Slurm jobs submitted merely by launching the server.

The standard broker accepts safetensors and standard model/processor configs. It
rejects repositories requiring `trust_remote_code` and architectures outside its
implemented adapters. Model discovery does not promise that the most downloaded
model is suitable for a particular video.

## Custom repository workflow

For specialized models such as a bespoke `.pth.tar` sports tracker, the agent can:

1. call `model_repository_search` with one of the fixed capability names;
2. inspect a candidate using `model_repository_files` and
   `model_repository_read` at its immutable commit;
3. follow an exact GitHub or Hugging Face repository link from a returned document
   with `model_repository_follow`;
4. write the documented adapter and submit selected repositories, PyPI packages,
   requirements files, and weight URLs through `model_builder_submit`;
5. await `model_builder_status`, read `model_builder_results`, and verify decisive
   predictions against source frames.

The builder downloads GitHub archives and Hugging Face snapshots only at recorded
40-character revisions. Additional HTTPS weight URLs must occur verbatim in a
document already returned from a selected repository. Requirements are filtered
to reject alternate indexes, editable URLs, Git URLs, and direct HTTP dependencies.
The queue race submits private build/result directories to `pli`, `gpu-test`, and
`pli-lc`, preventing two candidate jobs from writing the same environment.

Repository documents and setup code are untrusted. The online bubblewrap stage has
internet access and sees the build plan, adapter, selected source repositories, the
base Python environment, and an empty output directory. It does not mount the video,
dataset tree, project checkout, home directory, DSH state, or provider tokens. The
offline inference stage sees the copied video and completed build, has no network,
and does not mount the project checkout or home directory. It exposes the system
libraries and GPU devices needed for inference. This boundary depends on the host
kernel and bubblewrap; it is not a virtual machine. An adapter can also be incorrect
even when it runs successfully, so its predictions remain hypotheses until source
inspection supports them.

The agent has no unrestricted shell, filesystem, plugin installation, delegation,
or general-web tools in this profile. Instead, its scoped repository tools expose
GitHub and Hugging Face technical material without accepting the evaluation prompt,
video name, arbitrary search text, dataset ID, or benchmark query. Search uses fixed
capability queries; repositories are pinned before file content is returned. This
reduces direct answer lookup but cannot prove that a public model, repository, or
document has never encountered benchmark material. Standard broker card output is
limited to usage/architecture sections and omits result/benchmark sections.

The launcher checks the resolved DSH profile before paid inference and fails if a
restricted plugin is enabled. This check matters: older DSH builds did not apply
`disabled: true` consistently. The pinned version's resolved configuration has
been checked; changing `DSH_PACKAGE` still requires the preflight to pass.

## Configuration and ablations

| Variable | Default | Purpose |
|---|---|---|
| `VR_LOGIC_REVIEW` | `shadow` | Record reviewer findings without changing the answer or evidence gate; `off` and `enforce` remain available |
| `VR_SECOND_OPINIONS` | `off` | Set `uncertain` to opt into an additional independent derivation |
| `VR_EVIDENCE_MAX_REPAIRS` | `0` | Automatic follow-up turns are opt-in; set 1–20 to enable them |
| `VR_SAM3_QUEUE_MODE` | `triple` | Existing SAM3 queue profiles |
| `VR_D4RT_QUEUE_MODE` | SAM3 mode | Existing D4RT queue profiles |
| `VR_SPECIALIST_QUEUE_MODE` | SAM3 mode | Specialist queue profiles |
| `VR_MODEL_BUILDER_QUEUE_MODE` | `triple` | Custom builder queue profiles |
| `VR_MODEL_MAX_BYTES` | 4 GiB per model | Download ceiling, configurable by operator |
| `VR_MODEL_BUILDER_MAX_BYTES` | 20 GiB per request | Repositories and documented artifacts ceiling |
| `VR_MODEL_CACHE` | v2 `model_cache/` | Pinned specialist weights |
| `VR_SPECIALIST_PYTHON` | v2 `.specialist-venv/bin/python` | Offline adapter runtime |

The critic and independent derivations add paid model calls. Setting logic review
`off` does not turn off the separately controlled independent derivations. Disable
both explicitly for an event-only ablation. Independent calls share the question's
deadline; their agreement is not evidence of accuracy. New tool structure and the
restricted profile are experimental changes, so compare on the same questions.

## Code map

- `server.py`, `v2_tools.py`: existing source/tracking tools and new MCP interfaces.
- `events.py`: question contracts, observations, candidate decisions, arithmetic.
- `video_evidence.py`: image hashes, source provenance, history and trace export.
  V2 state lives under `event_harness` in `video_evidence.json`.
- `evidence_repair.py`: supervisor loop, concrete repair targets, no-progress stop.
- `logic_review.py`, `review_base.py`: compact critic and snapshot provenance helpers.
- `second_opinion.py`: independent derivations and adjudication.
- `track_analysis.py`, `audio_events.py`: deterministic numerical proposals.
- `model_broker.py`: capability discovery, model cards and pinned downloads.
- `specialist_jobs.py`, `specialist_inference.py`, `run_specialist.sbatch`: offline GPU jobs.
- `repository_browser.py`: pinned GitHub/Hugging Face discovery, file reading, and link policy.
- `model_builder_jobs.py`, `model_builder_worker.py`, `build_model_locally.sh`, `run_model_builder.sbatch`:
  validated plans, online builds on the submitting host, bubblewrap isolation, offline Slurm
  inference, and provenance.
- `model_environment.py`: isolated per-request uv/conda environments with selected Python
  versions, validated repository environment YAML, resolved package inventories and offline
  runtime support. `model_builder_submit(environment=...)` shares the same implementation
  as the [inference stage](../video_mcp_inference/README.md#model-environments).
- `sam3_queue.py`: shared three-profile scheduling; duplicated jobs have private outputs.
- `v2_preserve.py`: specialist/broker/audio trace preservation.
- `deepseek.patch.yml`, `verify_profile.py`: tool boundary and runtime preflight.
- `scripts/evaluation/inference/agent_evaluation_v2.py`, `config_v2.yaml`: isolated evaluation entry point/config.

## Validation

```bash
tools/video_mcp_v2/.venv/bin/python -m unittest discover -s tools/video_mcp_v2 -p 'test_v2.py' -v
tools/video_mcp_v2/.venv/bin/python -m unittest discover -s tools/video_mcp_v2 -p 'test_orchestration.py' -v
tools/video_mcp_v2/.venv/bin/python tools/video_mcp_v2/test_model_builder.py -v
tools/video_mcp_v2/.specialist-venv/bin/python tools/video_mcp_v2/test_specialist_runtime.py -v
```

These exercise real MCP image/metadata calls, event arithmetic, ambiguous/unresolved
states, evidence tampering, incomplete/invalid critic findings, transient retries,
independent-derivation blindness, no-progress repair, and simulated three-queue
specialist completion. Builder tests also cover fixed search policy, exact-link
authorization, adapter validation, private queue directories, the offline adapter
contract, and actual bubblewrap network/workspace hiding. The runtime test uses tiny
random local model weights and CPU inference. Real pretrained specialist quality,
live custom builds, GPU execution and paid DeepSeek end-to-end accuracy still
require a smoke evaluation.

API references used during implementation:
[DeepSeek thinking controls](https://api-docs.deepseek.com/guides/thinking_mode/),
[HF model discovery](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api),
[pinned downloads](https://huggingface.co/docs/huggingface_hub/en/guides/download),
[GitHub repository search](https://docs.github.com/en/rest/search/search#search-repositories),
[GitHub repository contents](https://docs.github.com/en/rest/repos/contents).

## Balanced counting

Counting instructions and independent reviewers check both omissions and unsupported
additions. A verified subtotal does not establish the requested total. Unresolved
candidates stay explicit; neither zero nor one is assigned automatically. The agent
must define the counted unit, inclusion rule and start/completion boundary, then
review omissions, exclusions, identity merges and duplicates. Tool continuity alone
does not prove semantic identity or an event.

Count reviews store `answer_support.count_summary` with integer `included_count`
and `estimated_total`, plus nonempty `counting_rule`, `omission_review`,
`exclusion_review`, `duplication_review` and `estimate_reason` strings. The final
answer must match `estimated_total`. An estimate above the included subtotal must
remain `kind="estimate"`; a lower answer first requires revising erroneous inclusions.
The critic receives the summary. An estimate with a valid count summary does not
request repair solely for being an estimate; missing premises and concrete reviewer
findings still request repair. These declarations support auditing, not proof of
visual correctness. Existing ledgers without the optional summary remain readable.

Pass `count_summary` directly to `submit_evidence_answer`. `operation="count"`
continues to compute the included subtotal exactly. `operation="count_estimate"`
requires the summary and returns its estimated total while preserving included,
excluded and uncertain candidates and the included subtotal in the trace. Unresolved
candidates without a count summary request review instead of silently contributing
zero. Estimates may equal the subtotal or account for missing events beyond recorded
candidates when the source supports that inference; hypothetical events are not added
automatically. Numeric sums/ratios and manual MCQ answers keep their existing behavior.

These changes do not regrade existing results. Use a fresh run tag to evaluate the
new behavior; offline regression tests check implementation contracts, not accuracy.
