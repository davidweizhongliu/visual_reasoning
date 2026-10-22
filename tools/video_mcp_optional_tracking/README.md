# Video MCP with optional tracking

This is a source replica of `tools/video_mcp_d4rt` with its 13 tools plus
`video_codec_motion` (**14 tools total**) and separate answer scoring, evidence ratings, and optional logic review.
Its instructions prioritize source-video inspection
and question-driven investigation. SAM3 and D4RT are optional tools for a specific
uncertainty. Failed detection does not require another tracking attempt.

The replica has its own source and default job caches. Generated results, virtual
environments and caches were not copied. The launcher reuses the existing D4RT
MCP Python dependencies unless a local .venv or VR_VIDEO_PYTHON is provided;
the executed server and imported tool code come from this replica. GPU environments
and model weights are shared. No GPU model is loaded by the MCP process.

The model-facing introduction, MCP instructions, tracking guidance, recovery text,
and SAM3 result guidance all use the optional policy. Seeding procedures apply
after choosing tracking. Guidance also asks the agent to inspect omitted intervals
and justify identity matches beyond similar clothing or positions. It contains no
reference answer, predefined target, successful-run output or seed coordinates.
The mechanical evidence gate, tracking capabilities, and queue policies are unchanged.

## Adaptive frame inspection

The replica's `video_frames` now supports three selection modes. These are
deterministic timestamp-based methods, not AKS, scene detection, or semantic ranking.
SAM3/D4RT input sampling is unchanged.

| Mode | Selection | Default |
| --- | --- | --- |
| `overview` | Uniform timestamps across the requested interval, with a duration-dependent budget | Aim at 2-second spacing, at least 6 target samples, capped at 48 |
| `sequence` | Consecutive original frames from `start_seconds`, or centered on `center_seconds`, within the requested interval | 16 frames |
| `refine` | Add new frames by repeatedly splitting the largest temporal gaps between supplied `previous_frame_indices` | 8 new frames |

Set `count` (1..48) to override the budget. In overview mode,
`overview_spacing_seconds` changes the automatic spacing target. The 48-frame cap
can leave large gaps on longer clips; narrow the interval for further inspection.
Short clips or duplicate nearest timestamps can yield fewer samples than requested.
Refinement accepts up to 512 anchor indices and only fills between the first and
last anchors within the requested interval. With no remaining gaps it returns a
clear error; choose another interval or crop. Supplied anchors are hints, not
verified evidence that those frames were previously viewed.

Example MCP arguments (times are illustrative):

```json
{"video_path":"clip.mp4","mode":"overview"}
{"video_path":"clip.mp4","mode":"sequence","center_seconds":3.0,"count":24}
{"video_path":"clip.mp4","mode":"refine","previous_frame_indices":[0,24,48],"count":8}
```

Exact `frame_indices` requests still override temporal selection, now allowing
up to 48 indices. All modes support `roi` and `tile_width` (128..640); crops retain
original coordinates and are not upscaled. Each call decodes its selected frames
once and returns up to six sheets of eight frames, as alternating metadata/image
blocks. Each sheet has its own `inspection_id`, valid only for its displayed frames.

`sampling` metadata includes the selected indices, selection policy, scope and
`omitted_frame_ranges`. Overview also reports its actual maximum sample gap and
whether the automatic budget hit the cap. Sequence provides the next source frame
and timestamp for continuation. Refinement reports the gaps remaining after adding
its new frames to the supplied anchors. These are call-local sampling diagnostics,
not a claim of continuous or session-wide observed coverage.

After the overview, the agent is instructed to give a brief investigation plan:
what observable facts answer the question, which objects/relationships/intervals
matter, and what inspection could distinguish plausible interpretations. It then
uses sequences, crops or refinement and revises the plan as observations change.
This is guidance rather than a new acceptance gate; SAM3/D4RT remain optional.

The initial instructions and repair feedback also distinguish the requested temporal
scope from assumed earlier causes. An initial state does not establish an event
inside the clip or establish the type of action that produced it. The agent must
review assumptions whose removal would change the answer, including extra inferred
events and identity/completeness claims, even when absent from the audit targets.
Unresolved necessary premises must remain explicit. Audit silence and accepted
status are not visual verification or evidence supporting a particular answer.
The optional-tracking variant preserves best answers with support gaps for scoring;
provenance validation remains strict.

## Codec motion over time

`mcp__video__video_codec_motion` inspects the original video's compressed block
motion vectors on CPU. It accepts a 2..24-frame consecutive window and an optional
source-pixel ROI. No model API, Slurm job, re-encoding or optical-flow fallback is used.

```json
{
  "video_path": "clip.mp4",
  "start_frame": 20,
  "frame_count": 12,
  "roi": [100, 40, 220, 140],
  "vector_view": "residual",
  "min_magnitude": 1,
  "max_arrows": 64,
  "arrow_gain": 2,
  "zoom": 3
}
```

Times and coordinates in this example are illustrative, not supplied benchmark seeds.
The response contains:

- CLEAN/vector panel pairs for every requested frame, four frames per sheet, with
  source frame numbers, timestamps, picture types and separate inspection IDs.
- Cyan arrows for past-reference blocks and magenta for future-reference blocks.
  Arrows are anchored at current block centers and oriented toward increasing time.
- A temporal activity image: rows are source frames, columns are horizontal/vertical
  position bins, and brightness is the maximum selected displacement magnitude in
  each bin. It uses all ROI vectors above the threshold, independent of the arrow cap.
  This derived plot is not a further source-frame inspection or a linked trajectory.
- Numerical summaries and a gzip JSON report containing all exported vectors for
  blocks intersecting the ROI, including vectors hidden by display filters.

`raw` displays forward-oriented reference displacements. `residual` (default)
subtracts the full-frame median separately for past/future references, providing a
rough camera-translation correction. It cannot reliably remove zoom, rotation or
large foreground motion; compare both views. `arrow_gain` changes drawn lengths
only; raw values remain unchanged. `zoom` magnifies source pixels, capped at 512
pixels per panel. The largest `max_arrows` above `min_magnitude` are displayed;
omitted arrows are reported rather than interpreted as absence of motion.

These are compression prediction vectors, not optical flow or semantic tracks.
The reference sign does not identify the exact reference frame or elapsed time, so
offset magnitudes are pixels per reference displacement, not velocity. Small objects
can share blocks with the background. Keyframes and some decoders may export no
vectors, which the tool reports explicitly without treating the scene as static.
See the [FFmpeg vector definition](https://ffmpeg.org/doxygen/trunk/structAVMotionVector.html).

DeepSeek is instructed to use the vectors as search cues, inspect the CLEAN panels,
and verify an intended object over adjacent frames before passing a point to SAM3
or D4RT. It chooses the window, ROI and seed itself; this tool is optional.

Reports live in the workdir's ignored `codec_motion_reports/`. Reports referenced by
registered inspections are hash-checked and copied into evaluation traces before
workdir cleanup, alongside the paired evidence images. Large arrays stay in reports;
tool responses include bounded summaries. Decode work uses the existing command
timeout and rejects source-timeline mismatches.

The replica now requires Python 3.12+ and `av==19.0.0`. PyAV was installed into the
existing MCP dependency environment used by its launcher. A separate installation
of this replica includes the dependency through `pyproject.toml`. No GPU environment
or model weights need changing.

## Run an evaluation

From the repository root, with `DEEPSEEK_API_KEY` exported and the evaluator's
Python/PyYAML available:

```bash
VIDEO=basketball-0001-pt1.mp4 LIMIT=1 bash scripts/evaluation/run_deepseek_optional_tracking.sh
```

Defaults inherit the common launcher's single-video smoke test and one worker.
Override `VIDEO`, `TASKS`, `TAG`, `LIMIT`, `WORKERS`, or `TIMEOUT` as needed.
Predictions and traces go to `scripts/evaluation/results/optional_tracking/` by
default, configurable with `RESULTS_SUBDIR`.
This run can make paid model calls and submit GPU jobs.

For the same eight sports categories (27 questions in the current local dataset):

```bash
DRY_RUN=1 bash scripts/evaluation/run_deepseek_sports_optional_tracking.sh
bash scripts/evaluation/run_deepseek_sports_optional_tracking.sh
```

This defaults to sequential execution and saves under `results/sports_optional_tracking/`.
The existing sports launcher still defaults to the original D4RT variant.

The launcher explicitly selects this directory via `DEEPSEEK_VIDEO_TOOL_DIR`,
uses the available MCP Python described above, and enables independent
three-queue D4RT and SAM3 requests (`triple` mode). It inherits autonomous target selection
(`DEEPSEEK_STAGE_SAM3=0`), evidence review/repair, and the original final-answer
contract. It does not inject a ball seed, reference answer, or previous result.

Direct MCP launch from a workspace containing a video is also supported:

```bash
python /path/to/visual_reasoning/tools/video_mcp_optional_tracking/run_deepseek.py \
  "Inspect clip.mp4 and use tracking if it helps answer the question."
```

Direct CLI use exposes the evidence tool and instructions but does not execute
the evaluator's post-answer repair loop.

Automatic follow-up turns are disabled by default. Set
`VR_EVIDENCE_MAX_REPAIRS=1` (or higher, up to 20) to resume the same conversation
for targeted recovery. When enabled, the model is asked to revisit only claims
that could distinguish competing answers, and all turns share the original
deadline. Abstention remains valid; no guessed answer or known tracking seed is
supplied.

## New tools

Names have the prefix `mcp__video__`.

| Tool | Function |
| --- | --- |
| `d4rt_submit` | Submit agent-selected source points and a bounded video window to a Slurm GPU job. |
| `d4rt_status` | Await an existing request; stages completed results into this workspace. |
| `d4rt_tracks` | List point IDs, seed, reference camera frame, selected source frames/timestamps, and predicted visibility counts. |
| `d4rt_inspect` | Show clean source crops beside predicted points and return numerical 2D/3D samples. Registers evidence inspection IDs. |

Example request schema (coordinates/window are illustrative, not benchmark seeds):

```json
{
  "video_path": "clip.mp4",
  "points_xy": [[120, 80], [140, 95]],
  "seed_frame": 12,
  "start_frame": 0,
  "frame_count": 32,
  "frame_step": 1,
  "labels": ["selected point A", "selected point B"]
}
```

Choose 1..64 visible points, all on the selected seed frame. Coordinates are
original encoded pixels with a top-left origin. Labels are display names, not
text queries. A point may be selected from a visually verified SAM3 mask or
motion candidate; the agent passes its actual original coordinates explicitly.
No automatic mask-to-point conversion or target selection is performed.

The model input is exactly `start_frame + i * frame_step` for `i=0..frame_count-1`.
The seed must be among these frames. The request must fit the source and the
checkpoint's capacity (32 or 48 frames; absolute tool maximum 48). This first
integration uses single-window inference, without long-clip stitching or dense
scene/camera reconstruction. Request additional windows explicitly when needed.

`frame_step=1` preserves consecutive frames. Larger steps sample the video, and
the manifest records the original frame/timestamp mapping. Missing source frames
are never interpolated. Broad samples can miss short events and change the
model's temporal sampling; inspect consecutive source frames to resolve them.

After completion, inspect e.g.:

```json
{
  "video_path": "clip.mp4",
  "results_path": "d4rt_results/<request_id>",
  "track_ids": ["P1"],
  "frame_indices": [11, 12, 13],
  "roi": [80, 40, 180, 140],
  "zoom": 3
}
```

Use only selected source indices, up to eight per call. Left panels are clean
pixels, right panels contain points: circles mean predicted-visible, crosses
mean predicted-hidden. Crops remain fixed across frames; panels are capped at
512 pixels. Inspect near the seed first, then farther forward/backward. Do not
trust geometry through an identity change, occlusion, or scene cut.

## Geometry and limitations

D4RT returns point correspondence rather than SAM3-style segmentation masks.
`xyz_camera` is expressed in each target frame's camera; `xyz_reference`
uses the **first selected frame's camera**, which need not be the seed frame.
Separate requests do not share a reference coordinate system or identity namespace.
Do not compare their 3D coordinates as though they were aligned.

3D units/scale are model estimates, not calibrated meters. Raw confidence is
uncalibrated; visibility is a model prediction, not proof that an object is absent.
Nonfinite and out-of-frame predictions remain raw in arrays; inspection JSON
uses null for nonfinite numbers. They are not clamped to plausible locations.

Geometry alone does not establish identity, contact, physical distance, or the
correct answer. Source-frame verification remains necessary. D4RT inspection
images can be cited in the same evidence ledger as SAM3 and clean frames.
The copied evidence audit rejects finalization with pending D4RT dependencies;
like the original audit, it does not judge semantic correctness.

## Jobs, environment, and outputs

Defaults can be overridden by environment variables:

| Variable | Default |
| --- | --- |
| `D4RT_REPO` | Parent repo's `models/Open-d4rt` |
| `D4RT_CHECKPOINT` | `checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG/opend4rt.ckpt` beneath that repo |
| `D4RT_MODEL_CONFIG` | `model.yaml` beside the checkpoint |
| `D4RT_PYTHON` | `/scratch/gpfs/KARTHIKN/dl3533/conda/envs/d4rt/bin/python` |
| `D4RT_PRECISION` | `bfloat16`; `float32` is also supported |
| `VR_D4RT_JOB_ROOT` | This directory's ignored `d4rt_jobs/` |
| `VR_SAM3_QUEUE_MODE` | Launcher: `triple`; direct MCP: `pli` |
| `VR_D4RT_QUEUE_MODE` | Inherits SAM3's mode; launcher default: `triple`, direct MCP default: `pli` |
| `VR_D4RT_WAIT_SECONDS` | Launcher: 21600; otherwise inherits SAM3 wait, default async |
| `VR_VIDEO_PYTHON` | Replica's .venv if present; otherwise existing D4RT MCP Python |

`triple` mode submits each new SAM3 or D4RT request to all three profiles:

| Profile | Account | Partition | QoS | GPUs |
| --- | --- | --- | --- | --- |
| `pli` | `pli_x` | `pli` | `pli-low` | 1 H100 |
| `gpu_test` | `karthikn` | Account default | `gpu-test` | 1 A100 |
| `pli_lc` | `dl3533_pli_x` | `pli-lc` | `pli-lc` | 8 GPUs, one exclusive node |

The `pli_lc` allocation matches `test_pli_lc.slurm`: it reserves a full node;
the inference process still uses one GPU. Outputs are isolated by profile.
A completed result or running job wins immediately; otherwise the controller
selects the earliest predicted start once all viable pending candidates have
estimates. Pending alternatives are canceled after selection. Jobs already
running are never canceled by this selection logic.

Set `VR_SAM3_QUEUE_MODE=dual VR_D4RT_QUEUE_MODE=dual` to use only the original
two profiles, or `pli` for the original single queue. Existing cached results
and submissions retain their recorded routing and are reused without new jobs.
There is no per-session D4RT call-count cap.

Requests are cached by source hash, points/window/labels, checkpoint size/mtime,
model-config hash, precision, interpreter, and upstream/runner source hashes.
Identical requests reuse the cache; no unrequested results are exposed.
Changes to installed dependencies or weight content without metadata changes
are not fully fingerprinted. Do not move/delete active job directories.
Jobs can outlive an evaluator timeout.

Each job contains its copied video, request, scheduler records/logs, and:
- `manifest.json`: completion, source hash, points, frame mapping, geometry conventions, provenance.
- `tracks.npz`: `uv_source` [Q,T,2], `xyz_camera` and `xyz_reference` [Q,T,3],
  `visibility`, `visibility_logits`, `confidence_raw` [Q,T].

Results are staged under `d4rt_results/<request_id>`. The evaluator preserves
`d4rt_requests.json`, completed arrays/manifests, and evidence images with the
trace before deleting the temporary workspace. Credentials/model weights are
not copied into staged results.

## Installation and checks

The existing CPU environment can run this replica immediately:

```bash
tools/video_mcp_d4rt/.venv/bin/python -m unittest discover -s tools/video_mcp_optional_tracking -p 'test_*.py'
```

The GPU environment and checkpoint must already exist on shared storage. The
runner strictly loads the selected checkpoint/config and uses CUDA. FFmpeg and
FFprobe must be available on submission and compute nodes.

CPU tests use actual FFmpeg, MCP stdio, synthetic predictions and mocked Slurm.
They do not establish GPU inference quality or downstream answer accuracy.
A real D4RT GPU run and DeepSeek evaluation remain separate validation steps.

To install separate dependencies, create `.venv` here and install this directory
with `pip install -e`. Do not install the replica into the original harness's venv:
their top-level module names overlap. Direct script execution selects this copy.

`README-sam3.md` is historical implementation documentation; its paths and
prescriptive tracking workflow describe the original harness, not this variant.
Use this README and `tracking_workflow.py` for the current policy.

## Answer support and bounded recovery (October 2)

Acceptance now requires a current evidence review, valid cited observations, and
an explicit `answer_support` declaration. This supersedes the earlier policy that
retained unreviewed answers or unexplained premise changes at the repair limit.

```json
{
  "action": "review",
  "video_path": "clip.mp4",
  "answer": "left",
  "evidence_ids": ["E..."],
  "conclusion": "The before/after positions establish leftward displacement despite an occlusion.",
  "answer_support": {
    "kind": "inference",
    "derivation": "The identified object is left of its earlier position in the cited source frames; its intermediate path is not needed to determine net displacement.",
    "unresolved_entry_ids": []
  },
  "decision_entry_ids": [],
  "claim_reviews": [{
    "entry_id": "E...",
    "alternative": "The later object could be a distractor.",
    "check": "Compare appearance and surrounding actors before and after the gap.",
    "inspection_ids": ["I..."],
    "finding": "Explain the observed identity cues and whether uncertainty could change the answer."
  }]
}
```

`answer_support.kind` is `observation`, `inference`, `estimate`, or `insufficient`.
`derivation` must explain how the cited observations yield the exact answer,
including necessary intermediate inferences. `unresolved_entry_ids` lists premises
still needed to determine the answer, even if no productive check remains. An
estimate cannot be relabeled as an inference to pass. Typical timing, expected
activity, or a plausible midpoint cannot replace missing observations.

The automatic supervisor checks:

- The final `ANSWER:` agrees with the latest review and abstention outcome.
- The ledger/review exists, is current, cites evidence, and explains the conclusion.
- The support declaration is well-formed and honestly classifies the answer basis,
  including estimates and unresolved necessary premises.
- Every cited uncertain entry, including an entry marked supported with nonempty
  uncertainty, has a structured `claim_reviews` record. References must belong to
  the same source, intersect the claim interval, and identify unchanged images.
- Cited evidence is not rejected or unknown; source and image hashes still match.
  Supported entries need inspected frames throughout their recorded interval.
- Requested tracking jobs are terminal. Pending SAM3/D4RT jobs block completion;
  a failed tracker does not preclude an answer established by other observations.
- Changed/removed cited premises or a changed answer require `conclusion_update`
  explaining the revised derivation. Repeated review writes do not erase an
  unexplained change. Historical bases can be reconstructed from ledger revisions.

Missing support, declared estimates, unresolved necessary premises, missing premise
reviews, stale reviews, and unexplained changes appear in `support_errors`. They
request bounded same-session recovery but do not suppress the final answer at the
retry limit. An empty `decision_entry_ids` cannot erase them. Predictions remain
scoreable with `accepted_with_uncertainty`: unresolved inferences are `partial`,
while estimates or missing support are `unsupported`. Support issues remain in
the audit; scoring eligibility is not a claim that the reasoning is sound.
Technical/provenance failures appear in `hard_errors` and block scoring. Missing
answers, incomplete tool jobs, execution failures, invalid references and changed
source/image hashes still leave the scored prediction empty. The agent's latest
answer is used; the harness does not choose a candidate using the reference answer.

Partial tracking and residual uncertainty do not automatically invalidate an
answer: an explicit, reviewed inference can still be `accepted_with_uncertainty`.
Uncited background observations need no exhaustive review, and existing images may
suffice. Promoting uncertain entries still requires `resolution_note`. There is no
SAM3 call-count cap. The existing `VR_EVIDENCE_MAX_REPAIRS` (default 0) and shared
`TIMEOUT` bound recovery; explicit final abstention is never replaced by an earlier
numeric guess. Historical run artifacts are unchanged.

These are structural/provenance checks, not an independent visual or logical
judge. DeepSeek still supplies the observations, classification, derivation and
review findings. A false observation or an estimate mislabeled as inference can
still pass. `supported` describes the model's assessment, not certified truth.
No known answer, sport-specific rule, fixed seed, or successful-run evidence is
provided. No perfect-track or fresh-image quota is imposed.

## Supply precomputed WASB ball detections

To give each evaluation session the ResTrackNetV2 CSV and annotated video already
produced for `volleyball-0002-pt10.mp4`, set `DEEPSEEK_API_KEY` in your shell, then
run from the repository root:

```bash
bash scripts/evaluation/run_deepseek_wasb_optional_tracking.sh
```

This evaluates all four questions for that video sequentially (`LIMIT=0`,
`WORKERS=1`). Use `LIMIT=1 bash scripts/evaluation/run_deepseek_wasb_optional_tracking.sh`
for a single-question smoke test. It uses the optional-tracking harness and its
existing evidence checks, model configuration, tracking queues, and timeout.
It does not run WASB inference again.

The default inputs are the source video under `datasets/fable_test_data/` and
`models/WASB-SBDT/predicts/volleyball-0002-pt10_ball.csv` plus
`volleyball-0002-pt10_predict.mp4`. Override `VIDEO` and `WASB_PREDICTIONS_DIR`
for another video with matching generated files, or explicitly set all three:

```bash
export DEEPSEEK_WASB_SOURCE_VIDEO=/path/to/source.mp4
export DEEPSEEK_WASB_CSV=/path/to/source_ball.csv
export DEEPSEEK_WASB_VIDEO=/path/to/source_predict.mp4
```

The source must match every selected evaluation video's SHA-256. CSV rows must
cover all source frames in order, with matching timestamps; the annotated video
must match source dimensions, FPS, and frame count. This validates the supplied
association and timeline; it does not certify the detections' accuracy.

Every session receives copied files under `wasb_results/`: `ball.csv`,
`annotated.mp4`, and `manifest.json`. The prompt describes the CSV and tells the
agent how to inspect the annotated video using `video_frames`. Predictions are
optional inspection cues. Claims and evidence reviews still refer to the clean
original video; inspection IDs from the annotated video belong to a different
source. Missing detections do not imply absence, and `blob_area` is not confidence.

Results go to `scripts/evaluation/results/wasb_optional_tracking/`. Each trace
preserves the exact supplied files, their hashes, and `initial_prompt.txt`; the
prediction record includes `wasb_inputs` provenance. The default timestamped tag
keeps each run separate. These inputs are opt-in: the ordinary optional-tracking
launcher receives no WASB files unless the three environment variables are set.

## Independent logic review (opt-in)

The structural evidence gate does not establish that a derivation is valid.
Enable a separate reviewer for future runs with:

```bash
VR_LOGIC_REVIEW=enforce LIMIT=1 \
  bash scripts/evaluation/run_deepseek_wasb_optional_tracking.sh
```

This adds paid calls to the existing `api.deepseek.com` provider using
`DEEPSEEK_API_KEY`. The default reviewer is `deepseek-flash`, configurable with
`VR_LOGIC_REVIEW_MODEL`. It is a fresh API call with no tools or session history,
not another turn of the answering agent. No gold answer or preferred previous
count is supplied. The input is the question, candidate derivation, cited ledger
observations/interpretations, and up to 12 hash-checked evidence images distributed
across the cited timeline. Crops, frame indices and omitted-image counts are
explicit; unseen frames are not treated as observed. These may include clean/overlay
pairs, whose markings remain predictions. This bounded packet is not the full video.

Local rules flag boundary timing, missing detections, contact counts inferred from
trajectory arcs, and correlated tracker agreement. They direct attention but do
not reject an answer on keywords. The reviewer must quote an actual premise,
provide a concrete counterexample consistent with the observations, explain its
impact on the answer, and name a specific discriminating check. For example,
already rising at frame 3 does not rule out a hit during frames 0–2. This does not
establish either candidate count as correct.

Candidates with a derivation and valid provenance receive this review even when
they have support gaps, estimates, or unresolved necessary premises. Missing
review material is recorded as a skip; hard errors and explicit abstention are
not sent for review. In `enforce` mode, concrete findings trigger focused feedback
in the same answering session, sharing its repair count/deadline. The reviewer
cannot prescribe a replacement answer or require abstention merely because
uncertainty remains. At the retry limit, the latest candidate remains scoreable
with `unsupported` evidence and the findings intact; no earlier answer is restored.
API/schema failures or an inconclusive reviewer stop further review-driven repair
and retain a scoreable candidate with explicit unavailable/inconclusive metadata.
A complete `no_issue_found` result does not certify correctness or erase support gaps.

Modes: `off` (default, no reviewer API calls), `shadow` (record findings without
changing the evidence rating or feedback), and `enforce` (apply findings to the
evidence rating and request bounded repair; not a veto on scoring). Review calls are capped at 120 seconds each and the remaining
shared deadline, with 16384 output tokens and low reasoning effort. No automatic
API retry or unbounded reviewer conversation is used. The answering model and
reviewer may share failure modes; fresh context is not an independent ground truth.

Traces contain `logic_review_NN.request.json` (system instructions and metadata;
images are referenced by path/hash) and `.response.json` (verdict, findings, model,
usage, or error). Evidence images are preserved by the existing trace exporter.
Credentials are not written. Reviewer token usage is recorded separately in
`logic_review_usage`; the existing answering-agent cost field excludes reviewer
charges.

Prediction records now retain `initial_prediction`, `reviewed_prediction`,
`candidate_predictions`, and `answer_changed_during_review`, independently of the
gated `prediction`. Compare them locally against the evaluation labels *after*
the run (these labels never go to the reviewer):

```bash
python tools/video_mcp_optional_tracking/compare_review.py \
  scripts/evaluation/results/wasb_optional_tracking/agent_predictions_deepseek_YOUR_TAG.jsonl
```

This reports exact-match initial/final/gated correctness and improved/regressed
counts. It also reads historical `evidence_repair_attempts` when candidate fields
are absent. It performs no model calls or semantic answer extraction.

Offline regression tests cover the frame-3 boundary flaw, valid opening-contact
and net-displacement arguments, targeted feedback, input isolation, image tampering,
truncation/timeouts, review modes, and candidate preservation. Mocked reviewer
responses verify orchestration, not real reviewer accuracy. Measure that accuracy
with explicit shadow/enforce runs before claiming an improvement.

## Malformed provider tool JSON

The optional-tracking patch adds `MALFORMED_RESPONSE` to DeepSeek's native bounded
retry policy alongside the existing transient failure codes. The ceiling remains
five retries after the initial model request. A provider response containing
invalid tool JSON is discarded and regenerated within the same model step and
session, using the already-completed tool history. Its tool calls are not executed,
and argument strings are not heuristically repaired. These are transport/protocol
retries, not evidence-repair turns; the evaluation's shared wall-clock deadline
still applies. Exhausting the retries records a harness error as before.

This handles errors such as `DeepSeek Messages stream: tool input is invalid JSON`,
including control-token fragments inside a JSON key. It does not address the
correctness of the model's observations or its answer. The independent logic
reviewer makes no tool calls and uses a separate non-streaming request.

A completed failed evaluation has already cleaned its temporary workspace. Launch
again with a fresh tag (the launcher generates one by default); reusing the old
`TAG` resumes the result file and skips rows already recorded, including failures.
Historical traces and results are not rewritten by this fix.

Verified with the installed published dsh `0.2.0-rc.2` against a localhost SSE
server: a malformed response is regenerated with identical conversation messages,
prior completed tool effects occur once, companion calls in the invalid batch are
not executed, and persistent malformed JSON stops after six requests total. Run
these optional integration tests by setting `DSH_TEST_CLI` to `dsh/lib/bin.js` and
`DSH_TEST_NODE` to the Node executable, then running `test_provider_retry.py`.
No external API or real credentials are used by those tests.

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

For `video_evidence_record(action="review")`, put the summary inside `answer_support`.
Keep unresolved candidate claims in `unresolved_entry_ids` and cite source observations
in the derivation. The fixed harness checks declaration consistency; it does not
mechanically count events or certify that the declared subtotal is complete.

These changes do not regrade existing results. Use a fresh run tag to evaluate the
new behavior; offline regression tests check implementation contracts, not accuracy.
