# DeepSeek video harness: context for future sessions
Earlier consistency-check validation (October 2): 95 baseline and 107 D4RT tool tests passed.
Read-only replay of the failed 20261001_232600_554774 ledger flags changed
premises E7b5e80d56511 and Ec2230971317a while the answer stays 8, requesting
reconsideration. This verifies detection, not that a new model run will answer
correctly. No live model evaluation or GPU job was launched for this change.



This is a handoff for the work through the successful September 30, 2026
volleyball evaluation and subsequent OpenD4RT checkout. Use the code and saved
traces as the authority when conversational descriptions differ.

## Purpose and constraints

We are improving DeepSeek's visual reasoning on 77 evaluation questions.
Earlier runs guessed plausible event sequences. Text-prompted SAM3 also
confused tiny moving targets with people or graphics. The response was better
temporal inspection, geometric initialization, identity verification, and
persistent evidence.

- Let the model choose objects, prompts, frame windows, and seeds.
- Do not supply reference answers, known successful coordinates, or preselected
  tracking results in autonomous evaluation.
- Focus guidance on visual evidence and mask/identity quality, not a volleyball
  counting recipe. Current guidance does mention a tiny volleyball as an example.
- No per-session SAM3 call-count limit. Pending jobs are not tracking evidence.
- Keep integration in the parent repository, outside the DeepSeek submodule.

## Architecture and tools

`scripts/evaluation/inference/agent_evaluation.py` copies the video into a
temporary question workspace and launches the DeepSeek CLI through `npx`.
The configured model is `deepseek-flash`. Its ordinary shell and image-reading
tools remain available. `tools/video_mcp/deepseek.patch.yml` connects a Python
MCP server over stdio. Discovery exposes tool schemas/instructions; results
contain actual images plus structured metadata. FFmpeg/FFprobe and motion
analysis run on CPU; SAM3 inference runs separately in Slurm GPU jobs.

All tool names below have the prefix `mcp__video__`:

| Tool | Purpose |
| --- | --- |
| `video_info` | Dimensions, frame count, FPS, duration, time conventions. |
| `video_frames` | Overview or explicit frames, fixed crops, labeled sheets and coordinate mappings. |
| `video_motion_candidates` | Short-window motion proposals, clean views, trajectories, and magnified seed previews for all candidates. Ranking is not identity. |
| `video_motion_inspect` | A chosen candidate's exact seed and neighboring clean source frames. |
| `sam3_submit` | Text prompts, a directly selected point, or a reviewed motion candidate as a geometric seed. |
| `sam3_status` | Wait for or inspect a requested job. |
| `sam3_tracks` | Completed track inventory, mask-presence statistics, color-coded sheets. |
| `sam3_inspect` | Consecutive clean crops beside one track's mask, with source-coordinate mappings. |
| `video_evidence_record` | Record/list/update observations and uncertainties; submit a final review. |

Indices are zero-based. Points/ROIs use original encoded pixels, not coordinates
from resized composites. Geometric labels are display names, not text queries
or identity proof. Track IDs are scoped to their run. Tracks do not detect events.

## SAM3 execution and verification

`sam3_inference.py` starts a video session, adds a prompt, propagates through
the video (backward as needed before a nonzero seed), then closes the session.
Text prompt lists use separate sequential sessions and merge outputs; they do
not jointly reason about the concepts. Outputs include manifests, per-frame
JSON, mask arrays, and colored overlays. Current on-demand inference processes
all source frames; it does not automatically trim/resample the input.

The launcher enables two queue profiles: PLI (account `pli_x`, partition
`pli`, QoS `pli-low`, H100) and `karthikn` with `gpu-test` QoS and an
A100 request. Here `gpu-test` names a profile/QoS, not a hardcoded partition.
The controller prefers an available/running result or earlier predicted start
and cancels the pending alternative when appropriate. Unknown estimates do not
establish a winner. Candidate results have separate directories.

`sam3_jobs.py` caches requests under `tools/video_mcp/sam3_jobs`, keyed by
video content, prompt/seed, threshold, checkpoint metadata, interpreter, and
runner fingerprints. Results are exposed only after the agent requests them.
Completed results are staged into its workspace. Request state and reviewed
motion candidates survive MCP restarts.

Defaults: six-hour blocking wait per tool request, 25-hour total evaluation
ceiling. Point requests automatically return clean/mask seed previews. The
model must check the intended object near the seed, then inspect forward and
backward for spill, distractors, drift, and occlusion. Bad text detections should
lead to actual geometric retries using visible seeds, not repeated synonyms.

## Evidence audit and repair

`tracking_workflow.py` provides shared instructions. The old instruction to
provide a "best visual estimate" was removed from evaluation configuration.

`video_evidence.py` records source/image hashes, inspection IDs, source frames,
literal observations, separate interpretations, actors, assessments, and gaps.
Supported intervals require cited frame coverage. Revising an uncertain entry
to supported requires new image content and a resolution note.

`evidence_repair.py` checks review freshness, source/image references, matching
`ANSWER:` value, relevant uncertain entries, and pending SAM3 dependencies.
As of October 1, failed checks **and explicit abstentions** resume the same CLI
session/workspace with specific gaps while budget remains, up to
`VR_EVIDENCE_MAX_REPAIRS=3` follow-up turns. All share the original deadline.
Both MCP variants ask recovery turns to reconsider full-frame context and excluded
regions, using the model's own uncertainties or review limitation. No known seed,
object class, or answer is supplied. A valid abstention becomes terminal after the
follow-up budget (immediately if zero); timeouts and resume failures stay unresolved.
This cap is independent of unlimited SAM3 calls. Unresolved results preserve
raw text but an empty prediction; `grading/judge.py` must not recover rejected
guesses from that text. Session export supports parent v3/v4 logs and resumes.

**This is a mechanical workflow audit, not independent visual verification.**
DeepSeek decides whether observations are supported and uncertainties matter.
Confident errors can pass. Python does not semantically classify prose caveats.
Accepted means the checks passed, not that the answer was independently proved.

## Successful run

- Tag: `deepseek_sam3_motion_select_20260930_230819_983565`.
- Trace: `scripts/evaluation/results/agent_traces/deepseek_sam3_motion_select_20260930_230819_983565/0073__volleyball__volleyball-0002-pt10/`.
- Predictions: `scripts/evaluation/results/agent_predictions_deepseek_sam3_motion_select_20260930_230819_983565.jsonl`.
- Video: `volleyball-0002-pt10.mp4`, 640x360, 200 frames, 25 FPS, 8 seconds.
- Video SHA-256: `9e21e668f97e19cbaafc644f1af7c5f03e0f5f11c3a1209f63f6e6721fdce51d`.
- Question: "How many times is the ball hit in total?"
- Answer: **4**, matching the reference. Audit accepted the initial turn:
  **zero repair turns**. Runtime was about 24.8 minutes.
- Session: `session-b227ee9d-ad29-4445-9d4c-8f23c1029d5d`.
- 105 agent steps (prediction field named `num_turns`), 80 image attachment
  occurrences, 17 ledger inspections, five supported entries, one review.

Actual calls: 46 shell, 37 `read_image`, one `video_info`, seven
`video_frames`, three `video_motion_candidates`, one `video_motion_inspect`,
three `sam3_submit`, two `sam3_tracks`, seven `sam3_inspect`, and six
`video_evidence_record`. The ledger alone does not contain every image seen.
Custom shell analysis and its image outputs also contributed.

| Request ID | Agent-selected initialization | Successful GPU job |
| --- | --- | --- |
| `d1d891eb47506ba7c9927502effd15e251932d7d2d155302667f3c12b39f129c` | Text `volleyball`, `ball`; frame 0; threshold 0.5 | 14803945 |
| `541c0b630beb1c2f69d61bf1868eebf0b1a414e621dd2429ae155d54caa00472` | Point (269,58), frame 90, label `ball` | 14804347 |
| `43ce00a38d86f1bf84c06ff0bfc2050a12762491b0f06095c88b92dfc4fcb7b8` | Point (265,68), frame 130, label `ball2` | 14805197 |

All used the `gpu_test` result; PLI alternatives were canceled. The point
submissions used direct coordinates chosen by the agent, not automatic selection
of a fixed motion candidate. These historical seeds must not become defaults
for autonomous evaluation.

Its interpretation: serve (~42), reception (~69-70), set (~107), attack (~131),
excluding the toss. It discussed a possible faint block graze in prose but
marked all ledger entries supported. This illustrates the audit's semantic
limitation. One correct result is not an ablation or evidence of 100% accuracy.

## Preservation bundle

Local folder: `tools/run_archives/deepseek_volleyball_4_20260930/`.
Portable sibling: `deepseek_volleyball_4_20260930.tar.gz`, with a SHA-256 sidecar.
The archive directory is ignored by Git; this handoff is tracked.
Read the bundle's `README.md`, `manifest.json`, `SHA256SUMS`, and
`attachments/index.html` for its inventory and images in trace order.

Contents: exported trace/ledger images, original compressed session, referenced
image attachments, prediction record, source video, all three SAM3 job trees
(both queue candidates, logs, inputs, masks, overlays, metadata), integration
code/config snapshot, and provenance. It excludes credentials/unrelated sessions.

The temporary agent workspace was already deleted. Unexported scratch files
cannot be recovered as original files; commands survive in the session and
viewed images survive in the attachment store. Weights and installed environments
remain external dependencies. Code/config are snapshotted at archive creation,
not asserted to be a fully recorded inference-time environment. This is a local
copy on the same filesystem, not an off-cluster backup. Keep this analysis bundle
out of agent workspaces: prediction records include reference answers.

## Running and validation

From the repository root with `DEEPSEEK_API_KEY` exported:

```bash
bash scripts/evaluation/run_deepseek_motion.sh
```

Defaults: one volleyball question and one worker. Override `VIDEO`, `TAG`,
`LIMIT`, `WORKERS`, `TIMEOUT`, or `VR_EVIDENCE_MAX_REPAIRS`. The launcher
adds Node/npx from the `dsh` conda environment to PATH. Evaluation needs Python
with PyYAML; MCP uses `tools/video_mcp/.venv`; Slurm uses the SAM3 environment.
Autonomous mode sets `DEEPSEEK_STAGE_SAM3=0`; the older `=1` mode stages
precomputed results and is an assisted experiment.

The preceding implementation had 80 passing tests:

```bash
tools/video_mcp/.venv/bin/python -m unittest discover -s tools/video_mcp -p 'test_*.py'
```

`scripts/evaluation/dsh_noweb.yml` disables web-search/fetch tools, and the
prompt prohibits external answers. Shell access is not a complete network or
filesystem isolation boundary; these restrictions alone do not certify absence
of contamination.

## OpenD4RT and Git

`models/Open-d4rt` is a parent-repository submodule:
`https://github.com/Lijiaxin0111/Open-d4rt.git`, initially pinned to
`403290a6e7ea6262a1f20f8c02d5461cd7b6c9b3`. It is an unofficial PyTorch D4RT
implementation for 3D point correspondence and dynamic scene reconstruction.
Both 32-frame and 48-frame checkpoint files were found locally.
It was not integrated in the archived baseline and was not used in the successful run.
Future integration should validate inference behavior; geometric predictions
do not establish semantic identity or prove interactions.

Harness changes/submodule registration were committed as
`834b768602bc1e607ff87c18f248843780c4cab2`
(`Add evidence-grounded DeepSeek video tracking`).
Existing changes inside MaP, SpaTrackerV2, and co-tracker are unrelated.

## Subsequent D4RT integration (October 1, 2026)

A separate copy now exists at `tools/video_mcp_d4rt`. The original
`tools/video_mcp` source/cache remains unchanged. The new copy has its own
installed CPU MCP environment and retains all nine original tools, adding
`d4rt_submit`, `d4rt_status`, `d4rt_tracks`, and `d4rt_inspect` (13 total).

It submits OpenD4RT point inference to Slurm using the existing `d4rt` conda
environment and local 48-frame checkpoint by default. Requests specify 1..64
agent-selected points on a seed frame, a start frame, 2..48 selected frames,
and a frame step. The checkpoint's smaller capacity is enforced if using the
32-frame variant. Outputs provide 2D pixels, 3D target/reference-camera
coordinates, predicted visibility and raw confidence. Clean/marked frame
inspections enter the same evidence ledger. This is single-window point tracking;
dense reconstruction and cross-window 3D alignment are not implemented.

The new cache is `tools/video_mcp_d4rt/d4rt_jobs`; copied SAM3 tools also use
their own cache. D4RT supports the same dual queue profiles, waits, and caching.
Pending D4RT requests block the copied evidence audit. The evaluator preserves
its request audit and completed arrays/manifests before workspace cleanup.

Run the new variant with:

```bash
bash scripts/evaluation/run_deepseek_d4rt.sh
```

The shared evaluator now accepts `DEEPSEEK_VIDEO_TOOL_DIR` and
`VR_VIDEO_PYTHON`; defaults still select the original tools. The new launcher
sets both explicitly. Details and environment overrides are in
`tools/video_mcp_d4rt/README.md`.

Validation: 90 CPU/MCP/mocked-scheduler tests passed; the actual downloaded
checkpoint's keys and tensor shapes match its model config in a metadata-only
load. The D4RT runner imports in the GPU environment. No real D4RT GPU inference
or paid DeepSeek evaluation was launched while implementing this copy.
The historical successful answer-4 run and its archive predate D4RT.

## D4RT Python compatibility fix (October 1)

The October 1 D4RT evaluation's two requests failed before model inference:
`sam3_stage.file_sha256` used `hashlib.file_digest`, unavailable in the GPU
Python 3.10 environment. The D4RT copy now hashes files incrementally with
`hashlib.sha256`. `sam3_stage.py` is included in the D4RT request code fingerprint,
so new submissions do not reuse failures from the old helper. Existing logs and
cached artifacts remain intact.

Validation includes hashing/staging tests in Python 3.10.21 and the real inference
input-validation path on the volleyball source, deliberately stopped at the CUDA
requirement. This does not establish successful GPU inference; a fresh Slurm run
is still required.

## Claim-level recovery implemented (October 1)

Both MCP variants now expose structured `claim_reviews` in the evidence review
API: entry_id, alternative, check, inspection_ids, and finding. Recovery feedback
includes supported and rejected claims as well as uncertain ones. Follow-ups must
review all requested/current answer-relevant entries and cite at least one new
inspection with new image content since the previous attempt. Same-video, frame
intersection, image integrity, and required fields are validated. Initial attempts
retain backward-compatible acceptance; follow-ups enforce the claim review.
Existing retry budgets, deadlines, and final abstention behavior are preserved.

Guidance asks the model to challenge both assertions and rejections, distinguish
tracker failure from wrong seed identity, inspect clean source context, and revise
affected entries and dependent conclusions. Claim findings do not automatically
change entry assessments. The supervisor cannot verify visual truth, prose logic,
or identify premises the model never records. See either MCP README for the API
example and limits. Records and snapshots are included in the normal trace export.

Claim-review validation: all 88 SAM3-only and 100 D4RT-variant tests passed,
including MCP field round-trips and recovery freshness/reference checks. No live
model evaluation or GPU job was launched for this change.

## Optional-tracking replica (October 2)

`tools/video_mcp_optional_tracking` is a separate source copy of `video_mcp_d4rt`.
It retains all 13 tools, geometric seeding, queue behavior, and the strict evidence
gate described above. Its model-facing introduction, MCP instructions, recovery
guidance and SAM3 responses prioritize source inspection. SAM3 and D4RT are optional
for resolving a specific missing observation; failed text detection does not force
a geometric retry. It also asks the agent to revisit omitted intervals and justify
identity matches using more than similar clothing or position. No target, seed,
reference answer, or successful-run artifact is supplied.

The original harness policy remains available unchanged. A small shared evaluator
hook lets the replica override the introduction while preserving the original
default prompt. Generated outputs and environments were not copied; the launcher
can reuse the existing D4RT MCP Python dependencies while executing replica code.
Default SAM3/D4RT job caches belong to the replica.

From the repository root:

```bash
VIDEO=basketball-0001-pt1.mp4 LIMIT=1 bash scripts/evaluation/run_deepseek_optional_tracking.sh
bash scripts/evaluation/run_deepseek_sports_optional_tracking.sh
```

These save under `scripts/evaluation/results/optional_tracking/` and
`scripts/evaluation/results/sports_optional_tracking/`, respectively. The sports
wrapper selects the same eight categories, currently 27 questions, sequentially
by default. Set `DRY_RUN=1` on the sports wrapper to preview without evaluation.

Validation: all 115 replica tests passed, including unchanged gate logic, original
prompt preservation, replica launcher selection and MCP tool integration. Shell
syntax and the sports dry run passed. No live model evaluation or GPU job was
launched; improved accuracy remains to be measured. See the replica README.

### Dynamic frame inspection in the replica

Only `tools/video_mcp_optional_tracking` now exposes duration-aware `video_frames`:
`overview` aims at two-second timestamp spacing (minimum six target samples,
maximum 48 per call), `sequence` returns consecutive source frames from an interval
start or around a timestamp (default 16), and `refine` inserts frames in the largest
temporal gaps between caller-supplied frame anchors (default eight new frames).
Count, interval, spacing and crop are configurable; exact frame indices remain
supported. This is deterministic timestamp sampling, not AKS or scene detection.
Long clips may hit the cap and require further interval inspection.

Up to six sheets of eight frames are returned per call after one decode pass.
Each sheet has its own evidence inspection ID, valid only for its displayed frames.
Metadata reports omitted ranges; previous-frame hints do not count as observed
evidence, and sampling metadata is not session-wide coverage. Existing tracking
inputs, provenance enforcement and acceptance checks are unchanged.

Guidance now asks for a brief question-driven investigation plan after the overview:
needed observable facts, relevant objects/relationships/intervals, and an inspection
that could distinguish plausible interpretations. Plans are revised from observations;
sequences and crops resolve temporal/spatial ambiguity, while tracking stays optional.
Planning is instruction guidance, not a new mandatory acceptance gate.

Validation: all 124 replica tests passed, including irregular timestamps, refinement,
multi-sheet MCP responses and rejection of evidence cited from the wrong sheet.
No live evaluation or GPU job was launched. Existing replica launch commands apply.

### Review safeguards after the optional-tracking volleyball run

The optional run scored 1/4 exact matches, like the baseline. Its total-hit answer
was 5 rather than the baseline's 8: it found four candidate contacts but added an
unobserved launching event near/before the clip boundary. It also treated a premise
omitted from audit targets as if independently verified. Another answer labeled an
unsupported estimate as inference, illustrating the mechanical gate's limits.

The replica's initial instructions and repair feedback now explicitly distinguish
initial states from in-interval events, require review of all answer-changing
assumptions (including inferred additions and scope), and forbid treating audit
silence as independent verification. Necessary unresolved premises must be retained.
No benchmark answer, seed or event sequence is prescribed. The mechanical gate is
unchanged. All 29 evidence-repair tests passed. Codec-tool scope was subsequently
clarified as representing compressed-video motion vectors over time (see below).

### Codec motion-vector tool

The optional-tracking replica now exposes `video_codec_motion` (14 tools total).
It uses CPU PyAV/FFmpeg decoding with export_mvs on the original video, in a bounded
2..24-frame window selected by the agent. It returns CLEAN/vector pairs, source
timestamps, raw or median-subtracted residual displacement arrows, numerical
summaries, and time-versus-X/Y activity heatmaps. ROI, threshold, arrow cap, zoom and
display gain are configurable. Past/future reference signs are explicit; exact
reference frames are unknown, so vectors are not velocities or identity tracks.
Missing exports, including intra-coded frames, are not interpreted as no motion.

All ROI block vectors are saved in ignored `codec_motion_reports/*.json.gz` files.
Each paired sheet gets a provenance-linked inspection ID; the derived temporal
plot does not claim an additional source observation. Referenced reports are
hash-checked and preserved with the evaluation trace. No target, seed or answer is
selected automatically. Guidance tells the agent to verify clean consecutive frames
before using vector cues to choose a SAM3/D4RT seed. This adds no GPU jobs.

PyAV 19.0.0 is installed in the existing D4RT MCP dependency environment reused by
the replica; pyproject declares the dependency and Python 3.12+ requirement. The
original harness source and GPU environments are unchanged. Real H.264 extraction
was smoke-tested on the volleyball clip without invoking a model or scheduler.

Validation: all 131 optional-tracking harness tests passed. The new checks exercise
real H.264 I/P/B-frame exports, subpixel/reference-direction conventions, residual
offsets, variable timestamps, missing exports versus filtered arrows, MCP discovery
and images, per-sheet provenance, and report preservation/tamper rejection. The
paired panels and temporal heatmap were visually inspected. Generated reports are
gitignored. Existing optional-tracking launchers expose the tool automatically;
no live DeepSeek evaluation or GPU job was submitted.

## Current policy: answers and evidence quality separated (October 1)

This supersedes the strict claim-coverage/fresh-image and uncertainty-rejection
rules above. Both variants retain completed answers with partial/unreviewed
evidence (`accepted_with_uncertainty`). The evaluator exports `evidence_rating`
and `answer_uncertain` separately; grading preserves the explicit answer.
Unknown/rejected references, corrupt artifacts, pending jobs and harness failures
remain blocking. Explicit final abstention is never replaced with an earlier guess.

`decision_entry_ids` chooses claims that distinguish candidate answers; omitted
means answer-relevant uncertain entries, while [] ends optional recovery without
upgrading evidence quality. Background claims no longer require reviews and old
claims are not sticky. `claim_reviews` are optional, with provenance checks when
provided. Existing images may justify a revised interpretation; `resolution_note`
is still required when promoting uncertain entries. Reviews may cite uncertain
observations and explain an inference using partial trajectories, actor actions,
and temporal continuity. No continuous track or perfect certainty is required.
The existing retry budget and shared deadline remain in force. Historical outputs
are unchanged. See either MCP README for the current API and limits.

Current-policy validation: 90 SAM3 and 102 D4RT tool tests passed, including
answer retention, grading, sparse evidence, MCP fields and provenance safeguards.
No live evaluation or GPU job was launched for this policy change.


## Conclusion consistency implemented (October 2)

Both MCP variants now snapshot the evidence IDs cited by each conclusion review.
The supervisor compares claim assessments, observations, interpretations,
uncertainties, and frame intervals across reviews. Changed/removed premises or a
changed answer trigger bounded reconsideration even if `decision_entry_ids` is
empty. Repeated unexplained review writes cannot erase the earlier basis. Legacy
ledgers reconstruct snapshots from revision history. Historical runs are unchanged.

The review API adds `conclusion_update`: explain how revised premises affect the
answer and dependent claims; retaining the same answer requires surviving support.
Instructions reject filling observation gaps with typical timing or expected
activity sequences, and warn against using projected image speed alone to reject
identity. They contain no known answer, sport-specific sequence, or seed coordinates.

This supersedes only the ability of an empty decision list to bypass an unexplained
basis change. Answers with partial evidence remain scoreable at the existing repair
limit; provenance/technical failures remain blocking. The audit reports
`conclusion_consistency` and its before/after claim snapshots. It detects recorded
changes and requires an explanation, but cannot judge semantic correctness or
uncited premises. A fresh model run is needed to assess whether reasoning improves.


## Current acceptance tightened (October 2, after the six-answer rerun)

This supersedes the permissive retry-limit policy above. Both MCP variants require
`answer_support` in a final review: kind (observation/inference/estimate/insufficient),
derivation from cited observations to the exact answer, and unresolved_entry_ids
for necessary premises. Declared estimates, missing support, unresolved necessary
premises, stale reviews and unexplained conclusion changes trigger repair and remain
unaccepted at the limit. Every cited uncertain premise (including supported entries
with a nonempty uncertainty) needs a structured claim_review. Empty decision lists
cannot waive these checks. Raw responses remain saved; unresolved answers are not
scored as predictions. Partial observations can still justify a reviewed inference.

There is no mandatory fresh-image quota, exhaustive background review, fixed seed,
known answer, or sport-specific instruction. Existing retry budgets and provenance
checks remain. These checks enforce structure and declared support, not visual truth
or semantic entailment; a mislabeled estimate can still pass. See the updated MCP
READMEs for the full contract and mechanical checks. Historical traces are unchanged.

Stricter-support validation: all 100 baseline and 112 D4RT tool tests passed,
including estimate rejection at the retry limit, unresolved necessary premises,
required uncertainty reviews, legacy support omission, MCP field round-trips, and
continued acceptance of reviewed inferences from partial observations. No live
model evaluation or GPU job was launched for this change.
