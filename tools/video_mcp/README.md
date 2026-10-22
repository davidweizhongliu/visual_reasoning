# External video tools for DeepSeek

This directory belongs to the parent `visual_reasoning` repository. Commit its Python files, manifests, overlays, and tests normally on `dev`; no changes or fork of `models/deepseek-harness` are needed.

DeepSeek launches this Python server over MCP stdio. The server uses local FFmpeg/FFprobe and returns JSON metadata plus an actual image attachment. It does not call another language model or require a GPU. SAM3 runs separately in Slurm GPU jobs requested by the agent. The MCP server submits jobs, polls their status, and stages completed results without importing GPU dependencies. These tools do not detect contacts or events.

## Install

From the repository root, with Python 3.11+ and `ffmpeg`/`ffprobe` on PATH:

```bash
python -m venv tools/video_mcp/.venv
tools/video_mcp/.venv/bin/python -m pip install -e tools/video_mcp
```

The environment is ignored by Git. Direct dependencies are pinned in `pyproject.toml`. MCP uses the supported 1.x SDK interface; its version is pinned to avoid a breaking upgrade to 2.x.

## Run one task

Put Node and `npx` on PATH, for example `export PATH="/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dsh/bin:$PATH"`. The evaluator can use your existing Python with PyYAML; the MCP server uses its own `.venv`. Export `DEEPSEEK_API_KEY` in the launching shell. Run from a workdir containing only the video you want the agent to inspect:

```bash
python /path/to/visual_reasoning/tools/video_mcp/run_deepseek.py \
  "Use the video tools to inspect clip.mp4. Describe the visible sequence."
```

The wrapper pins `@deepseek-ai/dsh@0.1.5-rc.2`, adds both overlays, and exports the absolute server location. Override the package using `DSH_PACKAGE` if needed. It uses `DSH_HOME` when set, otherwise the ignored `tools/video_mcp/.dsh` directory. Model credentials use the harness's existing configuration. Running a task makes model API requests.

The overlay creates eight tools: `mcp__video__video_info`, `mcp__video__video_frames`, `mcp__video__video_motion_candidates`, `mcp__video__video_motion_inspect`, `mcp__video__sam3_submit`, `mcp__video__sam3_status`, `mcp__video__sam3_tracks`, and `mcp__video__sam3_inspect`. stdout is reserved for MCP protocol messages; server logs go to stderr.

## Run through the existing evaluator

From the repository root:

```bash
AGENT=deepseek DEEPSEEK_VIDEO_TOOLS=1 TAG=video_tools_v1 \
  VIDEO=volleyball-0002-pt10.mp4 LIMIT=1 WORKERS=1 \
  python scripts/evaluation/inference/agent_evaluation.py
```

With `DEEPSEEK_VIDEO_TOOLS=1`, the agent chooses its own tracking targets and
requests SAM3 through the tools. **No precomputed targets or seeds are supplied
by default.** Use this for autonomous evaluation:

```bash
AGENT=deepseek DEEPSEEK_VIDEO_TOOLS=1 DEEPSEEK_STAGE_SAM3=0 \
  TAG="sam3_autonomous_$(date +%Y%m%d_%H%M%S)" \
  VIDEO=volleyball-0002-pt10.mp4 LIMIT=1 WORKERS=1 TIMEOUT=3600 \
  python -u scripts/evaluation/inference/agent_evaluation.py
```

The timeout includes queueing and inference. It is a wall-clock ceiling, not a
promise the GPU job will start within an hour. The run can make model API calls
and submit GPU jobs. Completed outputs are only revealed after the agent makes
a matching request. `sam3_requests.json` is preserved beside each evaluation's
transcript, including requested prompts/points, job IDs, and last observed status.
The evaluator exports the parent session rather than a delegated child session.

For the older **assisted** experiment, explicitly set `DEEPSEEK_STAGE_SAM3=1`.
This indexes completed directories under `tools/video_mcp/sam3_outputs` at startup,
stages video-hash matches, and lists those preselected runs in the prompt. Override
that root with `DEEPSEEK_SAM3_RESULTS_DIR=/absolute/path`. An explicitly configured
missing root is an error; a missing default root disables assisted staging.

`DEEPSEEK_VIDEO_TOOLS=1` appends the MCP overlay after the configured `deepseek_patch`. Each server is scoped to that question's copied-video workdir. Without this flag, the existing evaluation path is unchanged. With the flag and no explicit `TAG`, results default to the separate `video_tools_autonomous` tag. Use a fresh tag for each experiment; the runner resumes existing results.

The evaluator uses its configured harness package; `DSH_PACKAGE` can explicitly pin it. Existing web restrictions and prompt suffixes still apply. The tool itself only reads video files within the question workdir, but this does not sandbox the agent's other shell/file tools or prevent all benchmark contamination.

## On-demand SAM3 jobs

The model inspects the question/video, decides whether tracking helps, and chooses
its targets. `sam3_submit(video_path, prompts=...)` accepts 1..4 text concepts.
Alternatively it accepts `point_xy=[x, y]`, a zero-based `prompt_frame`, an optional
`label`, and up to eight `negative_points_xy` on that frame. The label is a display
name, not a semantic query. Text and point prompts are mutually exclusive.

For a motion seed, the agent first calls `video_motion_candidates`, compares the
clean crops, and calls `video_motion_inspect` on its chosen candidate. It passes
`motion_report_id` and `candidate_id` to `sam3_submit`, which resolves the inspected
seed's source coordinates. No candidate, object class, or target location is
selected for it. Direct `point_xy`/`prompt_frame` remains available for a better
point the agent independently verified. Coordinates are original encoded pixels.
A revised point or concept is a new request. All source frames are processed at
the original frame rate; this version does not resample or trim the input.

Submission returns `request_id`, `job_id`, and a state. Call
`sam3_status(request_id, wait_seconds=30)` while continuing other frame analysis.
Only `status="complete"` includes a usable `results_path` for `sam3_tracks`.
For point-seeded jobs, the first completed submit/status response also includes
paired clean/mask images from five neighboring frames around the requested seed.
This happens automatically, including cache hits, without another tool call.
The response retains `verification_status="unverified"`; a preview is evidence
for the model to assess, not an identity verdict. If rendering fails, the JSON
contains `inspection_error` and the explicit `inspection_request` to retry.
Queued, running, unknown, and failed requests are not tracking evidence. The
model must inspect the masks and original video to detect identity drift.

Jobs use `run_sam3.sbatch` (PLI by default for direct submissions). The evaluation
launcher enables dual-queue submission as described below.
The launching host needs `sbatch`, `squeue`, and `sacct`. GPU Python/checkpoint
settings follow `SAM3_PYTHON`, `SAM3_CHECKPOINT`, and `HF_HOME`. Both the submission
host and compute nodes must see the repository, checkpoint, and cache on shared
storage. Job inputs are copied into the persistent cache before submission, so
cleanup of an evaluation workdir cannot remove a queued job's input.

The cache defaults to ignored `tools/video_mcp/sam3_jobs`; override it with
`VR_SAM3_JOB_ROOT` on shared storage. Requests match by video content, prompt/seed,
threshold, checkpoint path/size/mtime, Python path, and runner code fingerprints.
Simultaneous identical requests share a job. Cached results never appear until
the agent asks for that exact request. Existing manually prepared `sam3_outputs`
are not searched by this cache. Invalidate the cache after changing model-library
or environment contents in place; those versions are not fully fingerprinted.

SAM3 requests have no per-session call-count limit. The old
`VR_SAM3_MAX_REQUESTS` setting is no longer used; responses do not expose a
remaining-call countdown. The agent can try additional visible seeds as needed.
Identical requests still reuse their cached job/results. The backend does not
silently retry failed or uncertain submissions. Operator diagnostics are in `<cache>/<request-id>/job.json`,
`submission.out`, `submission.err`, `slurm.out`, and `slurm.err`. If sbatch's response is uncertain, check the scheduler
before retrying. After resolving a failed job, move its terminal cache entry aside
to allow a fresh submission. Do not move active entries. Jobs may outlive an
evaluation timeout; use their recorded job IDs with `squeue`/`scancel` when needed.
There is no automatic cancellation because another evaluation may share the job.

Completed results are copied independently into the agent workspace. Staged
manifests retain the local video name and hash but remove absolute source and
checkpoint paths. Original cache artifacts remain unchanged. The API restricts
status queries to requests made through that MCP server; this is not a security
boundary against the harness's unrestricted shell or filesystem tools.

## Verify tracks and recover from wrong detections

The evaluator and MCP server share the instructions in `tracking_workflow.py`.
They tell the model to choose targets from original frames, verify detections,
and actually submit a point-seeded retry after rejecting a text detection when a
credible seed is visible. Similar text prompts are not
independent evidence of identity. No target coordinates or expected answer are
supplied by these instructions.

`sam3_inspect(video_path, results_path, track_id, frame_indices, roi=None, zoom=4)`
returns metadata and a two-column sheet. The left column contains clean original
video crops. The right column overlays only the selected track's mask on those
same frames. Inspect 3..5 consecutive frames near an initialization point first,
then inspect farther forward and backward. This tool does not submit GPU jobs.

Select a `track_id` from `sam3_tracks`, using its full prompt-and-ID label.
The tool accepts 1..8 explicit frame indices, checks source SHA-256, dimensions,
frame counts and timestamps, and confines all paths to the workspace. The crop
is fixed across the requested frames; by default it encloses their masks with
context. An optional `roi` uses original source-pixel `[left, top, right, bottom]`
coordinates and is limited to 1920x1080 pixels. `zoom` is 1..6, with each panel
capped at 512 pixels per dimension. Nearest-neighbor magnification adds no detail.
Returned per-frame panel boxes, ROI, and x/y scales map image coordinates back to
the source. Missing masks are marked rather than interpolated.

The tool always reports `verification_status="unverified"`: rendering a mask is
not an automatic identity assessment. The model must inspect the clean pixels.
If it rejects a track, it should use consecutive frames or motion candidates to
choose a visible interior point on the intended object, optionally add negative
points on same-frame distractors, and submit a geometric retry. If no seed can
be verified, it must explain that limitation rather than invent a location.
Point-seeded results are checked locally near the seed before relying on longer
propagation; drift or occlusion can require reseeding.

The instructions focus on mask quality and identity continuity: check the
intended visible region, background spill, merging with neighboring objects,
and identity drift. They do not prescribe how to solve downstream questions.
These are model instructions, not a semantic validator or a forced tool-call
gate. A new live trace is needed to determine whether the model follows them and
whether its masks and identity tracking improve.

## Tools

`video_info(video_path)` returns encoded dimensions, duration, average frame rate, decoded frame count, and time conventions. The input is a local video inside the workdir, not a URL.

`video_frames(video_path, start_seconds=0, end_seconds=None, count=6, frame_indices=None, roi=None, tile_width=480)` returns at most eight frames in a labeled, two-column sheet, plus a per-tile mapping:

- Use an inclusive time interval for an overview; samples use actual source timestamps.
- Use explicit zero-based `frame_indices` for consecutive-frame inspection. These override time sampling; duplicates are removed and indices are sorted.
- `roi=[left, top, right, bottom]` uses encoded source pixels and applies the same crop to each selected frame.
- `tile_width` is 128..640 pixels. Tiles fit inside that square without upscaling.
- Each tile records its source frame index, timestamp, crop, rendered dimensions, and image rectangle in the sheet. Seconds are relative to the first decoded video frame; the original presentation timestamp is also returned.
- Rotation metadata is not applied: coordinates refer to encoded pixels. Aspect-ratio metadata is not corrected.
- By default clips must be at most 600 seconds; each FFmpeg/FFprobe process has a 30-second timeout. Server CLI flags `--max-duration` and `--timeout` change those limits.
- Decoding uses the first video stream. Overview frames may miss short contacts; inspect consecutive frames around an uncertain moment.

Example calls:

```json
{"video_path": "clip.mp4"}
```

```json
{"video_path": "clip.mp4", "start_seconds": 2.0, "end_seconds": 3.0, "count": 6}
```

```json
{"video_path": "clip.mp4", "frame_indices": [50, 51, 52, 53], "roi": [100, 60, 500, 300]}
```

Sheets are returned in the tool result and persisted by the harness attachment system. Temporary extraction files are deleted after each call. The server caches the most recent video's timestamp index, invalidating it when the file's size or modification time changes.

## Verify without model calls

```bash
tools/video_mcp/.venv/bin/python -m unittest discover -s tools/video_mcp -p 'test_*.py' -v
```

Tests generate a small variable-frame-rate clip and verify exact frame selection, timestamps, crop/image coordinates, workspace restrictions, MCP tool discovery, and image-bearing results over stdio.

To inspect the composed harness configuration without a model request, use the wrapper with `--dump-config`. This checks overlay composition, not model inference.

## Offline SAM3 tracking

`sam3_inference.py` runs in the separate `sam3` conda environment. It follows
`start_session` -> `add_prompt` -> `propagate_in_video` -> `close_session`.
`add_prompt` alone only returns the prompted frame. This runner processes video;
image segmentation can be added separately when needed.

The local SAM3 checkout and PyTorch must already be installed in that environment.
The current checkout imports `pkg_resources`, so keep `setuptools==80.9.0`
installed there. Additional imports required by this checkout are listed in
`requirements-sam3.txt`; install them with `python -m pip install -r
tools/video_mcp/requirements-sam3.txt` in the SAM3 environment. The optional
`cc_torch` dependency is not required. Do not install
SAM3/PyTorch into the lightweight MCP `.venv`.

From the `visual_reasoning` repository root, submit a GPU job:

```bash
sbatch tools/video_mcp/run_sam3.sbatch \
  --video /absolute/path/to/clip.mp4 \
  --prompts "person" "volleyball" \
  --output "$PWD/tools/video_mcp/sam3_outputs/clip_people_ball"
```

The launcher uses the existing `sam3` conda Python and downloaded SAM3 checkpoint
on scratch, and sets `HF_HUB_OFFLINE=1`. Override `SAM3_PYTHON`,
`SAM3_CHECKPOINT`, or `SAM3_TOOL_DIR` if needed. The default Slurm allocation is
one GPU, 8 CPUs, 64 GB RAM, and one hour, using account `pli_x` and QoS `pli-low`;
these can be overridden with `sbatch` flags. FFmpeg/FFprobe must be on PATH.
Logs go to `sam3_<jobid>.out` and `.err` in the submission directory.

For an existing GPU allocation, invoke the Python script with the same arguments
and `--checkpoint /path/to/sam3.pt`. Options include `--prompt-frame` (default 0),
`--threshold` (default 0.5), and `--temp-dir`. Use a short concept such as `person`
or `volleyball`. Use `--prompts "person" "volleyball"` for multiple concepts, or
keep `--prompt "person"` for a single concept. Quote multiword concepts such as
`"person in red"`; empty and duplicate prompts are rejected. An output directory
must be new; partial or failed runs are never silently overwritten.

The job loads SAM3 once and decodes the video once. It runs one isolated tracking
session per prompt, sequentially, then merges their masks into a single set of
frames. Inference work grows with the number of prompts; this is not simultaneous
multi-category inference. Intermediate masks are stored in temporary files and
removed after merging or an exception. Each session reloads the extracted JPEGs.

New runs use artifact schema version 2. The MCP reader still accepts existing
schema version 1 runs such as `clip_people`.

Artifacts:

- `manifest.json`: completion status, `prompts`, checkpoint path, source SHA-256,
  dimensions, exact relative timestamps, and `tracks` containing the prompt,
  zero-based `prompt_index`, native `object_id`, and combined `track_id`.
- `frames/000000.json`: source index, timestamp, IDs, scores, normalized xywh boxes,
  mask areas, RGB colors, and `prompt`, `prompt_index`, and `track_id` per object.
- `masks/000000.npz`: `object_ids`, boolean `masks` shaped `(N,H,W)`,
  `boxes_xywh_normalized`, `scores`, `prompt_indices`, and string `track_ids` in
  matching object order. `prompt_indices` indexes the manifest's `prompts` list.
  Load with `np.load(path, allow_pickle=False)`. JSON objects are sorted by prompt
  and ID; NPZ rows retain predictor order, so match using `track_id`, not row position.
- `overlays/000000.jpg`: original-size frames with all categories' color masks and
  labels such as `person:4` and `volleyball:0`.

Native numeric IDs can repeat across categories. Use `track_id` to identify a
track within this run. Overlapping prompts can detect the same physical object;
we preserve both hypotheses without deduplication. Overlapping masks are blended
in prompt/ID order in the overlay, and remain separate in the NPZ.

Frames are decoded once to temporary JPEGs with no FPS resampling or autorotation.
SAM3 and overlays use that same frame sequence. All source frames are tracked;
frames before a nonzero prompt frame are processed via backward propagation.
Temporary JPEGs are removed when the process exits normally or raises an exception.
The runner retains a frame of output masks at a time, although SAM3 itself keeps
tracking state and video frames; long videos can require substantial RAM and disk.
Clips are capped at 600 seconds. ID colors are deterministic, but colors can look
similar; use the prompt-and-ID labels. Occlusion and re-entry can cause ID switches or
new IDs, and a mask is not evidence of ball contact.

### Expose saved tracks to the agent

In the default autonomous workflow, call `sam3_submit`, poll `sam3_status`, then
pass its returned `results_path` to `sam3_tracks`. Results remain under
`sam3_results/<request-id>` within the workdir. Optional assisted staging
(`DEEPSEEK_STAGE_SAM3=1`) instead exposes completed, hash-matched named runs such
as `sam3_results/ball_from_motion`. Available assisted paths appear in the prompt.

Staging uses filesystem reflinks when supported, otherwise ordinary copies.
Workdir edits cannot modify the original result files. Symlinks are rejected
when indexing and staging results. Workdir copies are removed with the workdir
when the question finishes.

`mcp__video__sam3_tracks` returns a color-coded sheet plus structured frame
metadata. It accepts 1..8 exact indices or `count` samples (default 6). With
`sampling="auto"`, point-seeded runs show consecutive frames around the seed;
text-prompted runs show an overview. Set `sampling="overview"` for clip-wide
sampling or `sampling="seed"` to explicitly inspect near a geometric seed.
Explicit `frame_indices` override sampling.

`track_coverage` is computed from every per-frame metadata file and reports each
ID's `reported_frame_count` and inclusive `presence_ranges`. Only the first 32
ranges per track are listed; `presence_range_count` and `ranges_truncated` expose
truncation. This CPU metadata scan does not rerun inference or load mask arrays.
A track missing from sparse overview tiles may still be present between them.
Coverage records presence, not correct identity; inspect clean frames to assess
identity and drift.
It rejects incomplete runs and paths/symlinks escaping the workdir. For a manual
harness run, copy the video and completed results inside its workdir and verify
that `source_sha256` corresponds to the video being inspected. Track labels and
motion seeds can be incorrect or drift; compare them with the original frames.

### Validate the offline runner without a GPU

```bash
conda run -n sam3 python -m unittest discover -s tools/video_mcp -p 'test_sam3.py' -v
tools/video_mcp/.venv/bin/python -m unittest discover -s tools/video_mcp -p 'test_video.py' -v
```

SAM3 tests exercise artifact serialization, cross-category ID collisions, empty
categories, prompt-list validation, session cleanup, and propagation completeness
using a fake predictor. MCP transport tests check multi-category metadata and images. They do not validate model
accuracy or replace a real GPU inference run.


## Motion candidates and geometric SAM3 seeds

`video_motion_candidates` runs CPU-only in the MCP environment using pinned
OpenCV. Update an existing install with:

```bash
tools/video_mcp/.venv/bin/python -m pip install -e tools/video_mcp
```

Do not install this environment's OpenCV/numpy dependencies into the SAM3 conda
environment. Motion extraction and SAM3 inference run in separate environments.

Example MCP call:

```json
{"video_path": "clip.mp4", "start_frame": 50, "frame_count": 24,
 "roi": [60, 10, 600, 290], "max_candidates": 8}
```

The tool analyzes 5..48 consecutive frames without temporal downsampling or
spatial downsampling inside the ROI. It estimates background camera motion with
sparse Lucas–Kanade flow and a RANSAC affine transform, intersects differences
against both neighboring aligned frames, and links small residual components
using short constant-velocity predictions. It does not classify objects or run
dense optical flow. Flashes/cuts are suppressed when detected. Failed alignment
is reported and falls back to no camera correction. Short tracks may switch
objects; do not treat their candidate IDs as established identities.

The result contains JSON followed by two JPEGs: a clean source-frame sheet and
an annotated trajectory sheet. Coordinates, boxes, timestamps and frame indices
are in the **original source**, including when an ROI was used. Each image tile
includes `sheet_image_box` and its source `roi` for display-to-source mapping.
Candidate IDs (`M1`, etc.) only apply within this one result. `ranking_score`
ranks motion/continuity; it is not a ball probability. Missing positions are not
returned as observations. The first and last frames have no three-frame detections.

Use `video_frames` to inspect a candidate's exact `seed.frame_index` and nearby
frames before accepting it. The suggested seed is an observed pixel selected
by contrast/area; it may be outside the overview's sampled frame indices.
Trails can show genuine motion while still following a hand, head, clothing, or
compression artifact. A ball may disappear into a player or the crowd. Short
candidate tracks are preferable to forcing a trajectory through those intervals.

Limits: crops at most 1920*1080 pixels, at most 12 candidates, and default blob
area 3..300 source pixels. MCP arguments `min_area`, `max_area` (up to 2000) and
`max_step` (default 35 source pixels) tune proposals. Candidate association may
bridge one missing frame, but missing coordinates are never filled in. Resizing
for display happens after analysis. The existing process timeout also bounds
analysis loops. These limits bound work per call; long input videos still need
FFprobe indexing and sequential FFmpeg decoding to reach a requested frame.

### Save a motion report locally

From the repository root, using the MCP Python:

```bash
tools/video_mcp/.venv/bin/python tools/video_mcp/motion.py \
  --video datasets/fable_test_data/volleyball-0002-pt10.mp4 \
  --start-frame 50 --frame-count 24 --roi 60 10 600 290 \
  --output tools/video_mcp/sam3_outputs/motion_report
```

This writes `candidates.json`, `clean.jpg`, and `trajectories.jpg`. The output
directory must be new. An agent can instead save the JSON returned by the MCP
tool to a local file. Inspect the report before selecting its candidate ID.

### Seed a SAM3 job from a selected candidate

For example, after inspecting and choosing candidate 1:

```bash
sbatch tools/video_mcp/run_sam3.sbatch \
  --video "$PWD/datasets/fable_test_data/volleyball-0002-pt10.mp4" \
  --motion-report "$PWD/tools/video_mcp/sam3_outputs/motion_report/candidates.json" \
  --candidate-id 1 --label ball \
  --output "$PWD/tools/video_mcp/sam3_outputs/ball_from_motion"
```

The runner verifies the report's source SHA-256 and dimensions, and verifies that
its seed is an observation rather than an interpolated position. It supplies a
positive point to SAM3's instance tracker with ID 0, without a semantic text
query. `--label` only names that hypothesis; it does not verify the class. The
runner requests forward/backward tracker propagation from the seed frame.

For a manually selected source pixel, use `--point X Y --prompt-frame N --label
ball` instead of `--motion-report`/`--candidate-id`. Optional repeated
`--negative-point X Y` arguments exclude nearby confusing regions on the seed
frame. Points must lie inside the original image. Coordinates from a resized
sheet must be mapped back first. Geometric seeding is one object per job;
text prompt lists remain available via `--prompts` in separate jobs.

The result uses the existing schema 2 masks, overlays and `sam3_tracks` reader,
with added `prompt_mode`, `seed`, and `score_note` fields. SAM3's stored scores
are not per-frame identity probabilities; geometric seeds may receive a fixed
initialization score. Inspect the resulting masks for drift. MCP does not
submit Slurm jobs or automatically select seeds; the harness can use its shell
for the same report-writing and job commands above.

### Motion validation

```bash
tools/video_mcp/.venv/bin/python -m unittest discover -s tools/video_mcp -p 'test_*.py' -v
```

Synthetic checks cover a known ball-like trajectory under camera pan, a static
scene under pan, flashes, large association jumps, crop/source coordinates,
variable frame timestamps, bounds, workspace restrictions, and actual MCP image
responses. SAM3 tests verify geometric request routing, negative-point scaling,
report/video mismatch rejection and both-direction propagation requests using
a fake predictor. They do not establish GPU tracking accuracy.


## Persistent video evidence

`video_frames`, `video_motion_inspect`, and `sam3_inspect` now return an
`inspection_id`. Automatic source/mask seed previews also return one inside
`seed_inspection`. The exact returned JPEG, source hash, frame timestamps, crop
mappings, and run-scoped track references are saved in the session workspace.
Motion overviews and mask-only track overviews do not establish reviewed identity;
use the source inspection tools for citable evidence.

`video_evidence_record` maintains one chronological table per source video:

- `action="record"`: give `start_frame`, `end_frame` (inclusive), literal
  `observation`, separate `interpretation`, `actors`, `inspection_ids`,
  `assessment` (`supported`, `uncertain`, `rejected`), and `uncertainty`.
- To revise an observation, supply its `entry_id` and complete replacement
  fields. Exact retries are idempotent. Revisions are retained in history.
- `action="list"`: inspect the table, unresolved entries, and temporal overlaps.
  Overlaps are review suggestions, never automatic merges or event decisions.
- `action="review"`: before finalizing, supply `conclusion`, the exact `answer`,
  `answer_support`, and `evidence_ids` of supported or uncertain entries that inform it.
  Uncertain cited premises require `claim_reviews` as described below. Entry changes
  make the previous review stale. Unknown/rejected references are invalid; uncertainty
  is retained as evidence metadata and does not automatically reject the answer.

References must belong to actual inspections of this source video and intersect
an entry's interval. A supported entry requires returned images for every frame
in its interval; missing frames can instead be recorded as uncertain. This is
mechanical provenance validation, **not** verification that an image contains
an actor, an interaction occurred, or a conclusion is correct. A crop may omit
relevant context. Actor names and assessments remain model judgments. The tool
cannot prevent hallucinated interpretations of real frames. The evaluator enforces workflow completion through the repair loop below;
this is not a semantic correctness gate on final answers.

The ledger survives MCP restarts within the workspace. Evaluation preserves
`video_evidence.json` and `video_evidence_images/` beside the agent trace before
workspace cleanup, including on errors. Model-visible records contain no answer
key, predefined targets, or known seed coordinates. No GPU work is added.

## Evidence evaluation policy

See **Answer support and bounded recovery** below for the current acceptance
policy, API fields, and recovery rules. Partial observations can support a reviewed
inference; missing support, estimates and unresolved necessary premises block acceptance.

## Autonomous motion seed selection

The shared evaluation prompt and MCP instructions require source-frame inspection
before moving-object tracking. For small or ambiguous moving objects, the agent
chooses a window/ROI, compares motion candidates, inspects the exact seed, and
submits its own selection. No candidate ID, source frame, coordinate, or target
class from the assisted experiment is injected into this procedure.

1. `video_motion_candidates(video_path, start_frame=..., frame_count=..., roi=...)`
   returns a session-local `motion_report_id`, candidates, clean frames, and trajectories.
   It also includes magnified three-frame seed previews for **every returned candidate**,
   in clean/marked pages of up to four candidates. These reuse decoded source pixels;
   no extra GPU work or object selection is performed. Each row uses a fixed crop
   across time and includes its exact seed, source coordinates, and missing observations.
   Review all pages: a lower-ranked candidate may be the useful one. Preview generation
   does not count as the agent selecting or explicitly inspecting a candidate.
2. The agent calls `video_motion_inspect(motion_report_id, candidate_id, zoom=4)`
   for a candidate it wants to evaluate. This shows five consecutive source frames
   around the seed, paired clean/marked crops, with exact coordinate mappings.
   The suggested seed is included even when absent from the overview. Missing
   observations remain missing. Inspect alternatives when the first candidate is wrong.
3. If the visible evidence supports it, the agent calls
   `sam3_submit(video_path, motion_report_id=..., candidate_id=..., label=...)`.
   Omit `point_xy` and `prompt_frame` in this mode. The server checks that the
   candidate was inspected in this session, verifies the video hash, and resolves
   its original source point/frame. It never chooses the candidate for the agent.
   Direct verified point prompts and text prompts remain available.
4. Inspect the completed mask near the seed first, then across the relevant
   intervals. Reject drift and select a new seed if needed.

`motion_requests.json` records generated reports, returned inspections, and the
candidate-to-SAM3-request links. The evaluator preserves it beside the trace,
including on failure. An inspection record means images were returned, **not**
that the model understood them or that identity was independently certified.
Identical geometry can reuse cached inference; candidate selection still happens
in the current session. `DEEPSEEK_STAGE_SAM3=0` retains autonomous mode.

The 77-question set is a development target: failures can guide procedures and
tool changes, with fresh run tags preserving before/after results. Accuracy on
this tuned set does not measure generalization; evaluate the eventual method on
separate held-out examples. Correctness is measured after inference, not supplied
to the agent as an answer or a preferred candidate.


## Waiting for queued SAM3 jobs

`./scripts/evaluation/run_deepseek_motion.sh` now enables blocking waits with
`VR_SAM3_WAIT_SECONDS=21600` (six hours per tool call). `sam3_submit` holds its
response until a result is complete, the job fails, or that wait budget expires.
`sam3_status` uses the same blocking policy when a request is still pending.
Completed point requests still return their seed-inspection images. Progress
is printed to the trace's `stderr.txt` about once per minute.

The MCP request timeout is the configured wait plus five minutes. The script's
default evaluation `TIMEOUT` remains 25 hours (90,000 seconds), independent of
the number of SAM3 calls. This is an elapsed-time ceiling, not a call-count limit
or a required runtime. An explicit `TIMEOUT` must leave at least
five minutes beyond one wait; budget for additional retries as needed.

For example, to allow up to twelve hours for each queued job:

```bash
VR_SAM3_WAIT_SECONDS=43200 ./scripts/evaluation/run_deepseek_motion.sh
```

Use `VR_SAM3_WAIT_SECONDS=0` to restore asynchronous polling. Direct evaluator
invocations keep asynchronous behavior unless this variable is enabled; increase
`TIMEOUT` correspondingly. The wait setting accepts 0..86400 seconds.

A wait expiry does not cancel a shared GPU job or pretend it failed: the response
retains its queued/running/unknown status and sets `wait_timed_out=true`. The agent
can wait again. In blocking evaluation mode, a final answer with unresolved SAM3
requests is recorded as an error with an empty prediction; its raw response and
request audit remain available. Completion is still not proof of mask identity.
The deadline includes both queueing and inference. No scheduler start-time
promise is made, and submission/inference failures are reported immediately.


## Select between PLI and GPU-test

`run_deepseek_motion.sh` defaults to `VR_SAM3_QUEUE_MODE=dual`. Each **new** SAM3
request submits two jobs using the same video, prompts, checkpoint, eight CPUs,
64 GB host RAM, and one-hour runtime limit:

| Profile | Account | QoS | GPU | Partition |
| --- | --- | --- | --- | --- |
| `pli` | `pli_x` | `pli-low` | One H100 | Explicit `pli` |
| `gpu_test` | `karthikn` | `gpu-test` | One full A100 | Selected by Della; no explicit partition |

The backend queries the two actual submitted job IDs for expected start times
and keeps the earlier candidate, cancelling the slower pending duplicate with
`scancel --state=PENDING <job_id>`. Equal estimates prefer PLI. Missing estimates
are not treated as an infinite wait: both jobs remain queued until estimates
are comparable or one starts. A running or completed job takes precedence over
a prediction. Once selected, the backend does not move back and forth merely
because estimates change. It can use the other candidate if it has already
started/completed, or the selected job fails while the other remains viable.

Each candidate writes separate `<request>/pli/results` or
`<request>/gpu_test/results` and logs. If both start before cancellation, they
can finish safely; the first completed result observed is selected. The backend
does not deliberately cancel a running job. Scheduler state can change during a
cancellation, so the state filter reduces this race but is not a transactional
reservation. Cancellation requests and confirmed cancellations are distinguished.
Failures to cancel are recorded and retried on subsequent status checks, at most
once per 30 seconds. Only job IDs recorded for that request are ever cancelled.

The request's `job.json` and per-evaluation `sam3_requests.json` include both job
IDs, latest UTC start estimates, selected profile/reason, and cancellation status.
Blocking mode continues through queue selection and then waits for the selected
result. Comparison/retries are driven by status polling; they stop when the MCP
process stops. Ambiguous submissions are recorded and never blindly resubmitted.
One rejected queue does not prevent using the other accepted job.

One pair counts as **one** distinct tracking request. Completed cached results
are still reused without GPU submissions, including old PLI results. An already
cached pending single-queue request remains attached to that existing job; it is
not automatically duplicated or cancelled when the setting changes.

Use `VR_SAM3_QUEUE_MODE=pli ./scripts/evaluation/run_deepseek_motion.sh` for the
previous single-queue behavior. Direct MCP/evaluator launches keep `pli` as their
default unless `VR_SAM3_QUEUE_MODE=dual` is exported. Direct `sbatch run_sam3.sbatch`
still submits one PLI job; queue comparison lives in the MCP submission backend.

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
- The support declaration is well-formed, classifies the answer as observation or
  inference, and lists no unresolved necessary premises.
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
request same-session recovery and remain unaccepted at the retry limit. An empty
`decision_entry_ids` cannot bypass them. Technical/provenance failures appear in
`hard_errors` and also block acceptance. Raw answers and audits are preserved;
the evaluator leaves the scored prediction empty for an unresolved gate.

Partial tracking and residual uncertainty do not automatically invalidate an
answer: an explicit, reviewed inference can still be `accepted_with_uncertainty`.
Uncited background observations need no exhaustive review, and existing images may
suffice. Promoting uncertain entries still requires `resolution_note`. There is no
SAM3 call-count cap. The existing `VR_EVIDENCE_MAX_REPAIRS` (default 3) and shared
`TIMEOUT` bound recovery; explicit final abstention is never replaced by an earlier
numeric guess. Historical run artifacts are unchanged.

These are structural/provenance checks, not an independent visual or logical
judge. DeepSeek still supplies the observations, classification, derivation and
review findings. A false observation or an estimate mislabeled as inference can
still pass. `supported` describes the model's assessment, not certified truth.
No known answer, sport-specific rule, fixed seed, or successful-run evidence is
provided. No perfect-track or fresh-image quota is imposed.
