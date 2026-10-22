# Video MCP with OpenD4RT

This is a separate source copy of `tools/video_mcp`, adding OpenD4RT alongside
all nine existing frame, motion, SAM3, and evidence tools. The original tool
directory and its caches are unchanged. This server exposes **13 tools**.

The MCP server uses its own CPU environment. D4RT runs in the existing `d4rt`
conda environment on Slurm; SAM3 still uses its separate `sam3` environment.
No GPU model is loaded by the MCP process.

## Run an evaluation

From the repository root, with `DEEPSEEK_API_KEY` exported and the evaluator's
Python/PyYAML available:

```bash
bash scripts/evaluation/run_deepseek_d4rt.sh
```

Defaults select one volleyball question and one worker. Override `VIDEO`,
`TAG`, `LIMIT`, `WORKERS`, or `TIMEOUT` as with the original launcher.
This run can make paid model calls and submit GPU jobs.

The launcher explicitly selects this directory via `DEEPSEEK_VIDEO_TOOL_DIR`,
uses `tools/video_mcp_d4rt/.venv/bin/python` for MCP, and enables independent
dual-queue D4RT and SAM3 requests. It inherits autonomous target selection
(`DEEPSEEK_STAGE_SAM3=0`), evidence review/repair, and the original final-answer
contract. It does not inject a ball seed, reference answer, or previous result.

Direct MCP launch from a workspace containing a video is also supported:

```bash
python /path/to/visual_reasoning/tools/video_mcp_d4rt/run_deepseek.py \
  "Inspect clip.mp4 and use tracking if it helps answer the question."
```

Direct CLI use exposes the evidence tool and instructions but does not execute
the evaluator's post-answer repair loop.

In evaluations, an explicit insufficient-evidence answer triggers targeted recovery
while follow-up turns and time remain, just like the SAM3-only harness. The model
is asked to revisit only claims that could distinguish competing answers. Up to `VR_EVIDENCE_MAX_REPAIRS` follow-ups (default 3) share the
original deadline. After that budget, abstention remains valid; no guessed answer
or known tracking seed is supplied.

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
| `VR_D4RT_QUEUE_MODE` | Launcher: `dual`; otherwise inherits SAM3's mode, default `pli` |
| `VR_D4RT_WAIT_SECONDS` | Launcher: 21600; otherwise inherits SAM3 wait, default async |
| `VR_VIDEO_PYTHON` | Launcher's isolated MCP Python; can be overridden |

Dual mode uses the existing PLI/H100 and karthikn/gpu-test/A100 queue controller,
with per-candidate output directories. The pending alternative is canceled when
a winner is established. There is no per-session D4RT call-count cap.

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

The new CPU environment is installed locally. To reproduce it:

```bash
python -m venv tools/video_mcp_d4rt/.venv
tools/video_mcp_d4rt/.venv/bin/python -m pip install -e tools/video_mcp_d4rt
tools/video_mcp_d4rt/.venv/bin/python -m unittest discover -s tools/video_mcp_d4rt -p 'test_*.py'
```

The GPU environment and checkpoint must already exist on shared storage. The
runner strictly loads the selected checkpoint/config and uses CUDA. FFmpeg and
FFprobe must be available on submission and compute nodes.

CPU tests use actual FFmpeg, MCP stdio, synthetic predictions and mocked Slurm.
They do not establish GPU inference quality or downstream answer accuracy.
A real D4RT GPU run and DeepSeek evaluation remain separate validation steps.

The copied SAM3 implementation is documented in `README-sam3.md`; its historical
paths/commands refer to the original package. Use this README's launcher to
select the D4RT copy.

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
