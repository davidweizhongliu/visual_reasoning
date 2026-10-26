# Adaptive VideoQA: project overview and handoff

Updated October 25, 2026 (America/New_York). This document summarizes the project's
goal, policies, architecture, measured results, and the changes made between
October 22 and 25. It is a handoff, not a verbatim transcript. It does not claim that
the dynamic pipeline has reached its accuracy goal; see the results section for what
has actually been measured.

## Goal and research thesis

Build a VideoQA agent that recognizes what it needs to perceive, assesses whether
its current tools can provide that information, and expands its capabilities by
discovering, integrating, validating, and using suitable existing models.

The thesis is that one visual encoder need not contain every capability needed for
every video question. A reasoning agent can instead coordinate source-video
inspection, segmentation, tracking, geometry, and specialized external models. The
contribution being pursued is task-specific discovery, suitability checks,
integration, validation, and reasoning, not merely supplying more tools.

Mixture-of-Experts/Mixture-of-Agents framing, prior systems that add models
dynamically, compute cost, and CVPR suitability remain open research questions. A
useful evaluation should report accuracy, discovery/integration success, compute,
API cost, queue time, and model reuse, with ablations that isolate the benefit of
expansion. Novelty and publication readiness are not established here.

## Evaluation policy: training set versus held-out set

Decided October 24:

- `datasets/fable_test_data` is the **training set**. The goal on it is 100% accuracy.
  The harness is evaluated on a **separate, completely different held-out dataset**
  (no overlapping videos or questions).
- **Research and setup may be tuned, even overfit, to the training set.** This covers
  the research (probe), download, and inference/integration stages: domain presets,
  sport-specific capabilities and examples, curated recommendations, and the research
  cache built from training runs. The research cache is the trained artifact reused at
  test time.
- **VideoQA (answering) must stay completely general.** No hints, examples, flags, or
  rules derived from specific questions. General reasoning principles are allowed.
- **At test time:** reuse the research cache, research further when needed, and run
  VideoQA unchanged.
- Reference answers never reach any agent. The cache stores model knowledge, not
  answers, predictions, or question-specific judgments.
- Write-ups must state that research/setup was tuned on the training set and claim
  generality only from held-out results.

## Two harnesses

1. **Fixed-tool harness ("Improved DeepSeek Harness"):**
   `tools/video_mcp_optional_tracking`. Video inspection, motion, evidence/review, and
   optional SAM3 and D4RT; no model discovery. Its evaluated run is described below.
2. **Dynamically expanding harness:** research → download → inference → VideoQA →
   grading, across several `video_mcp_*` packages (see code map). Keep these packages
   separate for now; consolidation is deferred.

A fair fixed-versus-dynamic comparison should use the same current reasoning scaffold
and built-in tools and vary only external-model expansion. That matched baseline has
not been run. The fixed-tool baseline keeps its own environment (the D4RT conda env);
environment building is part of the dynamic harness's integration mechanism and so
part of what the comparison measures.

## Dynamic workflow (current)

```text
Video + question
  1. Research (probe_ranked)
       inspect video → requirements → existing-tool adequacy
       → web search (Yahoo, DuckDuckGo, arXiv; Semantic Scholar with a key)
       + GitHub/HF search → saved candidate list
       + training evidence (ratings, recommendations) and research-cache lookups
       → documentation/benchmark/fit verification → ranked plan per requirement
  2. Download: exact checkpoints/configs for shortlisted AND runnable conditional
     candidates, into the 500 GB managed store
  3. Inference/integration, per model
       agent writes adapter + declares environment (uv or conda, chosen Python)
       → local build on the login host (network allowed, no video)
       → GPU-compatibility check → smoke test on the first 8 frames (offline sandbox)
       → full interval on the login host if it fits (≤120 s; H100 when available)
       → otherwise Slurm (three queues raced); code errors return to the agent
       → agent validates outputs against source frames: useful/uncertain/unusable
       → optional dependent runs consume another run's outputs (input_requests)
  4. VideoQA: general reasoning with validated external measurements + built-in tools
     (SAM3/D4RT run on the login GPU first, falling back to Slurm)
  5. Strict and MRA grading
```

Research decision vocabulary: `shortlist`, `conditional`, `reject`,
`insufficient_documentation`. `probe_ranked` adds per-requirement plans (first
candidate, fallbacks, complementary tools, or no selection with explicit reasons).
The shortlist is capped at three models per question; discovery is not.

## Code map

| Location | Role |
|---|---|
| `tools/video_mcp_optional_tracking/` | Fixed-tool harness (historical evaluated run) |
| `tools/video_mcp_v2/` | Shared foundation: video tools, evidence/reasoning, SAM3/D4RT jobs, model builder, environments |
| `tools/video_mcp_probe/` | Shared research: web search, documents, quality checks, reports, research cache |
| `tools/video_mcp_probe_ranked/` | Stage 1: ranked research and requirement plans |
| `tools/video_mcp_download/` | Stage 2: checkpoint/config acquisition and quota |
| `tools/video_mcp_inference/` | Stage 3: adapters, local build/smoke/full runs, Slurm, validation |
| `tools/video_mcp_expanded/` | Stage 4: VideoQA with external outputs; prepared-model reruns |
| `scripts/evaluation/inference/expanded_pipeline.py` | Orchestrates stages, handoffs, answering, grading |
| `scripts/evaluation/inference/agent_evaluation_v2.py` | Evaluator used by the answering stage |
| `scripts/evaluation/grading/grade.py`, `grade_lmms_eval.py` | Strict and MRA graders |

Key files added or substantially changed in this period:

| File | Purpose |
|---|---|
| `tools/video_mcp_v2/build_model_locally.sh` | Local build, smoke test, timeout-bounded local full run |
| `tools/video_mcp_v2/run_model_builder.sbatch` | Offline-only Slurm job (mounts the finished build) |
| `tools/video_mcp_v2/model_builder_jobs.py` | Request lifecycle: build → smoke → local run → Slurm fallback |
| `tools/video_mcp_v2/model_environment.py` | Per-model uv/conda environments, GPU-compatibility check |
| `tools/video_mcp_v2/run_local_gpu_job.sh` | Runs a Slurm job script on the login GPU with slots and a cap |
| `tools/video_mcp_v2/sam3_jobs.py`, `d4rt_jobs.py` | Local GPU dispatch with Slurm fallback |
| `tools/video_mcp_probe/web_research.py` | Search sources, rate limiting, retries |
| `tools/video_mcp_probe/model_library.py` | Research cache, ratings, training evidence |
| `tools/video_mcp_probe/model_quality.py` | Benchmark citation checks (normalized matching) |
| `tools/video_mcp_expanded/reruns.py` | VideoQA reruns of prepared models on other intervals |

`server.py` in each package defines that stage's tools. Each stage runs as its own MCP
server so that agents only see their stage's tools (for example, VideoQA cannot
search or add models). Do not delete `probe` or `v2`: other stages import them.
`video_mcp` and `video_mcp_d4rt` are historical; older launchers still reference them.

## Measured results

### Fixed-tool harness (historical, before this period)

77 matched questions (29 MCQ, 48 numeric), run
`fable_all_optional_tracking_20261019_021137_2734604`; report generator
`scripts/evaluation/build_fixed_harness_report.py`.

| Run | Strict correct | MCQ correct | Numeric exact | Numeric MRA | Overall mixed |
|---|---:|---:|---:|---:|---:|
| Original DeepSeek | 41/77 | 23/29 | 18/48 | 50.8% | 61.6% |
| Original Astra | 52/77 | 23/29 | 29/48 | 72.7% | 75.2% |
| Improved DeepSeek Harness | 44/77 | 27/29 | 17/48 | 45.2% | 63.2% |

The mixed MRA score is not exact accuracy. Mean wall times (~24 s Astra, ~680 s
original DeepSeek, ~1,298 s improved harness) are from heterogeneous runs, not
controlled latency measurements.

### Dynamic harness, volleyball questions (one video, `volleyball-0002-pt10`)

| Run | Q73 total touches (gold 4) | Q74 red touchers (gold 2) | Q75 red non-touchers (gold 4) | Q76 MCQ (gold D) |
|---|---|---|---|---|
| `volleyball_all4_01` | 4 ✓ | 4 | 3 | D ✓ |
| `volleyball_all4_02` (WASB useful) | 4 ✓ | 3 | 3 | D ✓ |
| `volleyball_all4_03` (no tracker reached inference) | 6 | 3 | 3 | D ✓ |
| `failed10_volleyball_01` (volleyball subset) | 13 | 3 | 2 | D ✓ |
| `volleyball_all4_05` | 5 | **2 ✓** | 3 | D ✓ |
| `volleyball_all4_07` (training evidence; all four chose WASB) | **4 ✓** | 3 | 3 | D ✓ |

Observations:

- **Q73:** every run confirms 4 contacts once the ball is tracked, then sometimes adds
  unseen contacts as an estimate (13 → 6 → 5 as tracking improved). This comes from the
  general counting policy ("failure to detect an event does not make its contribution
  zero"), which also helps undercounted questions elsewhere. It has deliberately not
  been tuned to Q73; calibrate it on all count questions together.
- **Q74 (fixed in `_05`):** the agent seeded two SAM3 tracks independently, one on the
  digger and one on the airborne attacker, saw both converge on the same body, and
  concluded the digger also attacked: two distinct touchers. Earlier runs assumed
  different positions meant different players.
- **Q75 (still wrong):** in `_05` research gave it weaker ball trackers (vball-net,
  rated uncertain) than Q74 (WASB). It misplaced the attack timing, credited the
  reception to the libero, and asserted three distinct touchers without an identity
  check. The training-evidence change below targets the tracker choice.
- **`_07` (training evidence):** all four probes chose WASB and VolleyVision first,
  citing the training ratings, and all model runs completed locally (no Slurm). Q73
  counted exactly the four visible contacts. Q74 and Q75 both failed the same way: they
  argued that "three consecutive Japanese contacts must be by three different players".
  The no-double-contact rule forbids only *adjacent* touches by one player, so the
  digger may also attack (the gold answers imply exactly that). Q75's own local SAM3
  track from the digger followed the player to the airborne attacker, and the agent
  put that at ~60% before falling back on the rule. The logic review returned
  `no_issue_found` both times despite its "a rule usually implies only a bound" line.
  This is a reasoning/review failure, not missing evidence.

### Dynamic harness, ten fixed-tool failures (`failed10_volleyball_01`)

All ten questions were strict failures of the fixed harness by construction, and the
dynamic run also got all ten wrong. It was closer on four, further on five. Most of
those questions received no external model at that point (research rated candidates
`conditional`, which were then dropped; since fixed). Compare against the fixed harness
rerun on the same ten questions, not its recorded failures, because selecting failures
inflates apparent improvement.

Final answer outputs (`scripts/evaluation/results/expanded/`) for these runs were
deleted on October 25 at the user's request; research, download, and inference
results under the other `results/` folders and the research cache remain.

## Changes made October 22–25

### Infrastructure: running models

1. **Builds moved off compute nodes.** Della compute nodes have no outbound network,
   so the in-job build failed (`Name or service not known` downloading from GitHub).
   Repository downloads and dependency installs now run on the login host in the same
   sandbox layout (`build_model_locally.sh`); the Slurm job only mounts the finished
   build, offline. Builds run detached, survive tool-call timeouts, and restart if a
   login-node reboot kills them.
2. **Smoke test before Slurm.** After building, the adapter runs on the first 8 frames
   on the login host, offline, using the job's own script. It caught `np.Inf` (NumPy 2)
   and a `KeyError` in a WASB adapter within seconds. Build/smoke failures return a
   traceback immediately and have their own allowance (5 per model), separate from the
   3 Slurm attempts. Error messages keep the start and end of long tracebacks.
3. **Short full runs locally.** After a passing smoke test, the full interval runs on
   the login host for at most `local_run_max_seconds` (120 s), on the H100 when
   available. Only timeouts and GPU/memory errors fall back to Slurm; code errors
   return to the agent as `stage: full_run`. Measured: WASB on 200 frames ≈ 4 s,
   contact chain ≈ 14 s on the H100. `volleyball_all4_05` completed 7 of 8 model runs
   locally.
4. **Per-model environments (user implementation).** Agents declare uv or conda
   environments with a chosen Python; nothing is inherited from the D4RT base. A
   post-build check requires CUDA builds with sm_80/sm_90 kernels and CUDA ≤ 13.0.
   Conda channels are limited to conda-forge, pytorch and nvidia (no `defaults`).
5. **SAM3/D4RT on the login GPU.** VideoQA's SAM3 and D4RT jobs run on the login GPU
   (2 slots, 10-minute cap) before falling back to the three Slurm queues. Measured:
   D4RT 20 s, SAM3 111 s, concurrently. Enabled for the answering stage via
   `VR_LOCAL_GPU_MAX_SECONDS`/`VR_LOCAL_GPU_SLOTS` in `expanded_evaluation.py`; the
   library default is off.
6. **Dependent model runs.** `model_inference_submit(..., input_requests=[...])` mounts
   other completed runs' predictions read-only at `/inputs/<request_id>/`, hash-checked
   and included in the plan identity.
7. **Contact-attribution recipe.** A generic adapter (Ultralytics YOLO with BoT-SORT)
   reads any single-object track, finds physically implausible trajectory changes
   (contacts), and reports nearby people and zoom regions. It is stored as a training
   cache integration recipe for `ultralytics/ultralytics@026ef25`. On the volleyball
   video it finds the three red touches; airborne players are often undetected.
8. **Other fixes:** cached integration recipes could not be read (`public_entry`
   passed `note` twice); handoff now reports `no_model_selected` instead of
   `not_needed` when research wanted a model but none reached inference.

### Research (setup; tuning allowed)

1. **Conditional candidates reach inference** when weights and inference are
   documented (`include_conditional: true`); inference validation tests uncertain fit.
   Previously research's best ball tracker was often `conditional` and silently dropped.
2. **Training-set hints restored:** domain presets (plus free-text domains for
   held-out data), the `ball_tracking` capability, and volleyball examples in the
   quality rules. A short-lived removal of these had been made during a generality
   audit before the training-set policy was set.
3. **Working web search.** DDGS scraping of Brave and Google was blocked from this
   host 100% of the time and DuckDuckGo ~89% under load, so ~11% of searches returned
   anything. Defaults are now Yahoo (Bing-backed), DuckDuckGo, and arXiv's official API,
   with per-source rate limits shared across research processes and one retry.
   Semantic Scholar is supported when `SEMANTIC_SCHOLAR_API_KEY` is set (keyless access
   is rate-limited from this host). Load test with 4 parallel researchers: every search
   returned results; 9 of 12 included general web results.
4. **Benchmark citation matching** ignores case, punctuation, spacing, and stray
   quotation marks; numbers are still matched exactly. Errors show the stored value.
   (A Q75 research run was rejected because values were stored as `"Volleyball"`.)
5. **Person-tracking plan:** research is told to plan an object/ball tracker plus a
   person tracker for "who did it" questions.
6. **Training evidence:** after each question's inference stage, the cache records one
   rating per validated model (verdict, coarse domain, resolution/fps; no notes).
   Research sees aggregated ratings and an explicit recommendation file from the start
   (`probe_catalog.training_evidence`). Ratings are published only after a stage
   completes, so questions within a run stay independent. Each rating carries an opaque
   question hash; aggregation keeps **one vote per (domain, model, question)**, the latest,
   so rerunning the same questions cannot inflate counts. Existing ratings were migrated
   (originals backed up in the session scratchpad). State after `_07`, indoor volleyball:
   WASB 3 useful / 1 uncertain, VolleyVision 3/1, vball-net and fast-volleyball-tracking
   2 uncertain, TrackNetV3 and BoT-SORT 1 uncertain; BoT-SORT useful on basketball;
   WASB uncertain and TrackNet unusable on tennis. All four volleyball questions share
   one video, so these are four votes from one clip.
   `research_cache/training/recommendations.json` recommends WASB for indoor volleyball.

### VideoQA (general only)

1. Removed volleyball-specific critic text ("four arcs … three or four contacts",
   contact/arc flags) from `review_base.py`; wording is now about motion versus events.
2. The critic now checks that a cited rule entails the exact number claimed rather
   than only a bound (`logic_review.py`), the error behind an earlier Q74 answer.
3. `status(wait_seconds)` waits while a request is `building`.

After `_07` (identity overreach in Q74/Q75), the logic review was made to act:

- **Identity link checks** (`logic_review.py`): for each "different" identity link
  between entities seen at different times, the packet lists the agent's own SAM3/D4RT
  track inspections that cover both entities' events (single-body tracks and longer
  spans first). The best such image is reserved in the 6-image budget, and the
  `identity` flag is raised. Replaying `_07` evidence, Q75's packet now leads with the
  digger's SAM3 track (frames 74→160); before, the reviewer saw 2 short crops of it.
- **Reviewer text:** separation needs two bodies in one frame, a legible mark, or a
  non-connecting track; rules, roles, usual positions and positions at different times
  are priors; a back-to-back prohibition separates only adjacent actions.
- **Identity track check** (`identity_track_cues`, `evidence_repair.py`; enforce mode
  only, first attempt): if one of the agent's own *single-body* track inspections spans
  both events of a "different" link between time-separated entities, a repair turn is
  requested and the repair prompt asks the agent to inspect that track and re-record the
  link as same/different/unresolved. It is a consistency cue between the agent's own
  records (frame coverage only, no position check), not a verdict. Replay: fires on
  Q75 `_07` (digger↔setter, digger↔attacker); silent on Q74. The live reviewer replay
  returned `unsupported` for both, but Q75's finding targeted the (correct) population
  of six, which is why this deterministic check was added.
- **Enforcement:** the expanded pipeline now defaults to `VR_LOGIC_REVIEW=enforce` and
  `VR_EVIDENCE_MAX_REPAIRS=1` (it was `shadow`/`0`, so findings changed nothing). A
  repair turn runs only when the review returns `unsupported`; in `_07` no question
  requested recovery otherwise. The fixed harness (`run_deepseek_v2.sh`) keeps
  `shadow`/`0` for baseline comparability.

After `failed10_volleyball_02` (Q9 carousel answered 2, gold 7: the same gates recur
every ~17.5 s of rotation and were audited inconsistently across passes):

- **`video_periodicity`** (`periodicity.py`, registered in the v2 server, so both
  harnesses get it): samples low-resolution frames, removes static content (rig,
  canopy, overlays), finds peaks of similarity versus lag (shortest near-best peak, to
  avoid multiples), and aligns whole cycles chained forward to follow speed drift. It
  returns a verdict (clear/weak/none) and an evidence sheet with cycles as rows and
  phases as columns. Carousel: clear, 17.5 s, 3.5 cycles; the volleyball and lego
  clips return `none`.
- **Counting guidance:** establish the period in cyclic footage and apply one criterion
  to every cycle; the reviewer checks for items counted in one cycle but not at the
  same phase of another.
- **Upscaling, investigated and not adopted:** on the lego clip, Real-ESRGAN erased
  dark reddish tints and invented texture, and a multi-frame median gained little. The
  reddish-brown axle's stored colour (YCrCb) equals the black parts' at 3.2–3.6 s, so
  the colour is lost in encoding there; those questions need 3D/occlusion reasoning.

No question-specific content was added to VideoQA. Considered and rejected: rejecting
answers the gate rates `unsupported` (would force abstention), and a hard cap on count
estimates (would worsen undercounted questions).

### Audits

- **No answer leakage:** reference answers are read only after the agent finishes;
  prompts contain only the question and options; agents have no file/shell/web tools;
  no code branches on question text, video IDs, or source tasks.
- **Della-specific code** (queue profiles, absolute paths, login-node builds) is known
  and deliberately deferred; a site profile and local executor would generalize it.

## Configuration and operating notes

- [Acquisition](scripts/evaluation/model_downloads.yaml): store
  `models/downloaded_models`, 500 decimal GB, `include_conditional: true`.
- [Inference](scripts/evaluation/model_inference.yaml): every source frame; 3 Slurm
  attempts and 5 local attempts per model; `smoke_test.frames: 8`;
  `local_run_max_seconds: 120`; default Python 3.11; `pli`/`gpu-test`/`pli-lc` queues.
  `pli-lc` has no explicit 8-GPU minimum for single-node jobs, but 1-GPU requests are
  excluded from its nodes; the profile requests a full node.
- [Pipeline](scripts/evaluation/expanded_pipeline.yaml): probe/download 3,600 s,
  inference/answering 90,000 s.
- Research cache: pass `--research-cache scripts/evaluation/results/research_cache/training`.
  The training cache holds research facts, checkpoints, integration recipes, ratings,
  and `recommendations.json`; entries expire after 30 days or on a policy change.
- Launch runs from tmux with `DEEPSEEK_API_KEY` exported. Never put credentials in Git.
  Optional: `SEMANTIC_SCHOLAR_API_KEY`.
- Do not edit harness files while a run is active: stages start fresh MCP servers per
  agent, so a mid-run edit mixes versions. Use a git worktree for parallel development,
  noting that ignored resources (venvs, datasets, models) must be linked into it.
- A run tag must be new for fresh research; resume with the same tag and inputs.
- The login host has rebooted several times; Slurm jobs survive, tmux and local runners
  do not. Local builds restart on the next poll after a reboot.

## Current state and next run

As of October 25:

- No run is active and no Slurm jobs are queued. `volleyball_all4_07` finished 2/4
  (Q73 ✓, Q76 ✓); about 50 minutes end to end (probe ~24 min, downloads ~1 min,
  inference 6–9 min, answers 10–17 min).
- Committed through `7fc1ddd` ("web search fix"). **Uncommitted:** code-error handling
  for local full runs, local SAM3/D4RT runs (`run_local_gpu_job.sh`,
  `test_local_gpu_jobs.py`), training evidence (ratings, recommendations, catalog
  exposure), the related research-guidance edits, and the identity-link review with
  enforcement.
- Command template (use a new tag each run; `_08` is next):

```bash
cd /scratch/gpfs/KARTHIKN/dl3533/visual_reasoning
bash scripts/evaluation/run_deepseek_expanded_pipeline.sh \
  --index 73 --index 74 --index 75 --index 76 \
  --workers 4 --tag volleyball_all4_08 \
  --research-cache scripts/evaluation/results/research_cache/training
```

Progress: `results/expanded_pipeline/<tag>/`; research
`results/requirements_probe/<tag>_probe/`; inference `results/model_inference/<tag>_inference/`;
predictions `results/expanded/`.

## Next steps

1. Replay the new reviewer on `_07` Q74/Q75 evidence (one API call each), then run
   `volleyball_all4_08` and check that Q73/Q76 stay correct under enforcement.
2. Commit the uncommitted changes listed above.
3. Run the full training set with the research cache, then calibrate the counting
   policy against all count questions together (not Q73 alone).
4. Consider a general VideoQA identity technique (continuity evidence such as trackers
   seeded at each event) and evaluate it on the whole training set.
5. Run a matched fixed-tool baseline, then the held-out dataset, reporting accuracy,
   discovery/integration success, compute, API cost, and latency components.
6. Later: optional identical-run reuse (efficiency only), controller persistence across
   login-host reboots, a site profile/local executor, and package consolidation.
