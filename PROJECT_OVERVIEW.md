# Adaptive VideoQA: project overview and handoff

Updated October 30, 2026 (America/New_York). This document summarizes the project's
goal, policies, architecture, measured results, and the changes made between
October 22 and 30. It is a handoff, not a verbatim transcript. It does not claim that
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
       → full interval on the login host if it fits (≤900 s; H100 when available)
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
   traceback immediately and have their own allowance (8 per model; 5 before Oct 26), separate from the
   3 Slurm attempts. Error messages keep the start and end of long tracebacks.
3. **Short full runs locally.** After a passing smoke test, the full interval runs on
   the login host for at most `local_run_max_seconds` (900 s since Oct 26; 120 s
   before), on the H100 when available. The run-time estimate uses an extra 2-frame
   timing run to separate start-up from per-frame cost (the old proportional estimate
   put Q2's BoT-SORT at 2,556 s; it ran in 148 s), runs locally up to 1.5x the limit,
   and leaves the job to Slurm when the host GPU has < 20 GB free. Only timeouts and GPU/memory errors fall back to Slurm; code errors
   return to the agent as `stage: full_run`. Measured: WASB on 200 frames ≈ 4 s,
   contact chain ≈ 14 s on the H100. `volleyball_all4_05` completed 7 of 8 model runs
   locally. SAM3/D4RT local runs were capped at 30 minutes (was 10; now 540 s, see Queue fixes; Q35's SAM3 job hit
   the cap, then waited 2 h 06 min in the Slurm queue). Answer-stage reruns of prepared adapters
   (`external_model_submit`) now also run on the host GPU first, with the same slots and
   cap, and use Slurm only on timeout, no free slot or a resource error. After
   `failed10_03` (Q2's 1,859-frame SAM3 run grew to 48 GB and hit a GPU out-of-memory
   error beside two other jobs; the earlier attempt was killed with 137 and its partial
   `results/` would have failed the Slurm retry): a slot also waits for
   `VR_LOCAL_MIN_FREE_GPU_MIB` (20 GB) of free GPU memory; a failed manifest with a GPU
   resource error and exit 137 now fall back to Slurm; partial local output is moved to
   `local_failed_*` first. Unfinished integrations are
   published as `integration_attempt` cache entries (latest recipe, last error, agent
   notes; marked not working), readable through `model_library_recipes`, so a later run
   resumes from the last fix (seeded: WiLoR, one `dill` dependency short).
4. **Per-model environments (user implementation).** Agents declare uv or conda
   environments with a chosen Python; nothing is inherited from the D4RT base. A
   post-build check requires CUDA builds with sm_80/sm_90 kernels and CUDA ≤ 13.0.
   Conda channels are limited to conda-forge, pytorch and nvidia (no `defaults`).
5. **SAM3/D4RT on the login GPU.** VideoQA's SAM3 and D4RT jobs run on the login GPU
   (2 slots; cap 540 s since Oct 27, after 30 and 10 minutes earlier) before falling back to the three Slurm queues. Measured:
   D4RT 20 s, SAM3 111 s, concurrently. Enabled for the answering stage via
   `VR_LOCAL_GPU_MAX_SECONDS`/`VR_LOCAL_GPU_SLOTS` in `expanded_evaluation.py`; the
   library default is off. Since Oct 27 the fixed-tool harness does the same
   (`video_mcp_optional_tracking` carries v2's `sam3_jobs.py`, `d4rt_jobs.py` and
   `run_local_gpu_job.sh`; `run_deepseek_optional_tracking.sh` sets 1,800 s and 2 slots).
   Both harnesses share the same per-user slots and the free-memory wait, so a fixed
   run beside an expanded one cannot exceed 2 local jobs. Fixed-harness runs before
   this used Slurm only, which affects wall time, not answers.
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
7. **Removed Oct 27: "same-question required models" was label leakage.** Added after
   `failed10_03`, it published graded correctness per question and model and made
   research for that question keep the models of its last correct run (enforced in
   probe validation). Correctness comes from the reference answers, so this fed grading
   back into an agent. It is gone: no outcome publishing, no `same_question` evidence,
   no enforcement, no `training_question.json`. The 68 outcome entries were moved to
   `research_cache/quarantine/outcomes_20261027/` (audit only; never restore), and a
   test asserts research evidence holds no grading fields or question links.
   **`failed10_volleyball_04` is contaminated** (research was steered for Q2, Q60 and
   Q73–Q76); its 4/13 is not a valid measurement. Runs through `_03` predate it.
   **Rule:** research may use domain-level knowledge (validation ratings aggregated per
   domain, operator recommendations such as WASB for indoor volleyball), but nothing tied
   to a specific question and nothing derived from grading or reference answers.
8. **Download blockers were mostly the download stage's own rules** (`failed10_04`
   audit: 13 blocked downloads in runs 02–04). The agent's document reader cannot open
   GitHub Releases pages, Google Drive folder links were rejected, and a code-only
   tracker (ARC-SORT: "Nothing is trained") was blocked over an optional ReID file.
   New download tools: `model_repository_releases` (GitHub API listing of release assets
   with exact URLs, sizes and GitHub's SHA-256, saved as citable documentation; the
   digest is used for verification), `documentation_drive_folder` (recursive listing of
   a documented public folder into per-file links) and `model_download_code_only`
   (records a method that needs no weights, with a verbatim quote; inference handoff
   accepts it). Live-checked: the Q14 cube move recognizer (`r3d18.pt`, blocked in every
   run) downloaded with a verified hash; Ultralytics `yolo11x.pt`/`yolo26x-pose.pt` and
   Drive folder files are listed with exact links. OneDrive/SharePoint links (ViTPose-H,
   AnyLoc) remain unreachable from this host.
9. **License gate (Oct 27).** Public code is not permission to use it: a repository
   without a license is all rights reserved (e.g. `amlelephant/Cube-Solver` is "viewing
   and reference only"). Research quality evidence now records `license_status`
   (`permits_use`, `restricted`, `none_found`, `unknown`), `license_name` and verbatim
   `license_citations`; only `permits_use` (open-source licenses, or non-commercial
   research terms such as CC BY-NC) can be shortlisted or conditional, and download
   selection applies the same check. Each download plan must cite the license(s)
   covering its files, including weights fetched from another project. Quality policy
   v4; cached research facts stay readable (`CACHED_FACTS_VERSION = 3`), but entries
   without license facts require reading the license. The Q14 cube move recognizer
   (`SohamJ2005/rubiks-cube-move-recognition`) has no license and is now ineligible.
10. **Model profiles (Oct 27).** The cache used to hold only cited facts (benchmarks,
   scope quotes, weights/inference) and no plain description of a model; research's
   descriptive fields are all fit-to-this-video judgments, which are deliberately not
   cached. Quality evidence now carries `profile`: 1–16 items with aspect `use_case`,
   `training_domain`, `strength`, `weakness` or `compute`, each one sentence citing the
   model's documentation verbatim; at least one use_case; statements naming "this/the
   current video, clip, question…" are rejected. Published into cached research facts;
   `model_library_lookup` lists each entry's use case. Existing entries:
   `scripts/evaluation/inference/backfill_model_profiles.py` asks deepseek-flash for a
   profile from each entry's saved documents only, keeps verbatim-cited items,
   republishes the entry with its original evidence date and removes the superseded
   one (log: `profile_backfill_*.json` in the cache). Backup before the backfill:
   `research_cache/backups/training_before_profiles_20261027`.
   **One research entry per model revision.** Research used to publish a new snapshot
   per assessment (WASB had 30). `Library.publish_research` now folds each assessment
   into the model's entry under the library lock (`merge_research`: union of documents
   and cited facts, strongest cited weights/inference status, a cited restriction on
   use outranks a grant, newest profile, age = newest research; re-publishing known
   evidence changes nothing). `consolidate_research_cache.py` merged the existing
   cache: 403 research entries → 173 (57 models merged; backup
   `backups/training_before_consolidation_20261027`). Lookups list each model's profile
   (aspect + statement); `model_library_read` returns its citations.
   **One recipe per checkpoint** (checkpoint = its weight files' SHA-256, not the
   session's wording). `Library.publish_recipe`: download entries merge (union of files,
   artifacts, documents); integrations and failed attempts keep the newest recipe; a
   verified integration retires attempts for that checkpoint. Consolidated: download
   69 → 16, integration 65 → 13 (WASB 29 + 29 → 3 + 3); cache 379 → 274 entries
   (backup `backups/training_before_recipe_merge_20261027`). Ratings stay one vote per
   question. **`training/catalog.md`**: readable per-model summary (profile, license,
   weights/inference status, checkpoints with entry files, ratings per footage domain),
   regenerated on every cache write; `entries/*.json` remain authoritative. The Oct 24 `failed10/`
   cache was merged into `training/` (20 research entries for 19 models it alone had,
   original evidence dates kept) and removed; `training/` is the only cache, and
   `quarantine/` only records the removed label-leaking outcome entries.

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
- **Identity track gaps** (`identity_track_gaps`, same trigger): the complement of the
  check above. A "different" link between entities seen only at different times, with
  no single-body track of the agent's spanning both events, requests a repair turn:
  keep "different" only for a directly observed distinguishing feature, otherwise seed
  one track and re-record the link. Added after `failed10_volleyball_02` Q75 ran no
  tracker at all. Replay: fires on Q75 (`failed10_02`) and Q74 (`_07`), both wrong;
  silent on the correct Q74 (`failed10_02`), Q73/Q76 and non-identity questions; also
  fires on Q35 (dolls seen at different times) and Q31.
  After `failed10_03` Q2 (tracking failed; the repair dropped 4 → 1 by counting only
  proven passes), the repair note adds: if no track can be made, record the link
  unresolved and keep the estimated total, since an unresolved identity is not evidence
  of fewer entities.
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

After `dlfix_01` (Q14 cube: no licensed cube-move model exists, and the answer agent
counted 50–70 turns by sampling frames):

- **`video_change_events`** (`change_events.py`, v2 server, Oct 27): proposes discrete
  change events on ONE object. It measures dense optical flow (OpenCV DIS, 320 px wide)
  inside the object's SAM3 mask (or a fixed roi), subtracts the object's own median
  flow, and splits the interval at bursts of the remaining "internal" motion. Each
  candidate (C001, …) gets peak time, strength, an overall-motion ratio (≥1 means the
  whole object moved) and a before/after pair from the calmest frames between bursts,
  cropped identically; 12 pairs per registered sheet, analysis cached per region.
  Sensitivity high/medium/low = prominence 1/2.5/4 × median; high over-proposes on
  purpose. Cube clip with SAM3 "Rubik's cube" masks: 116/95/64 candidates, ~13 s;
  the first pairs show clean single-layer changes, plus regrips and a whole-cube move
  for the agent to exclude. Counting guidance: resolve every candidate in order, then
  check calm gaps. First answer (`cube_change_01`, Q14): 90 vs gold 76. The agent used
  a fixed roi instead of its SAM3 masks, resolved ~9 of 97 candidates and extrapolated
  "candidates × turns-per-burst"; it also speculated about the benchmark's answer key.
- **Exact counting, no benchmark speculation (Oct 27; both harnesses).** The base prompt
  (`prompt_suffix` in config.yaml/config_v2.yaml) now forbids reasoning about how the
  question or answer was produced (benchmark conventions, answer keys, likely values)
  and asks for the exact answer: count every occurrence across the whole interval, no
  sampling-and-extrapolating. COUNTING_GUIDANCE is rewritten from "counting under
  uncertainty / best estimate" to enumeration, with event-by-event judgement only for
  genuinely unresolvable occurrences; the reviewer treats extrapolated totals as
  defective; `count_estimate` and `estimate_reason` exclude sampling as a reason.
- **`video_change_events_review`** (`v2_tools.py` → `change_events.review_change_events`):
  one verdict per candidate on a viewed sheet (`one_change`, `multiple` with a number,
  `no_change`, `whole_object`, `unclear`, plus a note), checked against that sheet's
  inspection_id. Each verdict becomes a cited observation and event rows
  `<analysis>-Cnnn` in the ordinary ledger, so `submit_evidence_answer` counts them;
  the reply gives the running count and every unreviewed candidate. Revisions need a
  reason and retire surplus rows. `video_change_events` now returns an `analysis_id`
  and warns when a fixed roi is used although a completed SAM3 result exists.
- `cube_change_02` (Q14): **73** vs gold 76 (earlier runs 50–90). SAM3 masks, two
  contiguous analyses, every candidate page reviewed, per-page sums. But it kept the
  tallies in prose (2 ledger rows) and submitted `count_estimate` 73.
- **Astra on Q14 (Oct 27).** 76 in the original run and in 3 reruns (30–44 s, 5–14
  images, ~500 reasoning tokens); on only the first 30 s (`results/astra_cube_half/`,
  re-encoded cut, answer withheld) it answered 36 twice, which the operator confirmed
  correct: it counts rather than recalls. Method: 4–5 fps frames cropped to the cube,
  40–50 tiles per contact sheet, changes counted between neighbouring tiles. DeepSeek's
  73 was 39 (+3) for 0–30 s and 34 (−6) after: errors in both directions.
- **Estimate headroom (Oct 27).** `count_estimate` may exceed the recorded count only
  by rows marked `uncertain` (plus unresolved identity links for entity counts), so an
  enumerated count must be in the ledger. The old test allowing a 0-row estimate of 3
  for a "coverage gap" was replaced; hidden occurrences are now uncertain rows.
- `cube_change_03` (Q14): **72**, a plain `count` of 72 ledger rows (no estimate):
  it sampled the cube every 0.267 s through the whole clip (finer in two fast spans),
  8/14/19/23/8 turns per window, change events only as a cross-check. Its third SAM3
  request (two prompts) was SIGKILLed locally at ~600 s and its Slurm fallback chose
  gpu-test on predicted start, which then sat in Priority for 3 h until cancelled.
- **`video_contact_sheet` / `video_contact_sheet_review`** (`contact_sheet.py`): Astra's
  method as a tool. Fixed rate (default 4 fps), one crop for the whole interval (the
  object's SAM3 boxes, padded, or a roi), 48 numbered tiles per page, later pages start
  with the previous page's last frame as a grey context tile. Reviews record each
  tile that differs from its predecessor (count + note) as cited observations and
  ledger rows; running total and unreviewed pages. Counting guidance now leads with it;
  change events are the cross-check.
- `cube_v74_01` (Oct 27): **Q14 84** (gold 76) with contact sheets: 6 pages at 4 fps,
  10/19/18/22/15/0. The operator confirmed pages 2–4 overcount; counted tiles came in
  adjacent runs (a mid-turn tile counted as settled→mid and mid→settled). Merging the
  agent's own changes across moving tiles gives 72–78 (77 at 3× median). **Q74 3**: the
  repair round tracked digger/setter/spiker with SAM3 but seeded the "spiker" at f124 on
  the airborne decoy before the real contact (~f128–132); identity worked, contact
  attribution did not.
- **Settled/moving tiles (Oct 27).** Contact-sheet tiles are flagged moving (orange
  "~") when the object's internal or overall motion (shared `motion_rows`, cached with
  change events) exceeds 3× its interval median. Changes are counted between consecutive
  settled tiles; reviews refuse moving tiles and span back to the previous settled tile.
  On the cube the flags mark clear mid-turn tiles but miss some, so the rule also says a
  mid-change tile is never a separate change.
- **Contact frame first (Oct 27, both harnesses).** The contact principle now says to
  locate the frame where the object's motion changes (object track or model output),
  assign the contact to the body at the object there, and seed actor tracks at that
  frame, not on a body near or airborne a few frames earlier; a body that leaves without
  changing the object's motion did not touch it. The reviewer checks the same.
- `cube_v74_02`/`_03` (Oct 28): Q14 **95** twice: once via rubber-stamped change-event
  batch review (88/93 accepted), once via contact sheets with a hand-picked roi at 8 fps
  that counted whole-cube reorientations ("would lower… by ~10–15"). Q74 3 twice; in
  `_03` all three contacts were placed at the right frames and only digger=attacker
  stayed "unresolved", which the identity rule resolves upward.
- **Change-event batch review removed (Oct 28).** One action can make two bursts, so
  before/after pairs were biased; `video_change_events` now only locates spans.
  **`video_contact_view`** (`contact_view.py`): from object positions (e.g. ball model
  output) finds the frame of largest velocity change and shows consecutive zoomed
  frames with SAM3 outlines and each track's distance to the object. On Q74's WASB
  track it puts the attack at f130 (27 px/frame change vs 3.6 next).
- **`video_settled_steps` / `_review` (Oct 28; `settled_steps.py`).** Samples the object
  (default 4 fps, SAM3 track or roi), skips moving samples, aligns each consecutive
  settled pair (affine ECC started from the mask shift) and measures the fraction of the
  object that changed colour. On the cube the steps are bimodal (66 under 6%, ~90 at
  15–45%), so steps under 6% are set aside (listed) and each changed step is shown as a
  large before/after pair for a verdict: one change, several, whole-object
  reorientation, no change, unclear. Cube: 226 samples, 168 settled, 100 changed steps
  to judge (gold 76). Turn vs reorientation could not be measured (change
  concentration is not separable), so that judgement stays with the agent. Counting
  guidance now leads with this tool.
- **Queue fixes (Oct 27).** Local GPU cap 1800 → 540 s in both launchers (the login node
  kills processes at ~10 min; two local jobs died with SIGKILL at ~600 s). The Slurm race
  no longer cancels competitors on a predicted start: every candidate stays pending
  until one runs or completes, and the one that actually starts wins
  (`sam3_queue.py`, both copies; SAM3 and D4RT).
- `test_specialist_runtime` runs under `.specialist-venv` (transformers) when the
  server venv lacks it, instead of erroring.

No question-specific content was added to VideoQA. Considered and rejected: rejecting
answers the gate rates `unsupported` (would force abstention), and a hard cap on count
estimates (would worsen undercounted questions).

### Audits

- **No answer leakage:** reference answers are read only after the agent finishes;
  prompts contain only the question and options; agents have no file/shell/web tools;
  no code branches on question text, video IDs, or source tasks.
- **Della-specific code** (queue profiles, absolute paths, login-node builds) is known
  and deliberately deferred; a site profile and local executor would generalize it.

## Changes made October 26–28 (summary)

Overview of this period; details are in the numbered research items (7–10) and the
VideoQA bullets above.

### Integrity and policy

- **Label leakage removed.** "Same-question required models" fed graded correctness back
  into research; it is gone and its 68 entries are quarantined.
  `failed10_volleyball_04` is contaminated. The last clean full failed10 run is
  `failed10_volleyball_03` (the leaked entries were published after it ended).
- **No answer-key reasoning.** DeepSeek's `prompt_suffix` (config.yaml, config_v2.yaml)
  now also forbids reasoning about how the question or its answer was produced
  (benchmark conventions, answer keys, likely values). An audit of the 20-MCQ holdout
  traces found no lookups by DeepSeek, but nothing technically prevents them: agents
  have unrestricted bash, open network access, and workspaces inside the repository.
  Astra's prompt is unchanged.
- **License gate (quality policy v4).** Research cites a license for every candidate;
  only `permits_use` (open source or non-commercial research terms) can be selected,
  and download plans must cite the license of every file. Unlicensed or unclear models
  were removed from disk: `yastrebksv/TrackNet` weights, `Coddieharsh/tennis-court-keypoints`
  weights, and the `models/MaP` clone (the LLaVA-OV MaP baseline's `map_dir` now points
  at a missing folder).

### Research cache (`results/research_cache/training/`, the only cache)

- **Model profiles:** cited, video-independent use case / training domain / strengths /
  weaknesses / compute per model; lookups list them; `backfill_model_profiles.py`
  (deepseek-flash, documents only) fills existing entries, one call per model.
- **One entry per model revision** (403 → 173 research entries) and **one download /
  integration entry per checkpoint** (69 → 16, 65 → 13); future publications merge
  in place under the library lock. 609 → 274 entries in total.
- **`catalog.md`:** readable per-model summary, regenerated on every write.
- The Oct 24 `failed10/` cache was merged in (20 entries) and deleted. Backups from
  before each step are in `research_cache/backups/`.
- **Download fixes:** GitHub release assets with SHA-256, Google Drive folder listing,
  and code-only methods (`model_download_code_only`).
- **Research flow: tasks, then capabilities, web first, then a cache check for every
  task (Oct 28).** Requirements are now key tasks (e.g. detect each cube turn and count
  in order; keep player identities while tracking the ball) with `capabilities` (1–4)
  and a `combination` note when several are needed together; old single-`capability`
  reports still load. Web discovery stays first. After the verify checkpoint,
  `model_library_capability(capability, domain)` lists cached models for a capability
  (use case, license, weights/inference status, working recipe or failed attempts,
  ratings per domain, matching-domain useful first); its models may be looked up and
  added as candidates. The report is rejected unless every capability of every task,
  including tasks the current tools cover, was cache-checked, and each task plan records
  the result in `cache_check`. Order (cache before web) to be revisited once the whole
  training set has been through inference.
- **Operator license labels and overlay-ready recipes (Oct 28;
  `update_cache_licenses_overlays.py`, backup `backups/training_before_license_overlay_20261028`).**
  The 13 downloaded models' research entries (15 revisions) now carry license facts cited
  from the pinned LICENSE file: MIT (WASB, BoT-SORT, vball-net, fast-volleyball-tracking,
  CountGD), Apache-2.0 (mmpose, GroundingDINO, count-anything), AGPL-3.0 (VolleyVision,
  whose README badge also says CC BY-NC-ND 4.0; YOLOE; ultralytics), CeCILL 2.1
  (KaliCalib); WiLoR is `restricted` (CC BY-NC-ND models plus the separately licensed
  MANO model). The other 158 models remain "not reviewed". 12 of 13 integration recipes
  gained a self-contained block that adds the contract-2 `overlay` when the adapter exits,
  tested on each recipe's original output (model code not re-executed); the hand-made
  ultralytics contact-chain recipe has no saved output and was left unchanged.

### VideoQA (answering stage, general only)

- **Exact counting:** counting guidance rewritten from "best estimate under
  uncertainty" to enumeration; sampling and extrapolating is named as estimation;
  `count_estimate` may exceed the recorded rows only by rows marked `uncertain`.
- **Contacts and identity:** an attempted action is not a contact; locate the frame
  where the object's motion changes, then assign the contact to the body at it;
  establish identity at the deciding event. The reviewer checks the same.
- **New tools (v2 server, expanded harness):** `video_change_events` (locates spans
  where an object changes; not a count), `video_contact_sheet` (+ review; dense fixed-crop
  tiles, moving tiles flagged), `video_contact_view` (velocity-change contact frame
  with nearby SAM3 bodies), `video_settled_steps` (+ review; aligned before/after pairs
  between settled samples, unchanged steps set aside, 2–4 fps). The change-event batch
  review was removed (one action can produce two bursts).

### Infrastructure

- Fixed harness runs SAM3/D4RT on the local GPU first (free-memory check). The local cap is
  **540 s** in both launchers (the login node kills processes at ~10 min).
- The Slurm queue race no longer cancels competitors on a predicted start; the job that
  actually starts wins.
- Expanded runs keep predictions, grades and run state in
  `results/expanded/agent_traces/deepseek_<tag>/` (existing runs moved there).
- `test_specialist_runtime` runs under `.specialist-venv`.
- **Specialist outputs are now drawn on the frames (Oct 28).** Before this,
  `model_inference_inspect` and `external_model_inspect` returned clean frames plus the
  prediction JSON only, so validators and answer agents mapped coordinates by eye (run
  04's Q8 agent dismissed a working RTMPose output as "noisy"). Both now show each frame
  clean beside the same frame with the predictions drawn (`prediction_overlay.py`):
  boxes, points (rings), skeletons (COCO wrists ringed L/R), lines; a distinct colour per
  model track id with a legend; candidates thin. New adapters (prediction contract 2)
  must write a per-record `overlay` list, checked in the smoke test; older results are
  drawn from common coordinate fields, and the drawn fields are listed (all 86 existing
  outputs draw). Cached recipes written before this lack `overlay` and will fail the
  smoke test once until the agent adds it. Track ids from per-model trackers still churn
  (RTMPose on Q8: Lipinets has ~8 ids, id 1 jumps from Ennis to him at 3.94 s); binding
  person outputs to SAM3 actor tracks is the next step.
- **Actor actions from a pose model (Oct 28; `actor_actions.py`, expanded server).** After
  `boxvb_ans_01` Q8 answered 1 (gold 7) while saying it needed the pose time series but
  had no way to read it: `external_model_actor_series(model_id, SAM3 results_path,
  track_id)` binds each frame's COCO skeleton to the person's SAM3 mask (share of
  keypoints inside), measures wrist reach toward the nearest other person (larger of the
  two wrists, so left/right swaps do not matter), plots it over the whole interval and
  lists candidates: reach peaks (local maxima standing out from the surrounding second,
  merged into non-overlapping windows up to 1.6 s) and gaps (person tracked, no wrist).
  `external_model_actor_sheet` shows one candidate at ~15–20 fps with the person's outline
  and skeleton in lime; `external_model_actor_review` records a counted verdict per
  candidate in the event ledger. On Q8 (RTMPose + a point-seeded SAM3 track of Lipinets)
  all seven operator-identified punches fall inside the 8 candidates (one false peak at
  8.2 s); the occluded opening jab lies in a gap candidate.
- **Identity view and point-seeded actor series (Oct 28, late).** `boxing_actor_01` Q8 (3)
  skipped the actor tools ("SAM3 through a clinch is hard", "pose model poor"); of its 4
  misses, 3 were the target's punches credited to the opponent in exchanges and 1 a hidden
  jab called a clinch. Now: `external_model_actor_series` accepts a point on the person and
  runs SAM3 itself; `external_model_identity_view` shows a window (≤24 tiles, ≤30 fps) with
  each SAM3 track tinted and labelled and every pose skeleton in white; actor sheets use the
  same style (`other_tracks` tinted cool). Guidance: start with the actor series for one
  person's actions; read whose limb moves from the tint; simultaneous actions and long
  "guarding/turned away" summaries do not settle a candidate. Research gate: an uncertain
  fit to the footage now allows `conditional` (inference tests it on the video); shortlist
  still needs documented fit, a mismatch still blocks (Q2 in `failed10_tasks_01` dropped
  WASB/BoT-SORT for want of a night-basketball benchmark). `failed10_tasks_01` stopped after
  Q2 6, Q14 48, Q31 3, Q32 2 (Q9/Q35/Q60/Q63 unfinished; resumable).
- **Dense scan, review enforcement, auto-tint (Oct 28, night).** `boxing_identity_01` Q8 = 4
  (3 correct incl. the 10.7 s jab now attributed by tint, 1 extra) but it opened 3 of 8
  candidates and never recorded verdicts. Opus on claude.ai answered 7 from ~15 images:
  whole clip at 6 then 12 fps as 24-tile numbered sheets (2 s per image), then 15 fps
  crops of busy windows (its per-punch timeline still had one miss and one extra). Added
  `video_dense_scan` (v2: 24 numbered tiles per page, default 12 fps, roi crop; counting
  guidance: scan the whole interval first, 8-frame strips are for zooming); unreviewed
  actor-series candidates are a hard error in the evidence check (repair turn lists them);
  actor sheets and identity views tint up to 3 other SAM3 tracks of the session
  automatically, skipping a duplicate track of the target.
- **Answer traces keep raw outputs and overlays apart (Oct 28).** Each model run used in
  answering (including reruns) is saved as
  `<trace>/external_models/<model>__<model_id>/raw/` (predictions, manifests,
  `model.json` with checkpoint, interval and validation) and `overlays/` (`overlay.mp4`
  of every processed frame, up to four clean/overlay `sheet_NN.jpg`, `overlay_info.json`
  with drawn fields and colours). Replaces the flat `external_model_results/` copy;
  rendering failures are recorded and never lose the trace (360 frames ≈ 2 s).
- Parked, not merged: per-question answering (worktree `scratchpad/stream`) and the
  contract-check/coverage audit (scratchpad `dev/`).

### Results (answer-only reruns, reusing earlier research/inference)

| Run | Questions | Result |
|---|---|---|
| `failed10_ans_01` (run 03 handoff) | 2, 8, 9, 31, 32, 35, 63, 73, 75, 76 | mean score 30% → **42%**; 63 and 73 now exact, 75 slipped (4 → 3) |
| Q14 cube, gold 76 (`cube_change_02/03`, `cube_v74_01–03`, `cube_steps_01–03`) | 14 | 73, 72, 84, 95, 95, 59, 75, 34: every run took a different route |
| Q74 red touchers, gold 2 (`cube_v74_01–03`) | 74 | 3 each time; in `_03` all three contacts were placed correctly and only digger = attacker stayed unresolved |

Astra comparisons: cube 76 in 4/4 runs and 36 (correct) on the first 30 s, from 4 fps
contact sheets; Q74 wrong 3/3 on rerun (its one earlier correct answer was not
reproducible). MCQ standing: on the 77, fixed harness 27/29 (93%) against Astra
23/29 (79%); on the 20-MCQ holdout 17/20 against Astra 16/20. Numeric is the gap:
45–51% MRA against Astra's 73%.

### Open problems

- **Numeric undercounting** on 2, 8, 9, 31 and 32 (both before and after these
  changes): diagnose from traces whether events were missed or excluded under the
  stricter counting rules.
- **Cube:** the agent has not yet given step verdicts with `video_settled_steps` (it
  raised the sampling rate, which split turns, and counted by hand). Planned: rate
  chosen per video from the object's motion (action rate and duration), checked by a
  synthetic speed sweep and the cube clip, then Q14 again.
- **Q74:** contact frames are now right; the remaining failure is an unresolved
  identity link that the "do not merge unknown identities" rule resolves upward.

## Changes and experiments October 28–29 (model-capability ablations)

### Workflow alignment (operator's intended flow; memory `harness-workflow-vision`)

Research → tasks → capabilities → web search → **cache check for every task** (even
tasks the fixed tools cover) → download + recipes saved to the cache → verify → answer
with fixed + expanded tools → trace keeps raw outputs and overlays in separate folders.
Implemented: tasks with 1–4 `capabilities` + `combination`; `model_library_capability`
after the verify checkpoint (web first for now; revisit order after the whole training
set has run); `cache_check` per plan; `external_models/<model>__<id>/{raw,overlays}/` in
answer traces; specialist predictions drawn on frames in both inspect tools (adapter
`overlay` = prediction contract 2; older outputs drawn from common fields). The
pipeline still runs stage-by-stage for all questions; the per-question launcher
`run_deepseek_failed10_per_question.sh` (+ `combine_question_runs.py`) avoids one stuck
Slurm job blocking every answer.

### Research gate (live)

Uncertain fit to this footage now allows `conditional` (inference tests it on the video);
`shortlist` still needs documented fit; documented `mismatch` blocks
(`model_quality.quality_for` → `conditional_only`). Cause: `failed10_tasks_01` Q2 dropped
WASB/BoT-SORT ("first model I would test") for want of a night-basketball benchmark.
Operator license labels for the 13 downloaded models and overlay blocks for 12 cached
recipes: `update_cache_licenses_overlays.py` (backup
`research_cache/backups/training_before_license_overlay_20261028`).

### Answering tools added (live; general)

- `video_dense_scan` (v2): 24 numbered tiles/page, default 12 fps (2 s per image), roi.
  Counting guidance: scan the whole interval first; 8-frame strips are for zooming.
- Actor tools (expanded): `external_model_actor_series` (point seed → SAM3 runs itself, or
  an existing track; skeletons bound to the SAM3 mask; wrist reach toward the nearest
  other person; peak + gap candidates), `external_model_actor_sheet` (identity view:
  target tinted orange, other session SAM3 tracks auto-tinted cool, all skeletons
  white), `external_model_actor_review` (verdict per candidate → ledger),
  `external_model_identity_view` (any window, ≤24 tiles, ≤30 fps). Unreviewed
  actor candidates are a hard error in the evidence check. v2 server exposes
  `server.sam3_jobs`.
- Prototypes rejected: wrist-extension/trail plots (pose L/R swaps, dropouts); optical
  flow / motion-vector arrows (whole-body noise; wrist-anchored arrows vanish exactly
  at blurred punches) — scratchpad `actor_ws/`.

### Ablation profiles (live)

- `VR_MINIMAL_GUIDANCE=1` (+ gate off): question prompt + one tool line; server
  instructions and catalog guidance dropped; the agent's own ANSWER line is scored.
  Launcher `run_deepseek_minimal_arm.sh` (`--reps`, `--shell`).
- `tools/video_mcp_v2/deepseek_shell.patch.yml` (via `VR_DEEPSEEK_PATCH`): dsh keeps
  bash/jobs/fs/working-directory next to the video tools; web, plugins, skills,
  workflows and sub-agents stay off. Why the default disables them: models only via
  the pipeline, no answer lookups, every viewed image registered for the gate. The
  launcher's profile verifier always checks the default patch (message inaccurate for
  the shell profile).
- Astra (GPT-6, Codex CLI) arm: `scripts/evaluation/inference/astra_with_tools.py`
  attaches the expanded MCP server to `codex exec` (`-c mcp_servers.video…`), stages
  workspaces like the answering stage, `--dataset/--task/--index`, optional `--handoff`.
  Default = our tools + Astra's shell; `--tools-only` stubs ffmpeg/ffprobe/ffplay/
  gst-launch/python(3) on PATH, drops `~/.local/bin`, flags `possible_bypass` (system
  python3 has cv2/imageio/av; Codex runs `bash -lc` but the stubs held);
  `--full-harness` = DeepSeek's full prompt (suffix + intro + guidance), evidence gate,
  DeepSeek-flash reviewer, one repair turn via the real `run_repair_loop`, Codex resumed
  through `codex_session_agent.py` (key-free Codex env; resume path not yet exercised).
  Smoke tests passed (tool images reach Astra; Q296 full harness correct).
- `apply_cached_model.py` (operator step, experiments only): runs a verified cached
  recipe through InferenceStage on new videos without research or an agent; validation
  recorded `uncertain` / operator-applied. Used for RTMPose on the 15 VSTAT boxing
  videos (22 questions): `results/model_inference/vstat_boxing_rtmpose/inference.json`
  (all 22 rows pass ExternalResultsIndex). The RTMPose build from run 04 had been
  removed; it was rebuilt from the recipe.

### Results

Q8 (training boxing, gold 7; operator punch timeline: low jab + high left in the first
second, quick 1-2 at ~2.3 s, high/low at ~3.8/4.4 s, jab ~10.7 s):

| Setup (DeepSeek-flash unless noted) | Answers |
|---|---|
| Bare shell (Sept baseline) | 12 ("estimated") |
| Full harness, successive tool versions | 2, 4, 4, 2, 1, 3, 4 (identity view), 2 (dense scan, all 8 candidates reviewed) |
| Arm A: our tools, minimal prompt, no gate | 3, 2, 3 |
| Arm A + its own shell | 2, 2, 0 |
| Opus on claude.ai (6→12 fps 24-tile sheets, ~15 images) | 7 (one miss, one extra per punch) |
| Astra bare | 7 (original run) |

Conclusion: on fast, overlapping actions DeepSeek-flash's visual judgement is the limit
(it reviewed every correct candidate window, including tinted identity views, and still
said "none"); the scaffold is not the main cause. `failed10_tasks_01` (per-question,
stopped): Q2 6 (gold 5, best ever, no model), Q14 48, Q31 3, Q32 2; Q9/35/60/63
unfinished (resumable).

Astra on the 22 VSTAT boxing questions with local videos (16 counts, 6 punch-order MCQ;
9 more lack video `0002`):

| Arm | Mean | Exact | Counts | MCQ |
|---|---|---|---|---|
| Bare (`astra_results/…full…`) | 0.500 | 7 | 0.562 | 2/6 |
| Our tools + shell, minimal prompt (`astra_tools_vstat_boxing_pose_01`) | 0.632 | 9 | 0.619 | 4/6 |
| Our tools only (`…toolsonly_01`) | 0.500 | 8 | 0.500 | 3/6 |
| Full harness (`…fullharness_01`) | running in tmux `test`; first 5 match or beat others (Q276 11 vs 14–16, gold 8) | | | |

Astra relied on `video_dense_scan`; pose used on 1–2 questions in the light arms, but
the full-harness guidance makes it run the actor series and sheets. Single runs;
±1–2 per question is normal. DeepSeek full harness + shell on the 6 MCQs
(`deepseek_vstat_boxing_mcq_full_shell_01`, tmux `fixed`): first 3 correct (Q277 D and
Q291 B, which every Astra arm missed).

Leakage audit (Oct 29): all ~400 shell/file commands in the shell-enabled runs stayed in
their workspaces (no dataset/answer files, results, HF cache or web). Possible in
principle (workspaces inside the repo, readable `datasets/vstat/vstat_qa_clean.json`,
network in bash); operator decided to check traces manually for now.

Housekeeping: 118 GB freed (Claude scratch experiments, dsh attachments, Aria,
LLaVA-OV-2, SpaTrackerV2, CoTracker); `run_agents.sh` now uses the v2 venv Python.
Duplicate Claude sessions after SSH drops: the old VS Code extension host keeps the
previous Claude process alive; kill the older PID or run Claude Code in tmux.

## Changes and experiments October 29–30 (held-out MCQs, ablations, infrastructure)

### Results

**Held-out MCQ set 2** (20 random VSTAT MCQs, videos outside the 77; pool of 502 minus
set 1 and the boxing MCQs; `random.Random(20261029)`; frozen in
`run_deepseek_vstat_mcq20b_full.sh`). All DeepSeek arms have its own shell (`--shell`).

| Arm (`results/expanded/agent_traces/…`) | Score |
|---|---|
| full expanded harness, 14k prompt (`vstat_mcq20b_full_shell_01`) | 17/20 |
| fixed tools, 14k prompt, no research (`vstat_mcq20b_fixed_shell_01`) | 17/20 |
| expanded + minimal prompt, answer-only from the full run (`…_full_minimal_shell_01`) | 16/20 |
| fixed tools + minimal prompt (`vstat_mcq20b_minimal_shell_01`) | 15/20 |
| bare DeepSeek **with the exactness paragraph** (accidental; `vstat_mcq20b_bare_01`) | 16/20 (Q504 timed out at 1,200 s, was heading to S) |
| GPT-6 Astra bare (original run) | 14/20 |

External models changed no answer with the 14k prompt. Misses: Q566 (hockey, "longest
game"; label likely from the on-screen timer at whole-second resolution; frame-level
timing says Game 4, gold Game 3; the minimal agent read the timer and matched gold),
Q1025 (shuffle puzzle: the 14k agent assumed the tiles stopped moving; bare tracked 26
moves and got it), Q1322 (tilt box). The clean held-out bare rerun (`vstat_mcq20b_bare_02`,
prompt below, `TIMEOUT=3600`) has **not been run yet**.

**Training MCQs (29), bare DeepSeek rerun with the clean prompt** (`train77_mcq_bare_02`,
four 1,200 s timeouts rerun at 3,600 s in `train77_mcq_bare_02_t3600`): **23/29**, the
same as the September bare run (23) and Astra (23); October 19 harness 27/29. Different
individual misses, same total, so 23 is a stable baseline; the harness margin comes from
long tracking questions (e.g. Q48 shell game: only the harness is right).

**Numeric (training 48):** September bare MRA 50.8%, Astra 72.7%, October 19 harness 45.2%
(harness better on 7, bare on 9, 27 ties): the old harness did not help on numeric.
**3-FRQ sample** (Q13, 27, 62, drawn from the October 19 harness's uncovered numeric
failures, seed 20261030; `frq3_full_shell_01`, full harness + 14k prompt + shell):
MRA 0.70 (cooking 7 ✓, horse-racing rank 10 vs 20, tennis 100 ✓) vs October 19 0.20,
bare 0.13, Astra 0.37. Selected on harness failure, so not representative. Q62 was the
first clear research win (pose model through the actor tools).

**Interpretation.** On MCQs bare DeepSeek-flash is already at Astra's level; the harness
adds ~1–4 questions. The "weaker model + harness beats Astra" case therefore rests on
numeric questions (bare 50.8% vs Astra 72.7% MRA), which the 77-question run measures.

**Boxing Q8 (gold 7)** after the actor-binding fix: full 14k prompt 2 (the tool now found
all 7 punch windows, but DeepSeek's verdicts rejected 5: "clinch", "other person"),
minimal prompt 4 (never used the pose tools). GPT-5.6 Sol via `astra_with_tools.py
--model gpt-5.6-sol`: bare (its own ffmpeg; it ignored our tools) 6, 6, 8, 7, 4, 7;
`--tools-only` fixed tools 6, 8, 5; `--tools-only` + RTMPose handoff 8, 8 (actor pipeline
end to end; one run bypassed the stub via `/usr/bin/ffmpeg` and was excluded). Same
candidates, different verdict model: the verdict step, not the tool, is DeepSeek's
bottleneck. A peak-merging rule for the double-counted window was considered and
rejected as Q8-specific tuning.

**77-question full run** (`train77_full_shell_01`, started 2026-10-29 ~21:10 after the
fixes below; `--parallel 4`): Q4 block counting 9 ✓ (earlier harness and bare 7);
Q5 book 13 ✗ (gold −5; every DeepSeek setup wrong, Astra right). Basketball Q1–3: WASB
still detects no ball (blocked), BoT-SORT useful.

### Integrity

- **Leakage audit** (`leak_audit.py` in the session scratchpad; checks dataset/grade
  fields in every call and result, forbidden paths, research web queries/URLs, and shell
  network commands): all kept MCQ runs, both bare reruns and the September bare baseline
  are clean. The September run is genuine (the contaminated one is `deepseek_webon`); one
  agent (Q75) listed `~/.cache/huggingface/hub`, which holds a VSTAT copy with only
  `redactions.json` and download scripts (no answers), and did not open it.
- **Answer-key reasoning:** every DeepSeek arm (bare and harness, 13–16 of 20 questions)
  sometimes reasons about distractors or "the benchmark's answer"; final justifications
  read were video-grounded. Using "my answer is not an option" to look again is common.
- **Exposure:** answer-bearing files (`datasets/*/vstat_qa_clean.json`,
  `datasets/video_index_v1_1/items/test.jsonl`) are readable by shell-enabled agents; dsh's
  sandbox `--ro-bind / /`. Guarantee is behavioural only. Options: mask paths in the
  sandbox, or split answer keys into a grader-only file outside the tree.
- **Bare prompt** (`config.yaml` `agents.deepseek.prompt_suffix`) restored to the September
  wording plus a strict no-internet line (shell routes named). The exactness/counting
  paragraph had leaked into the bare suffix and is removed; a comment forbids task guidance
  there. `vstat_mcq20b_bare_01` and `train77_mcq_bare_01` (deleted) used the leaked version.
- **Timeouts:** `agent_timeout: 1200` killed bare agents that were on track (Q29, Q40,
  Q504). Use `TIMEOUT=3600` for all DeepSeek runs (Video-Index protocol; September
  effectively had longer).

### Harness and infrastructure changes (live, uncommitted)

- **One folder per run.** `VR_STAGE_OUT` overrides each stage's output folder
  (probe/download/inference/answer drivers, `agent_evaluation_v2.py`);
  `expanded_pipeline.py --root DIR` puts `research/ downloads/ inference/ answer/` under
  `DIR`; `combine_question_runs.py --root` grades a run folder.
- **Launchers:** `run_deepseek_full_sample.sh` (any dataset, `--all` or `--index`, frozen
  `sample.json`, per-question pipelines, combine + grade); `run_deepseek_answer_from_run.sh`
  (answer-only from a full run's handoffs; `--minimal`, `--shell`);
  `run_deepseek_bare_sample.sh` (bare DeepSeek, any questions, one folder);
  `run_deepseek_vstat_mcq20b_{full,fixed,from_run}.sh` (set 2; `fixed` takes `--minimal`);
  `run_deepseek_frq3_full.sh`. `astra_with_tools.py --model`.
- **Local before Slurm.** The local full-run decision no longer trusts the per-frame
  estimate (it overestimated sampling adapters ~40×); with GPU room it always tries
  locally under the timeout. `local_run_max_seconds` 900 → 540. When free GPU memory is
  below `VR_LOCAL_MIN_FREE_GPU_MIB` (20 GB), builds and SAM3/D4RT jobs wait up to
  `VR_LOCAL_GPU_WAIT_SECONDS` (default 1200) before Slurm; the wait has its own budget and
  shows in status as `local_run.mode = waiting_for_gpu`.
- **Login-node limit is unverified:** no policy text or killer daemon found on
  `della-pli` (PLI's own head node; user slice 20 CPUs, ~100 GB RAM, no CPU-time ulimit).
  The 540 s cap rests on two unexplained SIGKILLs at ~600 s. A basketball SAM3 job that hit
  540 s while writing outputs completed locally in 354 s when rerun manually.
- **Environment store** (`tools/video_mcp_v2/env_store.py`, hook in `model_builder_jobs.py`):
  finished builds' `venv/` and `python/` are hardlinked into
  `tools/video_mcp_inference/env_store/` by content; failed builds' environments are
  deleted. Linking is host-side after the build; later sandboxes mount builds read-only.
  Existing environments deduplicated (1.26M files → hardlinks) and seeded (113,858 distinct
  files). `VR_MODEL_BUILDER_ENV_STORE=off` disables. Downloads are still per build.
- **Research policy fixes** (from 82 pipeline sessions' tool errors): pinned-repository
  source files (`.py .yaml .yml .toml .cfg .sh`) may contain "dataset" in their path (WASB
  keeps preprocessing in `src/dataloaders/dataset_loader.py`); extensionless docs
  (`LICENSE*`, `Dockerfile`, `requirements*`) and `.json/.ini/.cff` readable; search
  queries only refuse answer-key terms; arXiv abs/pdf/html/vN treated as one paper and a
  repository's own pages need no link. Basketball WASB ratings made under the old rule are
  quarantined in `research_cache/quarantine/wasb_basketball_blocked_loader_20261030/`.
- **Tool friction fixes:** `video_frames` accepts any mode word with `frame_indices`;
  `tile_width`, `wait_seconds`, document `length/limit`, `tail_bytes` are clamped instead of
  failing; inspect tools compact oversize prediction rows (`compact_predictions`);
  `probe_report_patch`/`read` explain missing parents; citation errors name the failing
  quote; adapter guidance says `--output` is the predictions.json **file**; predictions
  cap 20 → 64 MB with the size reported.
- **Actor binding:** when no skeleton has ≥50% keypoints in the SAM3 mask (point seeds
  often give a body part), bind the skeleton whose padded box holds ≥60% of the mask and
  beats the next by ≥0.2; otherwise no binding (gap). Fixed thresholds, not tuned to Q8.
- **Not done:** forwarding `GITHUB_TOKEN` to pipeline MCP servers (rate-limit 403s in 36 of
  82 sessions; blocked by the permission classifier; add
  `env: !!js "process.env.GITHUB_TOKEN ? { GITHUB_TOKEN: process.env.GITHUB_TOKEN } : {}"`
  under the `mcp-video` config in `deepseek.patch.yml` and export a read-only token);
  answering-sandbox read restriction; whether general VLMs (Qwen2.5-VL) count as
  specialists; minimal prompt with the gate kept on.

### Operator interventions

- Q504 (set 2): Qwen2.5-VL job estimated 4,489 s and queued ~28 h; run locally by hand
  (125 s), job record set to `complete_local` with a note.
- Basketball SAM3 (train77 Q1): local attempt hit 540 s while writing outputs; rerun by
  hand locally (354 s), record repointed; Slurm copies cancelled.

### Housekeeping and data

- Deleted: `cube_steps`, `cube_v74`, `deepseek_dlfix`, `failed10*` (except the
  `failed10_volleyball_03/04` folders that `boxing_volleyball_handoff` reads),
  `minimal_q8`; all ablation/debug folders in `results/expanded/agent_traces` (Astra/Sol
  tool runs, boxing debug runs). Kept there: the four set-2 runs, `frq3_full_shell_01`,
  `deepseek_vstat_boxing_mcq_full_shell_01`, bare runs, the 77-question run.
- File count: KARTHIKN fileset is shared (100M limit, ~97.5M used; sl2998 51.5M, rm4411
  17.8M, wc9403 10.5M). Ours 3.4M → 1.2M after cleanup (1.5M during the 77 run). Check
  with `checkquota` and `checkquota -f KARTHIKN`.
- **Video-Index v1.1** downloaded to `datasets/video_index_v1_1/` (revision `cafb5bd`;
  150 MCQs, 150 original videos, SHA-256 verified; `traces/` deliberately excluded because
  they hold other agents' answers). Median video 3.5 min, 38 over 10 min (max 2.6 h), 70
  with audio; licenses per source benchmark (17 unknown, 11 custom; research evaluation
  only). Best published agent (Opus 5.5) 46.7%. Needs a manifest converter, long-video
  handling and an audio/transcription tool before use.

## Configuration and operating notes

- [Acquisition](scripts/evaluation/model_downloads.yaml): store
  `models/downloaded_models`, 500 decimal GB, `include_conditional: true`.
- [Inference](scripts/evaluation/model_inference.yaml): every source frame; 3 Slurm
  attempts and 8 local build/smoke attempts per model; `smoke_test.frames: 8`;
  `local_run_max_seconds: 540` (local full run always tried first; waits up to
  `VR_LOCAL_GPU_WAIT_SECONDS`, default 1200, for GPU memory); default Python 3.11;
  `pli`/`gpu-test`/`pli-lc` queues. Finished build environments are hardlinked into
  `tools/video_mcp_inference/env_store/`.
  `pli-lc` has no explicit 8-GPU minimum for single-node jobs, but 1-GPU requests are
  excluded from its nodes; the profile requests a full node.
- [Pipeline](scripts/evaluation/expanded_pipeline.yaml): probe/download 3,600 s,
  inference/answering 90,000 s.
- Research cache: pass `--research-cache scripts/evaluation/results/research_cache/training`.
  The training cache holds one research entry per model revision (facts, profile,
  license), one download and integration entry per checkpoint, ratings, and
  `recommendations.json`; `catalog.md` summarizes it. Entries expire 30 days after their
  newest evidence or on a policy change.
- Local GPU: SAM3/D4RT run on the login-node GPU (2 slots, 540 s run cap, separate wait
  budget) before Slurm.
- Agent timeout: set `TIMEOUT=3600` for DeepSeek evaluation runs (config default 1200).
- Launch runs from tmux with `DEEPSEEK_API_KEY` exported. Never put credentials in Git.
  Optional: `SEMANTIC_SCHOLAR_API_KEY`.
- Do not edit harness files while a run is active: stages start fresh MCP servers per
  agent, so a mid-run edit mixes versions. Use a git worktree for parallel development,
  noting that ignored resources (venvs, datasets, models) must be linked into it.
- A run tag must be new for fresh research; resume with the same tag and inputs.
- The login host has rebooted several times; Slurm jobs survive, tmux and local runners
  do not. Local builds restart on the next poll after a reboot.

## Current state and next run

As of October 30, ~00:30:

- **Running:** the 77-question full expanded harness, 14k prompt, shell, `--parallel 4`
  (tag `train77_full_shell_01`; folder `results/expanded/agent_traces/train77_full_shell_01/`;
  2/77 done, ~15–17 h expected). Do not edit harness files while it runs. Restart/resume:

```bash
cd /scratch/gpfs/KARTHIKN/dl3533/visual_reasoning
bash scripts/evaluation/run_deepseek_full_sample.sh --dataset datasets/fable_test_data --all \
  --base train77_full_shell_01 --shell --parallel 4
```

- **After it finishes** (same research/model outputs, minimal prompt):
  `bash scripts/evaluation/run_deepseek_answer_from_run.sh --from train77_full_shell_01
  --base train77_full_minimal_shell_01 --shell --minimal`.
- **Pending baselines** (`export TIMEOUT=3600` first; no GPU):
  clean held-out bare `run_deepseek_bare_sample.sh --dataset datasets/vstat --base
  vstat_mcq20b_bare_02 --index 451 … --index 1322` (indices in
  `run_deepseek_vstat_mcq20b_full.sh`); bare DeepSeek on the 48 training numeric questions
  (`--dataset datasets/fable_test_data --base train77_num_bare_01 --index …`).
- Committed through `77846f3`. Everything from October 26–30 is **uncommitted**.
- Per-run layout (new launchers): `results/expanded/agent_traces/<base>/q<index>/{research,
  downloads,inference,answer}`, `logs/`, combined predictions and grades at the top.

## Next steps

0. Finish the 77-question full run; compare question by question with the September bare
   run (numeric MRA 50.8%) and Astra (72.7%). This decides whether the harness lifts a
   weaker model on numeric questions. Then the minimal-prompt answer-only rerun.
1. Ablation ladder the operator wants (a final version may be the minimal prompt for
   generalization): bare → fixed tools + minimal prompt → expanded + minimal prompt, on the
   held-out MCQs (have 15 and 16; bare_02 pending) and the 77 (fixed-minimal and bare
   numeric runs pending). Repeat MCQ arms 2–3× (run-to-run spread is ±2/29).
2. Post-run fixes: SAM3 output writing (overlays only where tools show them, faster mask
   saves); test whether the ~600 s login-node kill is real and raise the 540 s cap if not;
   `GITHUB_TOKEN` forwarding (operator edit); WASB basketball (confirm with the exact
   `dataset_loader.py` preprocessing whether it is preprocessing or domain mismatch).
3. Close the answer-file exposure (sandbox masking or grader-only answer keys) before any
   held-out or Video-Index run with shell-enabled agents.
4. Video-Index v1.1: manifest converter, long-video and audio handling, pilot on short
   videos.
5. Decide whether general VLMs may be research candidates; decide whether the minimal
   profile keeps the evidence gate.
6. Commit the October 26–30 changes.
