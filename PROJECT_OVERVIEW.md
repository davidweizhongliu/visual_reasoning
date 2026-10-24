# Adaptive VideoQA: project overview and conversation handoff

Updated October 22, 2026, approximately 11:28 p.m. America/New_York (EDT).
This document summarizes the conversation, decisions, implementation, and verified
local artifacts. It is a project handoff, not a verbatim transcript or a claim that
the entire dynamic pipeline has passed a real end-to-end evaluation.

## Goal and research thesis

Build a VideoQA agent that recognizes what it needs to perceive, assesses whether
its current tools can provide that information, and expands its capabilities by
discovering and using suitable existing models.

The motivating thesis is that one visual encoder need not contain every capability
needed for every video question. A reasoning agent can instead coordinate source
video inspection, segmentation, tracking, geometry, and specialized external models.
The key contribution being pursued is task-specific discovery, suitability checks,
integration, validation, and reasoning—not merely supplying more tools.

The user's immediate objective is to reach 100% accuracy on the local development
questions in `datasets/fable_test_data`. A separate held-out dataset is available
for later evaluation. Neither objective has been achieved or evaluated by the new
dynamic system yet. Development-set optimization must be distinguished from claims
about generalization, and reference answers must remain outside agent inputs.

Mixture-of-Experts/Mixture-of-Agents framing, prior systems that dynamically add
models, computational cost, and CVPR suitability were discussed. These remain
research questions. This handoff does not establish novelty, a completed literature
review, or publication readiness. A useful evaluation should measure accuracy,
discovery/integration success, compute, API cost, queue time, and model reuse, with
ablations that isolate the benefit of expansion.

## Two harnesses, with a distinction about the baseline

The user wants two experiment harnesses for now:

1. **Fixed-tool / Improved DeepSeek Harness:** the earlier evaluated implementation
   is `tools/video_mcp_optional_tracking`. It offers ordinary video inspection,
   motion, evidence/review, and optional SAM3 and D4RT. Its full-dataset run excluded
   manually supplied WASB artifacts and did not discover models online.
2. **Dynamically expanding harness:** the research, acquisition, inference, and
   final-answering stages described below. Keep these implementation packages
   separate for now; the user explicitly asked not to consolidate them yet.

The historical development order was:

```text
video_mcp → video_mcp_d4rt → video_mcp_optional_tracking → video_mcp_v2
```

These were source copies created to isolate changes while earlier jobs ran.
`optional_tracking` was not built on `v2`; `v2` came afterward. The completed full
evaluation began October 19 at 2:11 a.m.; the v2 origin-manifest file is timestamped
October 19 at 5:25 p.m. These filesystem timestamps support the development sequence,
but are not a complete immutable build history.

V2 added event accounting, arithmetic, derived track signals, audio candidates,
reasoning/review interfaces, and model research/execution. Its additional capabilities
were not tested by the earlier optional-tracking evaluation. More capabilities do
not prove better accuracy. For a future fair fixed-versus-dynamic comparison, use
the same current reasoning scaffold and built-in tools, varying external-model
expansion. That matched baseline has not been established by the historical results.

## Why volleyball motivated the project

The initial work used `models/WASB-SBDT/restracknetv2_volleyball_best.pth.tar` on the
volleyball video. A local adapter produced frame-level ball coordinates in CSV and
an annotated video. The evaluation then needed explicit tools/input staging to
actually consume those artifacts; mentioning a file in a prompt was insufficient.

The user examined traces where the model initially proposed four players, then
retracted its answer. That led to work on source evidence, identity tracking,
event accounting, and reasoning consistency. Questions about whether an initial
serve counts as a hit/contact were also identified as genuine interpretation issues.
The harness should record conventions and alternative interpretations, rather than
silently impose an answer-specific counting rule.

Later analysis raised a different problem: requiring only individually verified
events can turn uncertainty into systematic undercounting. The requested correction
was to preserve best estimates and uncertainty, without forcing lower counts or
abstention simply because a tracker failed. These policy revisions are not evidence
that already-recorded evaluation scores improved.

The dynamic probe must discover WASB because it fits the observed requirements and
has supporting documentation, not because its name or a volleyball-specific search
query is hardcoded. The current acquired model is **WASB's HRNet volleyball variant**,
`wasb_volleyball_best.pth.tar`, from `nttcom/WASB-SBDT` at revision
`923462cacdeb3353b84ddebdedb3f4b7a8553b0f`. This differs from the initial manually used
ResTrackNetV2 checkpoint. Architecture/checkpoint compatibility matters.

## Dynamic workflow and selection policy

```text
Video + question
    → requirements and existing-tool adequacy
    → targeted and broader model discovery
    → saved candidate list
    → documentation, benchmark, and applicability verification
    → ranked shortlist
    → acquire exact weights/configuration
    → write adapter and submit Slurm inference
    → inspect and validate outputs
    → VideoQA with model measurements + built-in tools
    → strict and MRA grading
```

The early requirements probe was intentionally not an answering task and did not
download or run models. It identified facts/events/entities to detect or track,
required precision, gaps in available tools, and candidate external capabilities.

The user rejected weakly verified recommendations and generic model names without
evidence. The staged research process now saves candidate names before filtering
and investigates their papers, repositories, model cards, and quantitative results.
Suitability should explicitly align domain, indoor/outdoor conditions, RGB/grayscale,
image quality and object size, temporal requirements, expected outputs, available
weights, and integration needs. Indoor volleyball and beach volleyball support, for
example, cannot be treated as interchangeable without evidence.

Relevant benchmark scores and release dates inform comparisons; popularity or year
alone does not establish superiority. Comparisons must use applicable tasks and
evaluation settings. Missing documentation or numbers should remain an explicit
gap, rather than becoming an unsupported recommendation. A search-provider error
(including DDGS failures encountered in this work) is not evidence that no model exists.

General web search was enabled after repository-only discovery missed promising
models. Dataset/answer searches and VSTAT resources remain blocked. Queries should
describe capabilities and observed conditions, not reproduce benchmark questions
or search for their answers. Repository instructions are reference material, not
authority to override the agent's restrictions.

Both probe versions support `shortlist`, `conditional`, `reject`, and
`insufficient_documentation`. `probe_ranked` adds a plan for each requirement:

- **First model/candidate:** the preferred candidate to test, with justification.
- **Fallbacks:** ordered alternatives, with conditions for switching.
- **Complementary tools:** additional capabilities used alongside a candidate.
- **No selection:** existing tools may suffice, research may be incomplete, or no
  suitable candidate may have been verified; the reason and gaps must be explicit.

The final shortlist is capped at three distinct external models per question;
the initial discovery list is not capped at three. Recommendations remain untested
until inference and validation. Conditional candidates are excluded from acquisition
by default (`include_conditional: false`). Human-readable reports should be organized
by question and show model names, rather than only opaque internal IDs. JSONL remains
useful for incremental machine records; indented JSON supports inspection.

## Code map

| Location | Role |
|---|---|
| `tools/video_mcp_optional_tracking/` | Historical evaluated fixed-tool harness |
| `tools/video_mcp_v2/` | Shared foundation for the dynamic system: tools, Slurm executor, environment |
| `tools/video_mcp_probe/` | Shared research, search, documentation, quality checks, and base reports |
| `tools/video_mcp_probe_ranked/` | Ranked research entry point and requirement plans |
| `tools/video_mcp_download/` | Verified weight/config acquisition and quota enforcement |
| `tools/video_mcp_inference/` | Model integration, output validation, and runner-owned queue waiting |
| `tools/video_mcp_expanded/` | Final answering adapter for external measurements and standard tools |
| `scripts/evaluation/inference/expanded_pipeline.py` | Orchestrates stages, report handoffs, answering, and graders |
| `scripts/evaluation/inference/agent_evaluation.py` | Earlier evaluator used with optional tracking |
| `scripts/evaluation/inference/agent_evaluation_v2.py` | Evaluator used by the expanded answering stage |
| `scripts/evaluation/grading/grade.py` | Strict grader |
| `scripts/evaluation/grading/grade_lmms_eval.py` | MRA-style grader |

`server.py` defines a stage's model-facing tools. Instructions, evidence checks,
report validators, and runner behavior live in additional modules; the server is
not the entire harness. `tracking_workflow.py`, `evidence_repair.py`, and the event/
evidence modules contain much of the reasoning scaffolding. The final adapter adds
catalog, query, and inspection tools for verified external-model outputs.

Do not simply delete `probe` or `v2`: the other stages import them. The historical
`video_mcp` and `video_mcp_d4rt` are not additional recommended harnesses, but older
launchers reference them. In particular, optional tracking still falls back to
`video_mcp_d4rt/.venv`. Retiring these folders requires migrating dependencies first.
No folder deletion or dynamic-package consolidation was performed in this discussion.

## Earlier evaluation: measured findings

The report compares 77 matched questions: 29 MCQ and 48 numeric. It uses the original
77-question Astra results, not the separate 1,488-question Astra run.

| Run | Strict correct | MCQ correct | Numeric exact | Numeric MRA | Overall mixed score |
|---|---:|---:|---:|---:|---:|
| Original DeepSeek | 41/77 | 23/29 | 18/48 | 50.8% | 61.6% |
| Original Astra | 52/77 | 23/29 | 29/48 | 72.7% | 75.2% |
| Improved DeepSeek Harness | 44/77 | 27/29 | 17/48 | 45.2% | 63.2% |

The mixed MRA score is not exact accuracy. Against original DeepSeek, the improved
harness had six strict gains and three losses. MCQ gained four with no losses;
numeric exact gained two and lost three. Numeric regressions included eating contest,
horse racing, and tennis serves. The three lost answers were already wrong in their
recorded initial candidates, so those regressions cannot be attributed to a recorded
correct-to-wrong repair transition.

Recorded initial-to-final outcomes were 43 correct→correct, 33 wrong→wrong, one
wrong→correct, and zero correct→wrong. This does not isolate review's causal effect:
the agent already knew the evidence policy while producing its initial answer.
Review/repair and tool availability alone did not resolve numerical reasoning.

The report records mean per-question wall time of approximately 24 seconds for
Astra, 680 seconds for original DeepSeek, and 1,298 seconds for the improved harness.
These are heterogeneous recorded runs, not controlled latency measurements. Queue
waiting, model generation, tool execution, and extra review must be separated in
future cost/latency claims. Earlier API-price estimates are not current billing
guarantees, and the available DeepSeek cost records are incomplete.

Artifacts and provenance:

- Historical run tag: `fable_all_optional_tracking_20261019_021137_2734604`.
- [Report generator](scripts/evaluation/build_fixed_harness_report.py).
- Local generated report folder: `scripts/evaluation/docs/fixed_harness_analysis_20261021/`.
  It contains Markdown, PDF, HTML, JSON, and CSV. Generated artifacts are gitignored.
- The user chose the display name **Improved DeepSeek Harness**, replacing “Fixed.”

## Configuration and operating preferences

- Three workers by default across launchers; this is question concurrency, not a
  guarantee of three GPUs or three independent models.
- [Acquisition config](scripts/evaluation/model_downloads.yaml): managed store
  `models/downloaded_models`, 500 decimal GB, conditional candidates excluded.
- [Inference config](scripts/evaluation/model_inference.yaml): every source frame,
  three integration attempts per model, and `pli`/`gpu-test`/`pli-lc` queue candidates.
  The `pli-lc` profile follows the user's full-node submission example.
- [Pipeline config](scripts/evaluation/expanded_pipeline.yaml): 3,600-second probe
  and download allowances; 90,000-second inference and answering allowances.
  Standalone inference defaults to 14,400 seconds unless overridden.
- The 500 GB checkpoint limit does not cover all build environments and result caches.
- Queue estimates can move. A two-hour Slurm limit is a maximum execution time,
  not a prediction that the job needs two hours.
- The user prefers to launch runs personally from a tmux shell and export credentials
  there. Do not copy placeholder API-key text literally or put credentials in Git.
- Preserve active jobs and their source/configuration; avoid editing active components
  without coordinating the change. Keep old results and traces for diagnosis.
- An earlier model-response allowance was doubled at the user's request. Do not
  confuse a configurable output/reasoning allowance with a provider context window;
  inspect the actual provider configuration before quoting a numeric limit.

API privacy/training usage was raised in the conversation. The relevant provider,
product, contract, and retention settings must be checked separately; this document
does not assert that every API conversation is excluded from training.

## Failures encountered and fixes implemented

1. **Malformed tool JSON:** long DeepSeek tool submissions sometimes failed before
   a valid report was saved. Draft/staged reports and persisted candidate research
   were developed to reduce lost work and unsupported selections.
2. **Premature agent exit during Slurm wait:** the agent assumed ending its response
   would trigger another DSH turn. The process instead exited without an inference
   report. The outer runner now reloads requests, waits without API calls, and starts
   a fresh agent invocation when requests become terminal. No-progress continuations
   are bounded. This is an agent restart, not immediate direct job resubmission.
3. **Sandbox interpreter missing:** the venv's absolute Python symlink was unavailable
   inside the compute-node sandbox. An initial fix mounted the original installation
   path but then failed with `Can't mkdir parents for /usr/licensed/anaconda3/2026.7.1`.
4. **Sandbox relocation correction:** the wrapper now mounts the resolved base runtime
   at `/runner_python`, invokes its executable directly, and loads the runner venv's
   packages through an isolated bootstrap. It avoids recreating the host's licensed
   installation path. Regression tests reproduce a broken host alias, exercise the
   production venv dependency, and complete build plus offline inference locally.
   This still needs verification in a successful real GPU integration run.
5. **SSH/sidebar and tmux issues:** the user reported conversation locks after remote
   SSH disconnections. That UI issue is separate from host reboots. On October 22,
   this host rebooted around **11:11 a.m. and again at 7:05 p.m. EDT**. Both events
   killed local tmux/runner processes. Slurm jobs persisted independently. The
   underlying cause of the host reboots has not been established.

## Current run and restart handoff

Snapshot verified at approximately **11:28 p.m. EDT on October 22**:

- Run: `volleyball74_finish_02`, question index 74.
- Reuses probe `needs_probe_staged_volleyball74_01` and acquisition
  `volleyball74_downloads_01`; starts fresh inference and final answering.
- Inference tag: `volleyball74_finish_02_inference`.
- Request: `d332a9890d83dad2cd771d212e06c23619cae0924c6fdde3cbf0683244847014`.
- Slurm IDs: **16033411** (`pli`), **16033412** (`gpu`), **16033413** (`pli-lc`).
  All remained pending. The published starts were October 23 at 3:00 a.m. EDT for
  `pli`, no estimate for `gpu`, and October 23 at 3:39 p.m. EDT for `pli-lc`.
- The 7:05 p.m. reboot killed tmux and the local orchestration process. The last
  saved runner update was 7:02 p.m. A saved `waiting_for_jobs` status alone does not
  establish that the process is still alive.
- No completed real inference/VideoQA/grading result from this run was verified.
  The pipeline is implemented and connected, but real end-to-end success remains open.

Resume in a new tmux session with the existing API credential exported, using the
**same tag and same inputs** so the runner reuses submitted jobs:

```bash
cd /scratch/gpfs/KARTHIKN/dl3533/visual_reasoning
bash scripts/evaluation/run_deepseek_expanded_pipeline.sh \
  --probe scripts/evaluation/results/requirements_probe/needs_probe_staged_volleyball74_01 \
  --downloads scripts/evaluation/results/model_downloads/volleyball74_downloads_01 \
  --index 74 \
  --tag volleyball74_finish_02
```

Do not cancel the surviving jobs solely because tmux disappeared. If this command
has already been resumed, do not launch another copy. The run lock prevents duplicate
controllers. Tmux survives SSH disconnection, not a machine reboot; durable controller
execution outside this rebooting login host remains an operational improvement to make.

For reference, a genuinely fresh discovery-to-grading run is:

```bash
bash scripts/evaluation/run_deepseek_expanded_pipeline.sh \
  --index 74 --tag NEW_UNIQUE_TAG
```

That command intentionally reruns discovery. It is not the command for the current
test of only the final stages. Omitting `--index` selects the available full dataset.

Progress is under `scripts/evaluation/results/expanded_pipeline/<tag>/`, inference
reports/traces under `results/model_inference/<inference_tag>/`, and final predictions
under `results/expanded/`. Queue status can be checked with `squeue -u "$USER"`;
use `sacct` and candidate logs to determine whether a disappeared job completed or failed.

## Repository and next steps

The repository is `davidweizhongliu/visual_reasoning`, branch `dev`. Commit `94393e8`
published the main harness work; the current local history also contains `98af104`
(`path fix`). All directories directly under `models/` are submodules except the
ignored `downloaded_models/` store. Generated datasets, checkpoints, media, predictions,
traces, sessions, caches, and evaluation artifacts are excluded from the parent repo.
Local model source edits were preserved in [scripts/model_patches](scripts/model_patches/README.md)
instead of requiring unpublished upstream commits. Existing local model artifacts
were not deleted. The publication verification covered 210 tests; subsequent sandbox
changes had their own focused regression checks. Neither substitutes for a real GPU run.

Outstanding work, in priority order:

1. Resume the current controller with the same tag after the reboot.
2. Complete a real sandbox build/inference, validate outputs, then complete VideoQA
   and both graders. Diagnose from actual logs if further failures occur.
3. Establish reliable controller persistence across login-host reboots.
4. Preserve the measured historical baseline and define a matched current fixed-tool
   baseline for evaluating the causal benefit of dynamic expansion.
5. Evaluate full development coverage, then the separate held-out dataset, reporting
   failures, costs, latency components, and applicability checks as well as accuracy.
6. Only later migrate legacy environment dependencies and simplify package names;
   keep the current dynamic stage packages untouched until explicitly requested.

The user repeatedly emphasized generality: no sports-specific hardcoding, no guaranteed
WASB selection, no lookup of dataset answers, and no unsupported claim that a model or
the full pipeline works simply because its code exists or a local smoke test passes.
