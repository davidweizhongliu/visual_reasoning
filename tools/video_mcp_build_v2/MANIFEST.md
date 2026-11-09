# v4 expanding harness: agent-built measurements

Design: `scripts/evaluation/results/analysis/v4_custom_measurements_design.md`. v4 = v2 plus one more way to fill a
capability gap: the agent writes, validates and caches its own measurement script. Developed on train-77 only.
Every existing file v4 was derived from is unchanged (sha256 checked before and after the build, 288 files).

| Part | Files |
|---|---|
| Research: deciding observations with **routes** (several ways to the same fact, by effort; MCQ: routes that tell the options apart), `build_custom_measurement` specs describing a **tool** (what it computes, inputs, parameters the caller sets, specialists it may use, routes it serves) | `tools/video_mcp_probe_ranked_v5/ranked_report.py`, `server.py` (`custom_recipe_search`), `test_v5_build_plans.py`; entry points `scripts/evaluation/inference/expanded_probe_v5.py`, `requirements_probe_ranked_v5.py`, `requirements_probe_v5.py` |
| Build: tools, optionally chaining specialists | `tools/video_mcp_build_v2/measure.py` (sandboxed runner, specialist inputs, span rule, transformation tests, verdicts, tool definitions), `server.py` (the answer stage's viewing and specialist tools + build tools; no shell, no answer tools), `recipes.py`, `scripts/evaluation/inference/custom_build_v5.py` (stage runner; stages acquired models for the build agent) |
| Answer: built tools and specialists, all callable; the research brief | `tools/video_mcp_expanded_v5/built_tools.py` (list/run/query/inspect/dismiss, use-or-dismiss audit, trace raw + overlays), `segments.py` (`video_segment`), hooks in `external_results.py`, `evidence_repair.py`, `v2_preserve.py`, `server.py`; `scripts/evaluation/inference/agent_evaluation_v5.py` (`research_brief_text`), `expanded_evaluation_v5.py` (no logic reviewer) |
| Pipeline and launchers | `scripts/evaluation/inference/expanded_pipeline_v5.py` (pre-build handoff for the build agent, `built_tools` and `research_brief` in the handoff, likely-answer text withheld from the brief), `scripts/evaluation/run_deepseek_full_sample_v5.sh`, `run_deepseek_expanded_pipeline_v5.sh` |

## Build sandbox
`bwrap --unshare-all` (no network) with only a whitelist mounted: system libraries, the measurement interpreter's
prefix and its site-packages, the script, the video (read-only) and the output folder. Datasets, results, notes and
the home directory do not exist inside. The build agent has no shell; code runs only through `measure_run`.
Measurement interpreter: `VR_MEASURE_PYTHON` (the launcher sets the answering agent's python3; relocate.py rewrites
it per site), which must import numpy and cv2.

## Script contract
`python3 script.py --video V --out DIR --params P.json [--start-frame S --end-frame E]` writes `DIR/measurement.json`:
`output_description`, `records` (`frame_index`, `status`, `data` with box/point/keypoints/line fields the overlay
renderer draws), optional `series`, `events`, `summary`. Values tuned to the video go in `params`.

## Validation
Frame checks (`measure_inspect`, drawn beside clean frames) and transformation tests on a transformed copy of the
run's own span (only that span is encoded): `mirror_horizontal` (`x_mirrored`, `event_count_equal`),
`drop_alternate_frames` (`event_frames_halved`, `event_count_equal`, `summary_equal`). useful = agreeing checks on
≥3 frames and ≥1 passed test (no failed test cited); uncertain = ≥1 frame check; else unusable. A run on any span
(whole video or start/end frames) can be validated; its span is recorded as coverage and shown to the answering agent.

## Scale (long videos): segments within fixed limits
Heavy work never covers a whole long film; every tool stays within its existing cap by working on spans:
- Build scripts: one run covers at most 600 s of video (`MAX_SPAN_SECONDS`); runs and tests are otherwise bounded
  only by the build stage deadline (`timeouts.build`, 90000 s). Transformation tests reuse the run's span.
- SAM3 / D4RT (unchanged shared code, whole-video cap 600 s): the v4 answer tool `video_segment` cuts an exact-frame
  clip of at most 600 s (`tools/video_mcp_expanded_v5/segments.py`; segment frame i = source frame start + i).
- External model reruns: at most 600 s worth of processed frames per rerun (`MAX_RERUN_SECONDS`; a larger frame_step
  reaches further, sparsely). Initial integration already runs a validation window of at most 64 frames.
Output size scales with the video (at most one record per frame; max(20 MB, 2 KB/frame)). Frame counts come from the
shared probe cache. Answer-stage queries page records, series and events. Kept: 50 output files per run, 200 KB of
code, 3 frame checks for useful.

## Tests
`tools/video_mcp_build_v2/test_build_v2.py` (11; needs `VR_MEASURE_PYTHON`), `tools/video_mcp_probe_ranked_v5`
(`test_v5_build_plans` 10 + the copied v2 suites 62), `tools/video_mcp_expanded_v5` (`test_built_tools` 6 +
the copied suites 25).
