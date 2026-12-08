# Pre-registration: plan ablation (question plan from text alone vs. from an agent that watches the video)

Written 2026-12-04, before any of these runs started. Not to be edited after launch; amendments go below with a
timestamp. Third DeepSeek ablation, after overlays and flat model tools. Tests the paper's claim that passing evidence
as text avoids visual mistakes that turn into reasoning errors, at the point where Perception-as-Text decides what to
measure.

## Arms
- **Text plan (paper):** before the agent starts, one text-only call on the question (never the video or the answer)
  writes the question plan: up to 3 things to track or watch hands on, the moment the question hinges on, and whether
  to read displays or scene motion. The prepared overview adds the passes the plan asks for.
- **Watched plan (new):** the same plan prompt and JSON, written by a DeepSeek agent (dsh, same model and sandbox) that
  can watch the video as it wishes first: its own shell with ffmpeg and Python/OpenCV, frames, clips and contact sheets
  opened with read_image. No vt, never the answer; own workspace; 15 min limit; resumed once if it ends without the
  JSON; without a plan the overview keeps only its question-independent passes. run_eval.py --plan-agent.
Everything else is identical: vt, the overview passes, the agent prompt (event.txt says the moment was described "from
the question and a look at the video" instead of "from the question alone"). No check turn (as in the rebuttal
overlay runs, amendment 2 of 2026-11-25: it changed 1.5% of answers, net -3, at about half the arm's extra tokens).

## Runs (first runs only; no time limit in scoring; DeepSeek's 3,600 s per-question limit for the answering agent)
Harness: the sealed ablation worktree /mnt/video/vr_ablation (commit ea4ee5a plus --plan-agent and the speed-only
VT_SERVERS_PER_GPU patch of 1a87ef4; the exact diff is saved next to the runs as _plan_agent_ablation.diff), DeepSeek-
V4.1-Flash in dsh 0.2.1-rc.2, flags `--vtools --overview --origins --speech-overview --plan-agent` (no `--reconcile`).
Runs: `vi144_vtools_v05planagent_01` (Video-Index 1.1, 144), `vstat_ytnum100_v05planagent_01`,
`vstat_yt100_v05planagent_01`, `vstat_selfrec100_v05planagent_01` (frozen samples vstat_youtube_numeric100,
vstat_youtube100, vstat_selfrecorded100). Smoke test before launch: HSS development set q2, q3 (not evaluated).
4 L40s, 3 vt servers per GPU, 12 agents per run; server count changes speed, not results.

## Comparison and test (fixed now)
Against DeepSeek's Perception-as-Text runs in the paper (vi144_vtools_v05, vstat_*_vtools_v05_01), on answers before
any check turn: the text arm's first_answer (recorded in every run; a question without one counts as no answer) and
this arm's only answer. Scored as in Table 1: Video-Index and YouTube MC by accuracy, YouTube numeric by
exact match (score.py), self-recorded by correctness with numeric questions by exact match (as in tool_use.py).
- **H (primary):** pooled over the four sets, the text-plan arm is more accurate than the watched-plan arm. Exact
  two-sided McNemar on the pooled pairs, alpha 0.05. Per-set results and MRA on numeric sets descriptive.
- Descriptive: how the plans differ (things, event), planner time and tokens, and on which questions the watched plan
  names an event that does not happen in the video.
- The text arm ran earlier (harness commit dc4f0a5, before sealing), as for the other two DeepSeek ablations; this
  is stated with the result.

## Scoring rules (as in the paper)
First answered attempt per question; API failures retried; oversized requests count as no answer and are not rerun.
Questions whose sessions (answering agent or planner) read answer-bearing files count wrong.

## Commitments
Every run listed is reported whatever it shows. No other runs of this arm on these questions; no harness change during
the runs.

## Note (2026-12-04, before any question ran)
A first launch with the check turn was stopped by the user within a minute, before any question started (no traces, no predictions); its empty run folders were removed and the runs relaunched without it, as above.
The relaunch was stopped again about 2 minutes in, before any question finished (no predictions), because 12 vt servers without thread caps overloaded the CPUs (load ~600 on 124 cores); its partial folders were removed and the runs relaunched with torch/BLAS/OpenCV capped at 8 threads per process (speed only).

Amendment, 2026-12-05 (scheduling only, written before the resume): at ~01:05 UTC the user paused all four runs to
free the GPUs for an Argon test, with 313/444 questions answered (finished rows kept; the ~48 unanswered in-flight
questions had no predictions and start again from scratch). The remaining questions resume through run_eval.py --jobs
(one queue for all four runs, longest video first, 48 workers over 12 vt servers, 3 per L40) with the same flags,
code, sandbox and run folders. Speed only: no setting that affects answers changes.

Amendment, 2026-12-05 ~04:15 UTC (contamination fix, written before resuming): a trace scan found that the planner
agents could read the repo's cached text-only plans (harness/question_plans.json, scripts/cache/question_plan.json and
copies in other worktrees), which the sandbox did not hide. In 65 of the 313 answered questions the planner opened them
(14 VI, 21 VSTAT numeric, 16 YouTube MCQ, 14 self-recorded); 18 of those 65 plans equal the text-only plan exactly.
No gold answers were reachable (a few agents also looked for the Hugging Face dataset caches on the volume, which held
only a README and refs). Decision (the user): those 65 questions are rerun with every plan-cache copy and the volume
HF dataset caches hidden; their earlier rows and traces are kept aside (predictions_contaminated_20261205.jsonl,
traces_contaminated_20261205/ in each run folder; list in runs/_plan_agent_contaminated_20261205.json). The other 248
answers are kept. The remaining 131 questions run with the same hidden paths. The resume starts after the Argon overlay
rerun (GPUs). Nothing else changes.

**Amendment (2026-12-05, 07:40 UTC): stopped early.** The user stopped the resumed run at 310/444 questions answered
(VI 110, VSTAT YouTube 78, self-recorded 62, numeric 60), before seeing any per-question test beyond interim accuracy,
to run a DeepSeek v5 arm without the prepared overview and question plan first (runs `*_v05noov_01`): if that arm does
not differ from the text-plan arm, the plan ablation is not worth finishing. The ~48 questions in flight at the stop were
not recorded. Interim accuracy at the stop (first answers, same questions): text-only plan 50.0 vs video-watching plan
49.2 (VI exact 22.7 vs 21.8; VSTAT MRA 65.2 vs 64.4). The remaining 134 questions may be resumed later with the same
harness and flags; any analysis of the partial run is reported as such (questions answered so far, not the full set).

## Amendment 2026-12-06: planner time cap removed, 49 questions rerun
The DeepSeek planner had an unannounced 900 s cap (run_eval.py agent_plan, timeout=900; killed at 900 s, then one forced
"reply now with the plan" resume of at least 120 s). It cut 49 of 444 planners (48 then gave a forced plan; VI q136 gave
none). The cap is removed (no planner time limit) and those 49 questions are rerun in full (new planner, new answer),
same flags, no time limit; their first rows and traces are kept aside (*_plancap900_20261206). The other 395 questions
are unchanged. Decided before seeing any rerun result.
