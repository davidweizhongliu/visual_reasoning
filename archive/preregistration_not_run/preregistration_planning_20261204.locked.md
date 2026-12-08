# Pre-registration: planning ablation (text plan vs video plan), DeepSeek

Written 2026-12-04 ~02:30 EST (07:30 UTC), last changed ~03:56 EST (--slurm overview waits for the transcript like a local run; code hash),
before any question started (the noplan runs were stopped before any question; the videoplan runs were relaunched at ~03:56
and wait for their SLURM GPU job; earlier changes: 02:40 event.txt wording, ~03:01 infrastructure made
invisible to the agent, ~03:25 stopping a command stops it on the node too, ~03:34 noplan arm dropped, ~03:39 a fourth, 1-GPU candidate job). Not to be edited after the first question starts; amendments go in
`preregistration_planning_20261204.amendments.md` with a timestamp. No other planning arm is planned.

## Why
Perception-as-Text prepares its overview from a plan made by a text-only call on the question (`question_plan`): which
things to track or watch hands on, the moment the question hinges on, and which optional passes to run. Claim to
test: planning the next logical steps *without* seeing the video gives a better plan, because the model's text
reasoning is strong. A planner that sees frames can misread them and plan around the misreading, and the agent then
follows that wrong path.

## Arms (DeepSeek-V4.1-Flash-1017 through dsh 0.2.1-rc.2, `harness/run_eval.py`, 3600 s per question)
- **text** (control, existing runs): the paper's Perception-as-Text runs `vi144_vtools_v05`,
  `vstat_ytnum100_vtools_v05_01`, `vstat_yt100_vtools_v05_01`, `vstat_selfrec100_vtools_v05_01`
  (Hugging Face `dl3533/vt-harness-runs`), scored on the answer **before** the check turn (`first_answer`, as in
  `scripts/analysis/check_and_split.py`; a missing first answer counts as wrong).
- **videoplan** (`./vt-eval run --model deepseek --arm videoplan`): identical, except the plan is made from the
  question **and 8 frames** at (k + 0.5)/8 of the video's duration (JPEG, at most 512 px wide, each labelled with its
  time). Same model (`deepseek-flash`), same prompt except one sentence ("From the question text alone" becomes
  "From the question and these 8 frames of the video (evenly spaced, each labelled with its time)"), same
  max_tokens (3000), same parsing. Plans cached separately (`question_plan_video.json`). If no frame can be decoded
  or the call fails, the plan is empty for that question (as when the text planner fails). The one agent-visible
  wording that states where the plan came from (`event.txt`: "described from the question alone") reads "described
  from the question and 8 frames of the video" in this arm, so the agent is not told a visual reading came from the
  question.

New runs: `<set>_deepseek_videoplan` for set in video-index, vstat-numeric, vstat-mc, vstat-selfrec. No check turn (none is used in the comparison anyway). 4 workers per run.

Question sets (sha256 of the sorted index list as JSON):
- Video-Index 1.1, all 144 questions.
- VSTAT YouTube numeric 100 (`vstat_youtube_numeric100`): 3846637febe0e364cbcee99ea4712586f3085bc1dd98cf257824f245246cb38a
- VSTAT YouTube multiple choice 100 (`vstat_youtube100`): 8c9e6c077bec163a42f37a3a12a8045b80d6f160399cfced90c27ca6138c0342
- VSTAT self-recorded 100 (`vstat_selfrecorded100`): b71e37eac88bffd751ad9667859db3b4a607bbadf3d1dff6e4cf98d6ed4346d3

Code: branch `repo-cleanup` at 2d3e3c5 plus uncommitted harness changes (sha256 of the output of
`git diff HEAD -- harness config.example.yaml; cat harness/agent_remote/*.py harness/vtools/remote_whisper.py`:
71e49021e5abf1213e06182500c34394f20618375e196ddb6307540dc59b4cdf), to be committed unchanged.

Infrastructure difference from the control, fixed in advance: the vt servers run in one shared SLURM job
(`vt-eval serve`), and every vt command, the overview, the transcript index, and the agent's own ffmpeg/ffprobe and
faster_whisper run on that node instead of beside the agent. This is invisible to the agent: stand-ins
(`harness/agent_remote`) are mounted over the real ffmpeg, ffprobe and `faster_whisper/__init__.py` at their usual
paths inside its sandbox, its VT_SERVER is a local relay address (no token), and its environment, commands, files and
outputs are those of a run without `--slurm` (checked side by side on one video before the runs). Commands naming a
file outside the working folder run locally as before. A command the agent stops (dsh's SIGTERM then SIGKILL,
`timeout`, Ctrl-C, kill) stops on the node too: the signal is forwarded and the exit code, last output and output file
matched a local run in a side-by-side test; after a SIGKILL the node's copy dies within about a second. Known differences: run time, and faster_whisper runs on the
GPU even when the agent asks for the CPU (numerically slightly different transcripts are possible).

## Hypotheses and tests (fixed now)
Correctness per question: Video-Index and VSTAT multiple choice by accuracy, VSTAT numeric and self-recorded by
exact match (`harness/score.py`, no time limit beyond the run's 3600 s). The three VSTAT sets are pooled (300
paired questions); Video-Index is reported separately, as for the overlay and flat-tools ablations.

- **H1 (primary):** pooled VSTAT, text > videoplan. Exact two-sided McNemar on the paired questions, alpha 0.05.
- **H2:** Video-Index, text > videoplan. Exact two-sided McNemar.
- **Descriptive:** each set separately; the 33-question Video-Index perception subset (as in the
  ablation charts); MRA for the numeric sets.
- **Mechanism (descriptive, after scoring):** for questions text gets right and videoplan gets wrong, compare the two
  plans and the traces, and count how often the video plan names a different thing, event or subject than the text
  plan (a visual misreading at planning time) and the agent follows it. Reported as counts with examples; not a test.

## Scoring rules
- First attempt per question only. A question that times out (3600 s) or ends without an answer counts as wrong and
  is not rerun.
- Exception, fixed now: a question whose attempt failed only because the vt servers were unreachable (the SLURM job
  ended or was cancelled; the runner logs it) may be rerun once on a new job. Each such rerun is listed in the
  amendments file.
- DeepSeek API errors are retried by the agent CLI, as in the control runs.
- Questions whose sessions read answer-bearing files (`scripts/analysis/leak_audit.py`) count as wrong.

## Commitments
- Every run listed is reported, whatever it shows.
- No harness change during the runs, and no other runs of these arms on these questions before the analysis above.
- The control runs (November 2026, local GPU) are not rerun: `deepseek-flash` is still DeepSeek-V4.1-Flash-1017,
  the model of the control runs. Run-to-run noise is stated now: two DeepSeek runs of the same arm can disagree on
  many questions (23 of 144 on Video-Index for the baseline), and differences between arms are read with that in
  mind.
