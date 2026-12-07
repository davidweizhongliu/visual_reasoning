---
license: other
---

# vt harness runs (HSS-44, Video-Index and VSTAT)

Complete outputs of the vt video-tools harness and the bare baselines for DeepSeek V4.1 Flash, run through the `dsh`
0.2.1-rc.2 agent. Each run folder contains the run config, every agent trace and log, and the agent workspaces.
**This repo contains gold answers for both datasets, including the Video-Index test set; access is gated.**

Code: github.com/davidweizhongliu/visual_reasoning, branch `dev`. `harness/` is v5; `harness_v03/` is v2.

## HSS-44 (development set, open-ended, graded by hand)

| Run | What | Score |
|---|---|---|
| `hss44/hss44_bare_01` | bare DeepSeek, DeepSeek API | 11/44 |
| `hss44/hss44_bare_02` | bare DeepSeek via OpenRouter; stopped after 26 questions | partial |
| `hss44/hss44_vtools_01` | early vt harness; stopped after 2 questions | partial |
| `hss44/hss44_vtools_02` | vt harness | 10/44 |
| `hss44/hss44_vtools_03` | vt harness (v2, the 14/44 version) | 14/44 |
| `hss44/hss44_vtools_05` | vt harness v5 (commit 4faaef6) | 16/44 |
| `hss44/hss44_vtools_05_q181` | v5 rerun of q181, which errored in vtools_05 | 1 question |

`predictions.jsonl` has `correct: false` throughout for HSS: answers are free text and were graded by hand.

## Video-Index v1.1 (test set, 144 multiple-choice questions)

The 6 questions with corrupted videos are left out (original numbers 72 to 75, 100 and 150). Scores use the one-hour
rule: a right answer that finished after 3600 s counts as wrong.

| Run | What | Score |
|---|---|---|
| `video_index/vi144_vtools_v03` | v2 (`harness_v03`, commit 98bb6a7) | 35/144 (37 by the runner's count; q142 and q148 ran past the hour) |
| `video_index/vi144_vtools_v05` | v5 (`harness`, commit 992bba5, `--speech-overview`) | 38/144 |
| `video_index/vi144_vtools_v05ovl_01` | ablation: v5 with the overlay observation format (`--observation overlay`, branch `ablation-observation`): every measurement drawn on frames instead of returned as JSON; same tools, models, flags and question plans | 31/144 |
| `video_index/vi144_vtools_v05models_01` | ablation: v5 with flat model-level tools instead of vt's intent-level commands (`--tools models`, branch `ablation-actions`): `sam3`, `sam3-video`, `siglip`, `siglip-embed`, `depth-anything`, `moge`, `vitpose`, `text-detect`, `ocr`, `whisper`, `flow`, `framediff`, `camera-shift` as separate shell commands with raw outputs; same models, overview, flags and question plans | 30/144 |
| `bare/vidx_bare_deepseek_per_question.csv` | two bare DeepSeek runs, per question, with gold (150 rows) | 33 and 34 on the 144 (34 and 35 on all 150) |

The bare CSV's rows match the 144 questions in order once rows 72 to 75, 100 and 150 are dropped. Do not match them
by benchmark and duration, because S-EMBER repeats durations.

## Video-Index v1.1 with the leaderboard's own agent CLIs (`video_index_native/`)

v5 added to the Video-Index leaderboard's protocol: the same CLI, flags (reasoning effort as on the leaderboard), prompts
and 3600 s rule, served through Kaggle's model proxy, plus vt, the prepared overview and the check turn (branch
`native-cli`, `harness/native.py`). Compared with the leaderboard's official bare results wherever they exist; those
official results take precedence. GPT-6.1 Terra and GPT-6.1 Sol are not on the leaderboard, so bare runs with the
leaderboard's protocol (same CLI, flags, prompts; no vt, no overview, no check turn) were made on the same day as their
v5 runs and are included as their baseline. They are not official Video-Index results. Scores count all 144 questions;
a question with no answer counts as wrong.

| Folder | Model / CLI | Result |
|---|---|---|
| `video_index_native/vi144_native_gem38flash_v5` | Gemini 3.8 Flash, Gemini CLI 0.64.0, v5 | 52/144 (leaderboard bare: 54/144; 54/144 with no time limit: q17 and q139 were right after 3600 s); no unanswered questions. **q64 and q121 count as wrong:** while answering them the agent read their gold answers from a local copy of this repository that the sandbox did not hide (found by a leakage audit of every run, 2026-11-20); their rows in `predictions.jsonl` still say `correct: true`. The 43 questions that hit our agent environment's broken faster-whisper (PyAV 19 incompatibility) were redone after the fix (earlier results and traces in `_broken_whisper_20261114/`), and the 34 questions where Gemini CLI 0.64.0's flag check blocked `vt` calls were redone with the check removed (in `_taint_20261115/`). |
| `video_index_native/vi144_native_argon_v5` | Gemini 4 Argon, Gemini CLI 0.57.0, v5 | 70/144 (leaderboard bare: 59/144); 2 no answers: q17, q54. Argon was one of the models whose leaderboard runs selected Video-Index 1.1's questions, so its leaderboard score on this set is biased low. |
| `video_index_native/vi144_native_gpt61terra_v5` | GPT-6.1 Terra, Codex 0.154.0, v5 | 57/144 (not on the leaderboard; same-day bare: 62/144); q58 answered after 4704 s (wrong) |
| `video_index_native/vi144_native_gpt61terra_bare` | GPT-6.1 Terra, Codex 0.154.0, bare | 62/144 (same-day baseline, not an official result) |
| `video_index_native/vi144_native_gpt61sol_v5` | GPT-6.1 Sol, Codex 0.154.0, v5 | 60/144 (not on the leaderboard; same-day bare: 59/144) |
| `video_index_native/vi144_native_gpt61sol_bare` | GPT-6.1 Sol, Codex 0.154.0, bare | 59/144 (same-day baseline, not an official result) |

Codex: the leaderboard does not publish its Codex instructions file, so its Claude Code system prompt was adapted; the
model catalog sets direct tool calls (the default catalog entries for these models gave the model no tools). Secrets
that an agent printed with `env` in two Gemini 3.8 Flash traces (q21, q100) are replaced by `<REDACTED>`.

Settings that differ from the leaderboard, all needed for the CLI to run through the proxy or to finish: Gemini CLI's
history-compression helper points at the run's own model (the proxy does not serve the default helper); Node heap 12 GB;
shell-command and stream timeouts raised to 1 h; overview images the provider's input filter rejects are split into
parts before the agent starts (same frames, smaller pages). No time limit was imposed; answers after 3600 s count as wrong (see the table).
`predictions.jsonl` rows record `wall_seconds`; questions with no answer (empty provider replies) are listed in the table.

**Overlay ablation, Gemini 4 Argon** (post-submission, 2026-11-19/20; branch `native-overlay` = `native-cli` +
`ablation-observation`, `native.py --v5 --observation overlay`): v5 with every measurement drawn on frames instead of
reported as text, sealed `vt` client, same overlay code as the DeepSeek overlay runs (`video_index/vi144_vtools_v05ovl_*`,
`vstat/*_v05ovl_01`), same CLI and settings as Argon's v5 runs, no time limit.

| Folder | Set | Result (baseline / overlays / v5 text) |
|---|---|---|
| `video_index_native/vi144_native_argon_ovl` | Video-Index 144 | 59 (leaderboard) / 60 / 70 of 144; no unanswered questions |
| `vstat/vstat_ytnum100_native_argon_ovl` | VSTAT YouTube numeric 100 | exact 49 / 58 / 62; MRA 0.623 / 0.696 / 0.733; 2 no answers (q253, q267: requests over the proxy's 100 MiB limit) |
| `vstat/vstat_selfrec100_native_argon_ovl` | VSTAT self-recorded 100 | official score 80.2 / 83.2 / 87.2; no unanswered questions |
| `vstat/vstat_yt100_native_argon_ovl` | VSTAT YouTube multiple choice 100 | 73 / 73 / 79 of 100; no unanswered questions |

## VSTAT (held-out tests)

VSTAT (`nyu-visionx/vstat`, revision 21b3198). YouTube clips are not hosted by VSTAT and were fetched with its own
download script; sources that had become private or removed were skipped in the same seeded order (listed in each
sample file). v5 runs use the flags of the Video-Index v5 run. One-hour rule as above.

**Multiple choice**

| Run | What | Score |
|---|---|---|
| `vstat/vstat50_bare_01` | bare DeepSeek on `vstat_mcq50` (50 random VSTAT MCQs, seed 20261106, list in `vstat/vstat_mcq50.json`) | 33/50 (YouTube 4/14, self-recorded 4/7, synthetic 25/29) |
| `vstat/vstat50_vtools_v05_01` | v5 on the same 50 | 38/50 (YouTube 8/14, self-recorded 5/7, synthetic 25/29) |
| `vstat/vstat_yt86_bare_01` | bare on 86 further YouTube MCQs (one per video, seed 20261112, list in `vstat/vstat_youtube86.json`) | 65/86 |
| `vstat/vstat_yt86_vtools_v05_01` | v5 on the same 86 | 65/86 |

YouTube-100 (`vstat/vstat_youtube100.json`) = the 14 YouTube questions of `vstat_mcq50` + the 86: bare 69/100, v5
73/100 (v5 alone right on 9, bare alone on 5).

**Free response (numeric), scored with VSTAT's official mean relative accuracy (MRA)**

| Run | What | Score |
|---|---|---|
| `vstat/vstat_ytnum100_bare_01` | bare on 100 YouTube numeric questions (one per video, seed 20261113, list in `vstat/vstat_youtube_numeric100.json`) | MRA 0.437, exact 30/100 |
| `vstat/vstat_ytnum100_vtools_v05_01` | v5 on the same 100 | MRA 0.517, exact 40/100 |

Notes on the numeric runs. The bare run's `predictions.jsonl` has rows for 8 questions that failed when the machine's
disk filled, followed by their successful retries; v5's has rows for 20 questions that failed because the agent CLI
reused DeepSeek file IDs cached from an earlier run, followed by their successful reruns. Score the last row without an
error for each question (as `score.py` in the code repository does). v5's question 20 ran with a partial overview (a
cache file damaged by the disk-full episode).

## Layout of a run

`run.json` (config and code commit), `predictions.jsonl` (one row per question), `traces/qNNNN/` (prompts, agent
session, stdout/stderr of the first turn and the check turn), `work/qNNNN/` (the agent's workspace: overview, vt
outputs and images). `<run>.log` is the runner's console log.

Hugging Face does not accept paths containing `/x00`, so two files were renamed for this upload:
`video_index/vi144_vtools_v03/traces/q0120/vt_out/x0044.png` and `x0080.png` are stored as `x_0044.png` and `x_0080.png`.
