# Results

First run of each arm unless noted. Scores come from each run folder's `predictions.jsonl` (runner's count; VSTAT
numeric = official VSTAT mean relative accuracy, MRA). Traces of every finished run are on Hugging Face
(`dl3533/vt-harness-runs`); the local folders keep `predictions.jsonl`, `run.json` and the `.log`.

## DeepSeek V4.1 Flash (dsh)

| Benchmark | v5 | Bare | Overlay ablation |
|---|---|---|---|
| Video-Index 1.1 (144 MCQ) | 38/144 (26.4%) | 33/144 (22.9%) | 31/144 (21.5%) |
| VSTAT YouTube FRQ (100, numeric) | 51.7% MRA (40 exact) | 43.7% MRA (30 exact) | |
| VSTAT MCQ-50 | 38/50 (76.0%) | 33/50 (66.0%) | |
| VSTAT self-recorded, all 100: MCQ (71) / numeric (29, MRA) | 55 / 48.6% | 53 / 46.6% | |
| VSTAT YouTube MCQ-100 (the 14 YouTube MCQs of MCQ-50 + 86 more) | 73/100 (73.0%) | 69/100 (69.0%) | |
| HSS-44 (open-ended, rubric pass, development set) | 16/44 (36.4%) | 11/44 (25.0%) | |

Video-Index context (checked with the Video-Index author, 2026-11-15): **chance = 35.7/144** (sum of 1/options), so
DeepSeek bare (33 and 34 in two runs) is below chance and v5 (38) 2.3 above it. The two bare runs disagree on 23
questions, so run-to-run noise has SD about sqrt(23) = 4.8 questions; v5's +4.5 over the bare mean is about 1 SD.
AoTBench (9 questions, all two-way, chance 4.5): every run scores 1/9 - a systematic flip, not a tie. Do not report
"fixes" bucketed from the same noisy bare runs (a fresh bare run would show ~6-7 "fixes" too); report the paired
comparison against each bare run instead. (Group A holds 6 of the 12 v5-only-vs-both-bare questions: q10, q68, q80,
q94, q125, q129 in our 144 numbering = q10, q68, q84, q98, q130, q134 in the original 150.)

| Run | Folder (`runs/`) | Notes |
|---|---|---|
| Video-Index v5 | `vi144_vtools_v05` | commit 992bba5 |
| Video-Index bare | none (operator's runs) | per question in `~/.secrets/reviews/vidx_bare_deepseek_per_question.csv`; run 1 = 33, run 2 = 34 on our 144 |
| Video-Index overlay ablation | `vi144_vtools_v05ovl_01` | worktree `/mnt/video/vr_ablation`, branch `ablation-observation` |
| VSTAT FRQ v5 / bare | `vstat_ytnum100_vtools_v05_01` / `vstat_ytnum100_bare_01` | |
| VSTAT MCQ-50 v5 / bare | `vstat50_vtools_v05_01` / `vstat50_bare_01` | |
| VSTAT self-recorded, all 100 (71 MCQ + 29 numeric) v5 / bare | `vstat_selfrec100_vtools_v05_01` / `vstat_selfrec100_bare_01` | done 2026-11-13, 0 errors; VSTAT overall 69.1% (v5); 7 MCQs overlap MCQ-50, count once in pools |
| Video-Index tool-menu ablation (Claim A: flat model commands) | `vi144_vtools_v05models_01` | 30/144 (v5 38, overlays 31, bare 33); group A 9/25 (v5 12, overlays 7, bare 7); worktree `/mnt/video/vr_ablation_tools` |
| VSTAT YouTube numeric ablations, sealed (Claims A and B) | `vstat_ytnum100_v05models_01` / `vstat_ytnum100_v05ovl_01` | finished 2026-11-14, 0 errors, first runs: MRA v5 51.7% (40 exact), flat model tools 49.0% (33), overlays 44.6% (32), bare 43.7% (30) |
| VSTAT YouTube MCQ-100 v5 / bare | `vstat_yt100_vtools_v05_01` / `vstat_yt100_bare_01` | merge of the 14 and `vstat_yt86_*_01` (86 alone: 65/86 both arms); 1 errored question each |
| HSS-44 v5 | `hss44_vtools_05` (+ `hss44_vtools_05_q181`, rerun of the errored q181) | graded by hand in session; no per-question grade file |
| HSS-44 bare | `hss44_bare_01` | grades in `predictions_hss_graded.jsonl`, summary in `predictions_hss_summary.txt` |

Significance tests (paired, per benchmark and pooled) are run once, when all runs are in.

### Diagnostic (added 2026-11-13, after seeing results): self-recorded page turns, size vs direction

Error analysis only; the official VSTAT score stays the result (see the analysis plan). Reported for both arms. The
VSTAT formula gives 0 to a correct count with the wrong sign (+2 vs -2), so it mixes two abilities. Split on the 10
page-turn questions ("book"), DeepSeek, first run of each arm:

| Page turns (10) | v5 | Bare |
|---|---|---|
| Official score (VSTAT mean relative accuracy) | 10.0% | 3.0% |
| Size of the count only (same formula on absolute values) | 40.0% | 3.0% |
| Exact size | 4/10 | 0/10 |
| Right direction (9 with non-zero gold) | 4/9 | 5/9 |

v5 gets the size of the net count right far more often (bare counts every flip); direction from the reader's side is
near chance for both. q243: v5's first answer (+7) was right; the check turn flipped it to -7 by re-arguing the
viewpoint. The question wording is not ambiguous (sign = page number increased or decreased); the hard part is
inferring the book's orientation relative to the camera.


## Video-Index 1.1 with the leaderboard's native CLIs (Kaggle model proxy, max effort)

Code: worktree `/mnt/video/vr_native`, branch `native-cli` (`harness/native.py`). v5 = the leaderboard protocol plus vt, the prepared overview and the check turn. Leaderboard bare scores are from its `scores.csv`.

| Model | CLI | Leaderboard bare | Our v5 | Folder |
|---|---|---|---|---|
| GPT-6 Luna | Codex 0.154.0 | (not on the leaderboard) | running | `vi144_native_gpt6luna_v5` |
| Gemini 4 Argon | Gemini CLI 0.57.0 | 59/144 (41.0%) | running | `vi144_native_argon_v5` |
| Claude Haiku 5.5 | Claude Code 2.1.300 | 40/144 (27.8%) | queued | `vi144_native_haiku55_v5` |
| Gemini 3.8 Flash | Gemini CLI 0.64.0 | 54/144 (37.5%) | queued | `vi144_native_gem38flash_v5` |
| GPT-6.1 Terra | Codex 0.154.0 | (not on the leaderboard) | queued | `vi144_native_gpt61terra_v5` |
| GPT-6.1 Sol | Codex 0.154.0 | (not on the leaderboard) | queued | `vi144_native_gpt61sol_v5` |
| Claude Sonnet 5.5 | Claude Code 2.1.300 | 53/144 (36.8%) | queued | `vi144_native_sonnet55_v5` |
| Claude Opus 5.5 | Claude Code 2.1.300 | 69/144 (47.9%) | queued | `vi144_native_opus55_v5` |

v5 only (no bare runs of our own); 2 runs x 8 agents at a time.

Caveats: the leaderboard's 144 questions are those the top three agents (Opus 5.5, Argon, GPT-6 Astra) did not all
solve, so their bare scores are biased low by construction. The leaderboard's Codex instructions file is not
published; our Codex runs use its Claude system prompt adapted to Codex. GPT-6.1 Sol/Terra and GPT-6 Luna have no
leaderboard bare score, so their v5 runs have no bare baseline.
