# Rebuttal results (2026-11-25)

Results of the runs pre-registered on 2026-11-25
([pre-registration](preregistration/preregistration_rebuttal_20261125.locked.md),
[amendments 1-5](preregistration/preregistration_rebuttal_20261125.amendments.md)). Reviewers may ask whether
measurements as text beat measurements drawn on images beyond DeepSeek, and whether the held-out gain replicates. All
numbers are reproduced by `scripts/analysis/overlays_rebuttal.py` (overlays) and `scripts/analysis/tool_use.py`
(`vt` split). How the check turn is handled is in [CHECK_TURN.md](CHECK_TURN.md).

## What ran

| Run | Model | Questions | Status |
|---|---|---|---|
| `vstat_ytnum_heldout393_native_argon_ovl` | Gemini 4 Argon, overlays | 393 held-out | 392 scored; q819 pending (API key expired) |
| `vi144_native_gpt61sol_ovl`, `vstat_{ytnum100,yt100,selfrec100}_native_gpt61sol_ovl` | GPT-6.1 Sol, overlays | 444 | complete, 0 unanswered |
| `vstat_ytnum_heldout393_native_gpt61sol_{bare,v5}` | GPT-6.1 Sol, baseline / text | 393 held-out | stopped for budget at 88 / 15 (amendment 1); H1 not tested, no comparison drawn |

- Overlay runs skip the consistency check (`--no-check`, amendment 2). Every text-vs-overlay comparison uses both
  arms' answers before the check turn; multiple choice is re-scored from that answer's letter.
- Sol's overlay runs went through OpenRouter (`openai/gpt-6.1-sol`, same Codex version, settings and effort;
  amendment 4) on a 2-GPU machine (6 `vt` servers, 36 agents), at about $126. Its text and baseline runs are the
  paper's, through the Kaggle proxy on 2026-11-15. q854 and q28 failed once (Codex exit 1, no answer) and were rerun.
- The DeepSeek and Argon main-set overlay runs are the earlier ones (DeepSeek: paper Table 5; Argon: 2026-11-19/20),
  re-scored on first answers.

## Pre-registered tests

| Test | Data | Text vs. overlays (questions only one arm got right) | Exact McNemar p |
|---|---|---|---|
| **H2** | Argon, 392 held-out questions, exact match | 63 vs 41 | **0.039** |
| **H3** | Sol, four main sets pooled (444) | 24 vs 20 | 0.65 |

- **H2 holds.** Argon on the held-out questions: no tools 42.6, overlays 45.9, text 51.5 (exact match). The text
  arm answered q819 correctly, so when q819 is rerun p stays at 0.039 or falls to 0.031. q254, q1395, q1446 were over
  the proxy's size limit in the overlay arm and count as unanswered, per the scoring rules.
- **H3 does not hold.** For Sol, text and overlays are indistinguishable over the four sets.
- Same test, descriptive: Argon 62 vs 40 (p = 0.037), DeepSeek 61 vs 46 (p = 0.18).

## Main sets, per model

Accuracy in %: no tools / overlays / text. Exact match for numeric questions; MRA in brackets.

| Set | DeepSeek-V4.1-Flash | Gemini 4 Argon | GPT-6.1 Sol |
|---|---|---|---|
| Video-Index 1.1 (144) | 22.9 / 23.6 / **25.7** | 41.0 / 42.4 / **48.6** | 41.0 / 37.5 / **42.4** |
| Video-Index perception (33) | 21.2 / 27.3 / **36.4** | 39.4 / 39.4 / 39.4 | 36.4 / 36.4 / **54.5** |
| VSTAT YouTube numeric (100) | 30 / 33 / **40** [43.7 / 44.8 / 50.3] | 49 / 59 / **62** [62.3 / 70.1 / 73.3] | 73 / **77** / 70 [84.7 / 86.5 / 80.4] |
| VSTAT YouTube MC (100) | 69 / 72 / 72 | 73 / 73 / **79** | 84 / 86 / **87** |
| VSTAT self-recorded (100) | 63 / 62 / **67** [66.5 / 64.1 / 71.2] | 78 / 81 / **85** [80.2 / 82.2 / 86.2] | 89 / 94 / **97** [91.0 / 96.3 / 97.8] |
| VSTAT pooled (300) | 54.0 / 55.7 / **59.7** | 66.7 / 71.0 / **75.3** | 82.0 / **85.7** / 84.7 |
| All four sets (444) | 43.9 / 45.3 / **48.6** | 58.3 / 61.7 / **66.7** | 68.7 / 70.0 / **70.9** |

- Text is at or above overlays on every set for DeepSeek and Argon.
- For Sol, text leads on Video-Index (13 vs 6), on its perception questions (6 vs 0, the largest gain in the table)
  and on YouTube MC and self-recorded; overlays lead on YouTube numeric (11 vs 4), which alone flips Sol's pooled VSTAT.
- Overlays vs. no tools, four sets pooled, is not significant for any model (DeepSeek 53 vs 47, Argon 66 vs 51,
  Sol 37 vs 31).

## Why Sol behaves differently: it rarely calls `vt`

Share of questions where the agent ran at least one `vt` command (Perception-as-Text arm):

| Model | Video-Index | YT numeric | YT MC | Self-rec. |
|---|---|---|---|---|
| DeepSeek | 92% | 95% | 81% | 77% |
| Argon | 61% | 51% | 44% | 19% |
| Sol | 15% | 10% | 2% | 0% |

Sol reads the overview, then writes its own OpenCV (99 of 100 YouTube numeric questions) and views about 40 images
per question. On YouTube numeric its losses against its own baseline are off-by-one counts on questions that hinge on a
definition rather than on detection: "different players on the white team" (it counted the libero), Lego "pieces
connected", bouldering "touches". Its text and overlay arms also ran ten days apart through different providers,
and there is no repeat run to measure Sol's run-to-run variation. We read Sol's YouTube numeric gap as variation on
hard counting questions, not as evidence about text vs. overlays.

Gains concentrate where agents call `vt` (Perception-as-Text vs. the Table 1 baselines, final answers, exact match):

| | Used `vt` | No `vt` |
|---|---|---|
| All eight models (paper Table 4, corrected) | 50.2 → 53.9 (+3.7), 180 / 133, p = 0.009 | 65.5 → 65.6 (+0.1), 188 / 185, p = 0.92 |
| DeepSeek + Argon + Sol | 42.8 → 50.9 (+8.1), 106 / 56, p < 0.001 | 69.3 → 71.9 (+2.5), 68 / 50, p = 0.12 |
| DeepSeek | 39.9 → 45.9 (+6.0), 57 / 34 | 70.7 → 67.2 (−3.4), 2 / 4 |
| Argon | 50.5 → 62.9 (+12.4), 41 / 16 | 64.9 → 70.2 (+5.4), 37 / 24 |
| Sol | 30.3 → 36.4 (+6.1), 8 / 6 | 71.8 → 73.5 (+1.7), 29 / 22 |

The split is observational: agents call `vt` on harder questions (lower baselines), so it shows where gains happen,
not that `vt` causes them.

## Corrections made along the way

- The slide chart's VSTAT bars for Argon (71.3 / 75.7) and Sol's text bar (84.0) used the stored post-check
  correctness for multiple choice; re-scored from the pre-check letter they are 71.0 / 75.3 and 84.7
  ([CHECK_TURN.md](CHECK_TURN.md), pitfall 1).
- `tool_use.py`'s docstring gave the corrected Table 4 "no vt" row as 65.5 → 65.7 (190 / 185); the script's own
  output is 65.5 → 65.6 (188 / 185).
- The credential scan (`runs/_hf_scan_stage.py`, not in the repository) flagged `sk-` inside Codex's encrypted
  reasoning blobs; the pattern now requires a non-key character before the prefix and matches OpenRouter-format keys.

## Where things are

- Runs: Hugging Face dataset `dl3533/vt-harness-runs` (private), under `vstat/` and `video_index_native/`.
- Harness changes (`--no-check`, `VT_SCREEN_MODEL`, `VT_SERVERS_PER_GPU`, `NATIVE_CODEX_ROUTE=openrouter`): branch
  `native-overlay` (316dce7, fedfd89, 9f9b547).
- Still open: Argon held-out q819 needs a new Kaggle or Google key (Gemini CLI cannot use OpenRouter).
