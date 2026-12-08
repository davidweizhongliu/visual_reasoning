# Pre-registration: does text help more where the model's own vision fails?

Written 2026-12-07 and locked the same day on the authors' approval, before any number below was computed and before
the analysis script existed. Not to be edited; amendments go in a separate `.amendments.md` with a timestamp.

## What has already been seen
The accuracy tables of `docs/REBUTTAL_RESULTS_20261207.md` and the tests of `docs/REBUTTAL_SIGNIFICANCE_20261207.md`.
From them came an exploratory observation: Text minus Overlay (all 444 pooled) is +3.5 for DeepSeek, +0.9 for Sol and
-4.2 for Argon, which follows the models' Bare accuracy on Video-Index's perception subset (21.2, 36.4, 39.4) but not
their overall Bare accuracy. Three models cannot test this. No question-level split by Bare correctness has been
computed for any model.

## Hypothesis
**H:** Within each model, text outputs help more than overlays on the questions where the model's own vision fails.

Operationalised: among the questions where exactly one of Text and Overlay is right (discordant pairs), the share won by
Text is higher on questions the model got wrong in Bare than on questions it got right in Bare.

Counting only discordant pairs removes the room-for-change effect: Bare-wrong questions are harder, leaving more room
for any arm difference, which would otherwise exaggerate whichever arm is better overall.

## Data (fixed)
- Models: DeepSeek V4.1 Flash, GPT-6.1 Sol and Gemini 4 Argon. Arms: Bare, Text and Overlay, with own plans. These are
  the run folders in `scripts/analysis/common.py`, as reported in `docs/REBUTTAL_RESULTS_20261207.md`.
- Questions: the main 444 (VI 144, VSTAT YT numeric 100, YT MCQ 100, self-recorded 100).
- Correctness per question is exact and binary: the MCQ letter, or the numeric exact integer. The scoring rules are the
  same as in the results doc: first valid answer, the answer before a check turn where one ran, and unanswered or
  ruled-wrong questions count as wrong.
- Bare for VI is the same source as the tables: DeepSeek `bare1_correct`, Argon the official leaderboard result, Sol
  `vi144_native_gpt61sol_bare`.
- Group per question and model: **Bare-wrong** (Bare exact-incorrect) or **Bare-right**.

## Tests (fixed; each run once)
- **Primary:** pooled over the three models, stratified by model. The data are the 2x2 tables, one per model, of
  group (Bare-wrong / Bare-right) × discordant-pair winner (Text / Overlay).
  - Statistic: Cochran-Mantel-Haenszel.
  - p-value: two-sided exact conditional permutation test. Group labels are permuted within each model, over
    discordant pairs only, with 100,000 permutations and seed 0. Alpha 0.05.
  - **H is supported** if p < 0.05 and the common odds ratio says Text wins a larger share in Bare-wrong.
- **Per model (secondary):** the same 2x2 table for each model, tested with Fisher's exact test (two-sided), with Holm
  correction over the three models. Reported for every model, with the Text share in each group and its counts.
- **Direction check (secondary):** whether the Text share is higher in Bare-wrong in each of the three models.
  - Of the three, Argon is the informative case. Its overlay advantage overall means the room-for-change effect, if
    any remains, works against H there.
- **Descriptive only:**
  - The same split within VSTAT alone (perception and measurement tasks on short clips).
  - The same split within VI alone.
  - The same split using MRA for numeric questions instead of exact match.
  - The full 2x2x3 counts.

## What would count against H
- The primary test is not significant.
- Or the Text share is not higher in Bare-wrong in Argon.

Either outcome is reported as it comes out. In that case, the paper describes the model-dependence of Text vs Overlay
without attributing it to vision strength.

## Limits stated in advance
- Bare-wrong is a proxy for "vision fails". A Bare error can also come from reasoning, from reading the question
  wrong, or from timing out. This proxy is fixed now, and no other definition will be tried for the primary test.
- The Text and Overlay runs of each model ran on different dates, and for Sol and Argon through different routes.
  Those conditions are the same for both groups within a model, so they do not bias the comparison between groups.
- The script is written after this file is locked: `scripts/analysis/vision_split.py`, seeded, added to
  `scripts/reproduce_tables.sh`.
