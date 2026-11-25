# Pre-registration: Gemini 4 Argon confirmation runs

Written 2026-11-16 ~22:40 UTC, before any of these runs started. Not to be edited after launch; amendments go below
with a timestamp.

## Why
In the first study (8 models, first runs), Gemini 4 Argon was positive on all four evaluation sets, including VSTAT
YouTube numeric exact 62 vs 49 (McNemar p = 0.047). With eight models, one model being positive everywhere can happen
by chance. These runs test whether Argon's effect replicates on data not used before.

## Runs (Gemini CLI, model gemini-4-argon, same harness and settings as the first study; no time limit)
1. `vstat_ytnum_heldout393_native_argon_bare` and `vstat_ytnum_heldout393_native_argon_v5`: VSTAT YouTube numeric,
   frozen sample `scripts/evaluation/frozen_samples/vstat_youtube_numeric_heldout393.json` = every YouTube numeric
   question not used in any earlier run or sample, video on disk: 393 questions, 144 videos (63 never used before).
   sha256 of the index list (json.dumps of the sorted list): 4d66863c5e8fc8841a119b66ad6fbe89b48e682ede14e3dc79dc356783b6cdfa
2. `vi144_native_argon_bare_r2` and `vi144_native_argon_v5_r2`: Video-Index 1.1, all 144 questions, second run of both
   arms.

## Hypotheses and tests (fixed now)
- **H1 (primary):** On the 393 held-out questions, Perception-as-Text improves Argon's exact numeric accuracy.
  Test: exact two-sided McNemar on per-question exact correctness (score.py: last integer equals gold), alpha 0.05.
- **H1b (secondary, same data):** video-clustered sign-flip permutation test on per-question exact differences
  (questions sharing a video flip together), 100,000 permutations; and the same on MRA (official metric).
- **H2 (secondary):** On Video-Index 1.1, run 2 of Perception-as-Text beats run 2 of bare overall. Exact two-sided
  McNemar, alpha 0.05. Perception subset (33 questions) reported descriptively, no test.
- **Noise floor (descriptive):** questions that flip between run 1 and run 2 of each Video-Index arm.

## Scoring rules (same as the paper)
No time limit. First answered attempt per question; API failures retried (logged or silent); oversized requests over
the proxy limit count as no answer and are not rerun. VSTAT scored with harness/score.py.

## Commitments
- All four runs are reported whatever they show, in the paper or rebuttal or the next version.
- No further Argon runs on these questions before the analysis above is done.
- No harness change between now and the end of these runs.
