# Significance tests for the own-plan rebuttal runs: specification

Written 2026-12-07 (~18:30 UTC), after every arm finished and its accuracy tables were seen, and before any test was
computed. Run once; every result below is reported whatever it shows.

The own-plan reruns (2026-12-05 to 12-07) had no pre-registration of their own. The confirmatory tests are therefore the
ones already fixed in earlier pre-registrations, applied to the own-plan runs. Everything else follows the analysis
plan agreed on 2026-11-13 and is labeled secondary.

## Data
- The main 444: Video-Index v1.1 (144), VSTAT YouTube numeric (100), YouTube MCQ (100), self-recorded (100).
- Per question, the same scores as `docs/REBUTTAL_RESULTS_20261207.md` (scripts `now_tables.py` / `results_md.py`):
  first valid answer; unanswered and ruled-wrong questions score 0; VI Bare from the official leaderboard
  (DeepSeek: its official per-question file).
- Two scores per question: exact (MCQ letter; numeric exact integer) and MRA (MCQ = exact; numeric = official MRA).
- The DeepSeek-plan columns (Sol, Argon) are reference only: not tested.

## Confirmatory (fixed in earlier pre-registrations)
| ID | Source | Comparison | Test |
|---|---|---|---|
| C1 | `preregistration_rebuttal_20261125` H3 (as amended: four main sets) | Sol Text vs Overlay, pooled 444 | exact two-sided McNemar on exact correctness, alpha 0.05 |
| C2 | same file, "Argon's four main overlay sets with the same test as H3" (descriptive there) | Argon Text vs Overlay, pooled 444 | same |
| C3 | `preregistration_planagent_20261204` H | DeepSeek Text vs Video plan, pooled 444 | same |

Deviation stated with the results: those pre-registrations were written for arms that used DeepSeek's plans (C1, C2)
and for DeepSeek's text arm run earlier (C3). Here every arm uses the model's own plans.

## Secondary (analysis plan of 2026-11-13)
For each model, every arm against Bare, and every ablation arm against the model's main arm (Text for DeepSeek and Sol,
Overlay for Argon). That gives 4 + 3 = 7 comparisons per model, 21 in total. C1–C3 are repeated here with the secondary
statistics.
- Primary statistic: the mean paired difference in per-question score (MCQ exact, numeric MRA) over the pooled 444.
  - p-value: two-sided paired sign-flip permutation test, 100,000 permutations, seed 0.
  - 95% CI: paired bootstrap percentile, 10,000 resamples, seed 0.
- Also: exact two-sided McNemar on exact correctness over the pooled 444.
- Multiplicity: Holm correction over the 7 permutation p-values of each model; both raw and Holm p-values are reported.
- Per-set rows (VI, VI perception, YT numeric, YT MCQ, self-recorded, VSTAT pooled): the same statistics, descriptive
  only, no correction.

## Not tested
- Within-benchmark splits by difficulty or video length (exploratory, later, labeled as such).
- Video-clustered tests (several VI and VSTAT questions share a video). They were secondary in the held-out
  pre-registrations, but are not run here.
