# The consistency check turn

What the check turn is, what it records, what it changed, and why the rebuttal's overlay runs skip it. The
pre-registration amendment that made the change is
[preregistration_rebuttal_20261125](preregistration/preregistration_rebuttal_20261125.amendments.md) (amendment 2).

## What it does

In the Perception-as-Text arm, after the agent gives its answer, the runner resumes the agent's own session once more
and asks it to keep or revise the answer (step 4 in [DESIGN.md](DESIGN.md)). The turn's prompt contains:

- a **digest of every `vt` measurement** the agent received in the session (`run_eval.measurement_digest`), or
  "(no vt measurements were run)";
- the **prepared overview images it never opened** (`run_eval.unopened_evidence`), listed so it can look at them;
- the same answer-format instruction as the first turn.

The turn runs only when the first turn produced an answer, the session can be resumed, and the session did not time
out. The baseline arm never has it.

| Runner | Where | Switch |
|---|---|---|
| dsh (DeepSeek) | `harness/run_eval.py` (`RECONCILE`, `measurement_digest`, `unopened_evidence`) | on with `--reconcile` |
| Gemini CLI, Codex | `harness/native.py` (reuses run_eval's functions) | on with `--v5`; off with `--v5 --no-check` |

`--no-check` was added on 2026-11-25 (branch `native-overlay`, commit 316dce7); nothing else in the run changes.
`scripts/runs/_native_ovl.sh` passes it when `NO_CHECK=1`.

## What it records

Per question, in `runs/<name>/predictions.jsonl`:

| Field | Meaning |
|---|---|
| `prediction` | the scored answer: after the check turn if it gave one, else the first answer |
| `first_answer` | the answer before the check turn |
| `reconciled` | `true` the check gave an answer, `false` it ran and gave none, `null` it did not run |
| `correct` | correctness of `prediction` (the final answer) |

The turn's prompt and output are in `traces/qNNNN/reconcile_prompt.txt` and `stdout_reconcile.jsonl` (Codex: also the
`rollout_*.jsonl` of the resumed session). `run.json` records `no_check`.

## What it changed

Over all 3,552 Perception-as-Text sessions in the paper (eight models, four sets;
`scripts/analysis/check_and_split.py`, removed on 2026-12-07 with the runs it read; it is on branch `clean`):

| Sessions | Answer changed | Wrong to right | Right to wrong | Wrong to wrong |
|---|---|---|---|---|
| all | 54 (1.5%) | 17 | 20 | 17 |
| agent ran `vt` | 40 of 1,267 (3.2%) | 13 | 14 | 13 |
| agent did not | 14 of 2,285 (0.6%) | 4 | 6 | 4 |

Net effect: 3 fewer correct answers; exact McNemar p = 0.74. Per model, for the three models in the rebuttal: DeepSeek
changed 17 of 444 answers (5 wrong to right, 5 right to wrong), Argon 2 (1 / 0), Sol 9 (3 / 4). Averaged over the eight
models, scoring the first answer instead of the final one moves no set by more than 0.4 points.

It costs about half of the Perception-as-Text arm's extra tokens: the resumed session re-reads the whole context
(44-47% of the arm's cost in the Argon and Sol runs, at $2 / $0.10 / $10 per million uncached input / cached input /
output tokens).

## The decision (2026-11-25)

The check turn does not change accuracy and costs half the budget, so the remaining overlay runs (Argon held-out,
Sol's four sets) run with `--no-check`. To keep the comparison fair, **every text-vs-overlay comparison uses the answer
before the check turn for both arms**: the text arm's `first_answer` and the overlay arm's only answer. The older
overlay runs that did have a check turn (DeepSeek's and Argon's main-set overlays) are also scored on their
`first_answer`. Neither arm then has a check turn. The paper's own tables (text vs. baseline) are unchanged: they score
the final answer, as submitted.

## Scoring pitfalls

1. **Re-score multiple choice from the answer's letter.** `correct` belongs to `prediction`, the final answer.
   Replacing `prediction` with `first_answer` and keeping `correct` silently mixes the two. This bug put Sol's YouTube
   MC text arm at 85 instead of 87, and Argon's pooled VSTAT at 71.3 / 75.7 instead of 71.0 / 75.3, in an early draft
   of the slides. Numeric questions are safe as long as they are re-scored with `harness/score.py`.
2. **Apply the same rule to both arms.** A run without a check turn has `first_answer == prediction`, so applying
   `first_answer` everywhere is safe and is what `scripts/analysis/overlays_rebuttal.py` does. It also checks that
   letter scoring reproduces the stored `correct` on every final multiple-choice answer before using it.
3. A session can end with no first answer (37 of the paper's 3,552 sessions). `check_and_split.py` counts those as
   wrong on the first answer. None of the DeepSeek, Argon or Sol runs used in the overlay comparison has such a
   session with a final answer, so `overlays_rebuttal.py`'s fallback to `prediction` never applies there.
