# Question harnesses: one reproducible harness per VSTAT question class

## Objective

Show that very high accuracy on VideoQA is reachable with a weak open model (DeepSeek-flash) plus our
tooling, by getting **every question of the train-77 subset of VSTAT** (`datasets/fable_test_data`) right
**reproducibly**, using a harness assigned to that question or to its class of questions.

- **One harness per question (or class) for now.** Each question is assigned the configuration that solves
  it: bare DeepSeek, a protocol prompt, the fixed tool harness, the expanding harness, or a specialised
  workflow variant (e.g. the tennis harness). Routing a question to its harness automatically, and merging
  the variants into one harness, are deliberately postponed until every question is covered.
- **Covered** means the assigned configuration answers correctly (exact, or within +-2 for counts) in at
  least 2 of 3 runs, with a clean trace.
- **Overfitting is accepted, leakage is not.** A harness may encode a general method for its kind of task
  (e.g. measure tennis hits from a ball track; count only the named player's actions; serves are not
  returns). It must never contain a question's answer, gold-derived rules, video-specific timestamps, or
  anything read from the answer key. Hand-made labels used to diagnose failures stay outside the
  repository and never reach a harness, prompt or tool. No grading signal feeds any stage.
- **Clean traces.** No network during answering, no dataset or answer-file reads, no reasoning about
  benchmarks or answer keys. Traces are audited (`scripts/evaluation/audit_traces.py`); a correct answer
  with a failing trace does not count.
- **Models need a permitting licence** (e.g. MIT, Apache-2.0); "viewing only" or unlicensed releases are
  not used even if public.
- **Freeze what works.** When a configuration covers a question, it is copied into itxs own frozen variant
  (tool folder, prompt, evaluator, launcher, file hashes, passing run tags) and never edited again; further
  development happens in a new variant.

## Current state (2026-10-31)

- Coverage map (one run of any arm counts): `scripts/evaluation/results/analysis/train77_coverage.md` -
  67/77 within +-2 at the time it was written; the best-of-arms MRA summaries are in
  `scripts/evaluation/results/analysis/train77_best_of_arms/`. Reproducibility (2 of 3) is still to be
  checked for most questions.
- Uncovered when the map was written: basketball Q3, book Q5, carousel Q9, cube Q14, horse racing Q27,
  lego Q31, tennis Q62 and Q63, tilt box Q71 and volleyball Q73 (Q71/Q73 since reached by a protocol arm).
  Tennis Q62/Q63 are now covered by the dedicated `tennis_v3` workflow harness (2 of 2 runs exact; see
  `racket_sports/`).
- Official grading: `scripts/evaluation/grading/grade_lmms_eval.py` (MCQ last letter; numeric Mean Relative
  Accuracy). MRA scores small-count near misses poorly, so "within +-2" coverage overstates MRA.

## The arms (configurations a question can be assigned)

| Arm | What it is | Launcher |
|---|---|---|
| Bare | DeepSeek in its own shell, integrity text only | `scripts/evaluation/run_deepseek_bare_sample.sh` |
| Protocol v1-v5 | bare or fixed tools plus a procedure prompt (`inference/sheet_protocol*.txt`) | `run_deepseek_protocol_bare.sh`, `run_deepseek_fixed_sample.sh --protocol-file` |
| Fixed | our video tools (`tools/video_mcp_v2`, via `tools/video_mcp_expanded`), empty model handoff | `run_deepseek_fixed_sample.sh` |
| Expanding | research -> model download -> model inference -> answering | `run_deepseek_full_sample.sh` |
| Workflow | fixed tools plus required, recorded `workflow_*` steps and an answer computed from them (`tools/video_mcp_workflow`) | `run_deepseek_workflow_sample.sh` |
| Frozen variants | exact copies of a workflow configuration that covered a question | `run_deepseek_workflow_<variant>.sh` |

## Layout of this folder

One folder per domain of VSTAT tasks. Each README lists the train-77 questions of that domain with their
coverage status (no gold answers - this repository is reachable from an agent's shell), the harness
assigned or being built, design choices, and the development history.

| Folder | VSTAT tasks |
|---|---|
| `racket_sports/` | tennis, table_tennis |
| `team_sports/` | basketball, volleyball, soccer, hockey |
| `racing_and_tracking/` | horse_racing, carousel, neuro_tracker |
| `object_manipulation/` | book, cube, lego, block_counting, matryoshka, cup_stacking_*, tighten_untighten, tilt_box, tilt_v2, shell_game, shell_game_rotate, shuffle_puzzle, dice, funnel_ball |
| `daily_activities/` | coffee, make_coffee, latte_art, cooking, eating_contest, order_packing, packing_order_chopsticks, graffiti |
| `body_actions/` | boxing, bouldering |
| `screens_and_puzzles/` | keyboard, numberpad, memory_card, morse, sokoban, guess_who_make_it |

## General lessons so far (apply across domains)

1. **Perception of small, fast actions is the bottleneck,** not reasoning or protocol. Each protocol rule
   fixed the error it targeted, but run-to-run noise stayed until a *measurement* replaced the judgement
   (the tennis ball track).
2. **Make the agent record observations, and let tools compute.** Asking it to mirror left/right in its
   head, or to type an answer, invites errors; recording "facing toward camera" + "image side" and having
   the tool convert, and computing the answer from recorded verdicts, removed whole error classes.
3. **Close escape routes.** Agents switched to a looser workflow family, skipped optional measurements, or
   guessed parameters (a net position); each needed an explicit rule or an automatic measurement.
4. **Check per-event correctness, not just the answer.** Ratio answers hide wrong event lists; score the
   event lists (diagnostically) to know whether a change really helps.
5. **Question wording biases perception.** "Count backhands" found backhands that "count forehands" did
   not; question-blind labelling (label every event first, answer second) removes that pull.
