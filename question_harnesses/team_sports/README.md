# Team sports (basketball, volleyball, soccer, hockey)

## Questions in train-77

| Q | Task | Type | Question (abridged) | Coverage (one run, any arm) | Arms that covered it |
|---|---|---|---|---|---|
| 1 | basketball | numeric | What's the number of **different** players that make a shot attempt in the video? Only consider events on the  | exact (bare) | bare, expanding, fixed, protocol_v1 |
| 2 | basketball | numeric | What's the number of **different** players that attempt a pass in the video? Excluding the ball checking. Only | within 1 (protocol_v1) | fixed, protocol_v1 |
| 3 | basketball | numeric | What's the number of **different** players that get possession of the ball in the video? Excluding the ball ch | **not covered** | - |
| 24 | hockey | numeric | How many own goals were committed in total across all games? | exact (bare) | bare, expanding, fixed, protocol_v1 |
| 25 | hockey | mcq | What is the final score (red-blue)? | exact (bare) | bare, fixed |
| 26 | hockey | mcq | Which game had the longest duration? | exact (bare) | bare, expanding, fixed |
| 51 | soccer | numeric | How many goals are scored in the video? | within 2 (bare) | bare |
| 73 | volleyball | numeric | How many times is the ball hit in total? | **not covered** | - |
| 74 | volleyball | numeric | How many different players on the red team touch the ball | within 1 (fixed) | bare, fixed |
| 75 | volleyball | numeric | How many different players on the red team do not touch the ball? | within 1 (bare) | bare, fixed |
| 76 | volleyball | mcq | What is the chronological sequence of the teams making contact with the ball? The clip may start mid-rally; th | exact (bare) | bare, fixed |

## Assigned harness

Covered questions keep the arm that covered them (mostly bare or fixed). No dedicated harness yet.

## Diagnoses and design notes

- Trace reviews of covered questions (they quote answers) are kept out of this readable folder, in scripts/evaluation/results/analysis/train77_trace_reviews.md.

- **Basketball Q3 (distinct players who get possession)** is a *distinct entities* question: list every
  possession with a magnified view of the holder, then group occurrences by appearance. Failures so far were
  merging look-alike team-mates and missing short possessions. The workflow harness has a
  `distinct_entities` family (`workflow_occurrences` + `workflow_groups`) that enforces one row per
  occurrence and one group per entity; not yet tried on Q3.
- **Volleyball Q73/Q74 and soccer Q51** are small counts: within +-2 counts as covered, but MRA gives
  little or no credit for being one or two off on counts of 2-4. These need exact answers.
- **Touch and possession attribution** looks like the tennis problem: a ball track would give contact
  times and the nearest player. The WASB-SBDT model zoo (MIT) also has soccer, basketball and volleyball
  checkpoints; `workflow_ball_hits` was built for tennis and would need the matching checkpoint and
  team-colour identity (torso colour, as in tennis).

## Next steps

1. Run the `distinct_entities` workflow on basketball Q3.
2. Reproducibility runs (2 of 3) for the thin covered questions, especially the small counts.
3. If attribution errors dominate, adapt the ball-hit tool with the sport's WASB checkpoint.
