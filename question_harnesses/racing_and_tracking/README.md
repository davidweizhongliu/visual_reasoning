# Racing and tracking (horse racing, carousel, neuro tracker)

## Questions in train-77

| Q | Task | Type | Question (abridged) | Coverage (one run, any arm) | Arms that covered it |
|---|---|---|---|---|---|
| 9 | carousel | numeric | How many times did the person pass an exit? Count only barred gates that have a red inverted-triangle sign on  | **not covered** | - |
| 10 | carousel | numeric | How many complete rounds did the person ride? | exact (bare) | bare, fixed, protocol_v1 |
| 11 | carousel | numeric | How many exits are there in the carousel? Count only barred gates that have a red inverted-triangle sign on th | within 1 (bare) | bare, expanding, fixed, protocol_v1 |
| 27 | horse_racing | numeric | What rank is rider #14 in at the end of the video? | **not covered** | - |
| 28 | horse_racing | numeric | What rank is rider #4 in at the end of the video? | exact (bare) | bare, expanding, fixed |
| 40 | neuro_tracker | mcq | Track the four balls highlighted at the very beginning. Among the balls numbered 1-8 shown at the end, which n | exact (bare) | bare, expanding, fixed |
| 41 | neuro_tracker | numeric | Track the balls highlighted at the very beginning. At the end, among those highlighted balls, which numbered b | exact (bare) | bare, expanding, fixed, protocol_v1 |
| 42 | neuro_tracker | numeric | Track the balls highlighted at the very beginning. At the end, among those highlighted balls, which numbered b | exact (bare) | bare, expanding, fixed, protocol_v1 |
| 43 | neuro_tracker | numeric | Track the balls highlighted at the very beginning. At the end, among those highlighted balls, which numbered b | exact (bare) | bare, fixed, protocol_v1 |
| 44 | neuro_tracker | numeric | Track the balls highlighted at the very beginning. At the end, among those highlighted balls, which numbered b | exact (bare) | bare, fixed |

## Assigned harness

Covered questions keep their arm. Horse racing Q27 and carousel Q9 are uncovered.

## Diagnoses and design notes

- Trace reviews of covered questions (they quote answers) are kept out of this readable folder, in scripts/evaluation/results/analysis/train77_trace_reviews.md.

- **Horse racing Q27 (rank of rider #14 at the end)** is a *subject at a later moment* question. The
  failures were an **identity switch at a crossing**: around 10-11 s the blue-silked rider #14 passes
  behind another blue rider (who wears a white cap); trackers and the agent then followed the wrong rider
  to the finish (found by the user). Tools built for this: `video_follow_sheet` (subject-centred magnified
  crops every frame; tracks **fork** at look-alikes and flag **crossings**), and the workflow
  `subject_at_end` family (`workflow_subject` records identifier and features; every fork/crossing needs a
  `workflow_identity_check`; the end state lists every rider ahead, so the rank is computed).
  Astra's horse-racing answer came from 11 whole frames without identifying the rider.
- **Carousel Q9 (exits passed)**: the agent excluded a gate whose crossing direction it could not
  resolve. This is a quick-events count where each pass must be decided from its own dense strip; an
  unresolvable event should be inspected at native frame rate, not dropped.
- **Neuro tracker** questions are covered by bare DeepSeek.

## Next steps

1. Run the workflow harness (`subject_at_end`) on Q27 and score the identity checks at the crossing.
2. Run the `quick_events` workflow on carousel Q9.
