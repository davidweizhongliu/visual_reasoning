# Daily activities (coffee, cooking, eating contest, packing, graffiti)

## Questions in train-77

| Q | Task | Type | Question (abridged) | Coverage (one run, any arm) | Arms that covered it |
|---|---|---|---|---|---|
| 12 | coffee | numeric | How many cups of espresso are made or being made by the end of video? | within 2 (bare) | bare, expanding, fixed, protocol_v1 |
| 13 | cooking | numeric | How many cuts does he make to the shallots? | within 1 (protocol_v1) | protocol_v1 |
| 19 | eating_contest | numeric | How many burgers did the person on the left eat? | within 1 (bare) | bare, expanding, protocol_v1 |
| 20 | eating_contest | numeric | How many burgers did the person on the right eat? | exact (bare) | bare, fixed |
| 21 | eating_contest | mcq | From the viewer's perspective, what was the order in which the contestants finished eating their burgers? | exact (bare) | bare, fixed |
| 23 | graffiti | mcq | What's the word being drawn? | exact (bare) | bare, fixed |
| 30 | latte_art | mcq | Which cup of latte art takes the longest time to make?, | exact (bare) | bare, expanding, fixed |
| 33 | make_coffee | numeric | There is first a water-pouring phase and then a separate espresso-pouring phase. A cup counts as successful on | exact (bare) | bare, expanding, fixed, protocol_v1 |
| 46 | order_packing | numeric | Based on the number of cookies needed per box, how many cookies are required to pack 6 boxes in total? | exact (protocol_v1) | fixed, protocol_v1 |
| 47 | packing_order_chopsticks | numeric | In the video, papers and chopsticks are being distributed into cups so that each cup has the same amount. How  | exact (bare) | bare, fixed, protocol_v1 |

## Assigned harness

All covered by some arm (most by bare DeepSeek; cooking Q13 by protocol v1).

## Diagnoses and design notes

- **Coffee Q12 (cups made by the end)** is only "within 2"; MRA gives it little credit. Astra's correct
  answer here came from a domain prior (a 10-second clip with no cups visible), not from the video - a
  reminder that a correct answer is not evidence of perception.
- Counting questions here are mostly countable from settled states (before/after) rather than quick
  events; `video_contact_sheet` and dense scans suffice.

## Next steps

Reproducibility runs; make the small-count near misses exact.
