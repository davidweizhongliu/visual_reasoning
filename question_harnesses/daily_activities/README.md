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

| Harness | Files | What it adds | Status |
|---|---|---|---|
| `eating_contest_v1` (Q19-21) | `tools/video_mcp_workflow_eating_contest_v1/`, `run_deepseek_workflow_eating_contest_v1.sh` | bouldering_v3 plus the person_events family: the agent marks each person; the tool follows them (RTMPose boxes, Apache-2.0) and shows each one's magnified timeline over the whole video (6 per second, every page required) and every native frame around any moment the agent picks; the agent records each event with the frame and cue that show it; counts per person and the order across people are computed from the record. No moment is proposed or filtered by the tool. | Q21: 2 of 2 right; Q19/Q20: 0 of 2 |
| `eating_contest_v2` (Q19-21) | `tools/video_mcp_workflow_eating_contest_v2/`, `run_deepseek_workflow_eating_contest_v2.sh` | eating_contest_v1 with person_events described for one or more people (items one person eats), for things that take seconds or longer each (quick_events is for brief actions), and each event recorded at the moment it is complete, citing a frame showing it complete | not yet run |

All covered by some arm (most by bare DeepSeek; cooking Q13 by protocol v1).

## Diagnoses and design notes

- Trace reviews of covered questions (they quote answers) are kept out of this readable folder, in scripts/evaluation/results/analysis/train77_trace_reviews.md.

- **Coffee Q12 (cups made by the end)** is only "within 2"; MRA gives it little credit. Astra's correct
  answer here came from a domain prior (a 10-second clip with no cups visible), not from the video - a
  reminder that a correct answer is not evidence of perception.
- Counting questions here are mostly countable from settled states (before/after) rather than quick
  events; `video_contact_sheet` and dense scans suffice.

## Next steps

Reproducibility runs; make the small-count near misses exact.
