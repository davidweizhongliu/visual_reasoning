# Screens and puzzles (keyboard, numberpad, memory card, morse, sokoban, guess who)

## Questions in train-77

| Q | Task | Type | Question (abridged) | Coverage (one run, any arm) | Arms that covered it |
|---|---|---|---|---|---|
| 29 | keyboard | mcq | What word was typed on the keyboard? | exact (bare) | bare, expanding, fixed |
| 38 | memory_card | mcq | Rules: This is a memory card game. Use the panel numbers shown on screen. Based on the panels revealed earlier | exact (bare) | bare, expanding, fixed |
| 39 | morse | mcq | What text message is encoded by the Morse light flashes? Use this Morse mapping: A=.-, B=-..., C=-.-., D=-..,  | exact (bare) | bare, expanding, fixed |
| 45 | numberpad | mcq | Which two numbers on the number pad were not pressed? Answer with two numbers separated by a comma. | exact (bare) | bare, fixed |
| 52 | sokoban | numeric | How many total box pushes occur during this clip? | exact (bare) | bare, fixed, protocol_v1 |
| 53 | sokoban | numeric | At the first frame of the clip, index the six boxes by reading each row from left to right, then moving from t | exact (bare) | bare, fixed, protocol_v1 |
| 54 | sokoban | numeric | At the first frame of the clip, index the six boxes by reading each row from left to right, then moving from t | exact (bare) | bare, fixed, protocol_v1 |
| 55 | sokoban | mcq | At the first frame of the clip, index the six boxes by reading each row from left to right, then moving from t | exact (bare) | bare, fixed |
| 56 | sokoban | mcq | At the first frame of the clip, index the six boxes by reading each row from left to right, then moving from t | exact (bare) | bare, fixed |
| 77 | guess_who_make_it | mcq | Which candidate makes the ball into the bin? Options: A = sixth candidate from the left; B = leftmost candidat | exact (bare) | bare, fixed |

## Assigned harness

All covered, mostly by bare DeepSeek; these are largely reading and state-tracking tasks on clear, large
content, where the base model's own frame inspection is enough.

## Notes

Keep bare as the assigned arm; check reproducibility (2 of 3).

## Trace reviews

## Harnesses

| Harness | Files | What it adds | Status |
|---|---|---|---|
| `trace_back_v1` (Q77) | `tools/video_mcp_workflow_trace_back_v1/`, `run_deepseek_workflow_trace_back_v1.sh` | eating_contest_v2 plus the trace_back family: the agent marks the object at the asked moment, follows it BACKWARD with video_follow_sheet, must check identity at every crossing, fork and low-confidence tile between the origin and the target (re-seeding a follow that switched to a look-alike), and names the source from a full-frame view with the followed position circled (workflow_origin_view); the answer is the named source (an MCQ letter must be tied to it) | not yet run |

Trace reviews of covered questions (they quote answers) are in scripts/evaluation/results/analysis/train77_trace_reviews.md, outside this readable folder.
