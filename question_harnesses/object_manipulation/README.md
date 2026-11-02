# Object manipulation (book, cube, lego, stacking, shell games, tilting, ...)

## Questions in train-77

| Q | Task | Type | Question (abridged) | Coverage (one run, any arm) | Arms that covered it |
|---|---|---|---|---|---|
| 4 | block_counting | numeric | The video first shows an initial central block structure. Then the camera keeps moving while a robot hand make | exact (expanding) | bare, expanding, fixed, protocol_v1 |
| 5 | book | numeric | From the reader's perspective, how many pages were turned? Answer with a positive number if the page number in | **not covered** | - |
| 14 | cube | numeric | How many steps did the person do to solve the cube? | **not covered** | - |
| 15 | cup_stacking_1st | mcq | What animal is drawn on the cup that is 1st from the bottom? | exact (expanding) | expanding, fixed |
| 16 | cup_stacking_6th | mcq | What animal is drawn on the cup that is 6th from the bottom? | exact (bare) | bare, fixed |
| 17 | cup_stacking_7th | mcq | What animal is drawn on the cup that is 7th from the bottom? | exact (bare) | bare, expanding, fixed |
| 18 | dice | numeric | During the roll, how many times did the **Yellow** face land on the bottom? (Consecutive stays count as 1, inc | exact (bare) | bare, expanding, fixed, protocol_v1 |
| 22 | funnel_ball | mcq | Balls are indexed left-to-right in the last frame before any release from `ball_1` through `ball_6`. Which bal | exact (bare) | bare, expanding, fixed |
| 31 | lego | numeric | In total, how many different lego pieces are directly connected to the two yellow cross axles in the video? | **not covered** | - |
| 32 | lego | numeric | How many different lego pieces are directly connected to reddish brown cross axles in the video? | within 2 (protocol_v1) | protocol_v1 |
| 34 | matryoshka | numeric | How many dolls are there in the matryoshka set? | exact (fixed) | expanding, fixed |
| 35 | matryoshka | numeric | How many dolls wearing a bright red headscarf are there in the matryoshka set? | within 1 (expanding) | bare, expanding, protocol_v1 |
| 36 | matryoshka | mcq | Does the eighth doll wear a headscarf? | exact (bare) | bare |
| 37 | matryoshka | numeric | What is the largest possible number of nesting dolls that can be nested together such that every doll with a b | exact (expanding) | expanding |
| 48 | shell_game | mcq | At the end of the video, which position is the cup (that contains the smaller cup) in? Left, Center, or Right? | exact (fixed) | fixed |
| 49 | shell_game_rotate | mcq | At the end of the video, which position is the Cup_B (that contains the ball) in? Left, Center, or Right? | exact (bare) | bare, fixed |
| 50 | shuffle_puzzle | mcq | Where is the letter D tile located on the 3x3 board? Please answer in 'Row x, Column y' format, where x and y  | exact (bare) | bare, fixed |
| 70 | tighten_untighten | numeric | How many tightening actions (turning clockwise) were performed in the video? | exact (bare) | bare, fixed, protocol_v1 |
| 71 | tilt_box | mcq | A ball was placed at corner 1 (Top-Left). At the end of the video, at which corner (1-4) is the ball now? Corn | **not covered** | - |
| 72 | tilt_v2 | numeric | A ball was placed at corner 4 (Bottom-Left). After the lid was closed and the box was tilted 6 times, at which | exact (bare) | bare, fixed |

## Assigned harness

Covered questions keep their arm. Book Q5, cube Q14 and lego Q31 are uncovered; tilt box Q71 was reached
only by protocol v2 (bare).

## Diagnoses and design notes

- Trace reviews of covered questions (they quote answers) are kept out of this readable folder, in scripts/evaluation/results/analysis/train77_trace_reviews.md.

- **Book Q5 (signed pages turned)**: the video is **HDR (HLG, BT.2020)**; OpenCV decoded it washed out.
  All frame decoders now use a tone-mapped SDR proxy (`tools/video_mcp_v2/video.py`, `decode_path`).
  The camera faces the reader, so image directions are mirrored. Flips are quick events in both
  directions. Failure modes seen: (a) comparing blurry text before and after and concluding nothing
  turned (answer 0); (b) counting only the flips in one direction and calling the others "flaps that fall
  back" because only their end state was looked at (answer 8). Fixes built: `video_event_strips`,
  `workflow_key_frames`, the rule that a direction comes from where the moving part STARTS, and the
  workflow `side_labels` / facing mechanism. A motion-direction measurement (optical flow relative to the
  book) was tried; it was noisy because hands also move.
- **Cube Q14 (moves to solve)**: about 76 quick events - the candidate cap was removed for it; each move
  still needs its own strip and verdict, which is slow.
- **Lego Q31 (pieces connected to the cross axles)**: a structure question - enumerate from the final
  state from several angles, then add pieces attached and later removed.
- **Shell games, shuffle, tilt**: hidden-state questions - apply each move in order from the known start.

## Next steps

1. Book: the quick-events workflow with per-flip strips and key frames, plus a direction measurement for
   the page (e.g. the side the lifting page starts from, measured on the page region).
2. Cube: quick-events workflow with many rows; consider a cube-face state tracker.
3. Lego: a structure workflow (enumerate parts from the final state).
