# Racket sports (tennis, table tennis)

## Questions in train-77

All tennis questions use `tennis-0001-pt1.mp4` (29.5 s, 640x360, 25 fps): a title card (0-3 s), a first
rally with the blue-shirt player on the far side (3-13.5 s), a camera cut at 13.56 s, and a second point
with the blue player on the near side, starting with his serve.

| Q | Task | Type | Question (abridged) | Coverage (one run, any arm) | Arms that covered it |
|---|---|---|---|---|---|
| 57 | table_tennis | mcq | Which player hit the ball into the net, the player in the green uniform or the player in the blue uniform? | exact (table_tennis_v1, 2 of 2) | table_tennis_v1 (assigned), bare, fixed |
| 58 | tennis | numeric | How many total serves occur during the video? | exact (tennis_v5, 2 of 2) | tennis_v5 (assigned), bare, fixed, protocol_v1 |
| 59 | tennis | numeric | How many times does the white-shirt player score? | within 1 (bare) | bare, fixed, protocol_v1 |
| 60 | tennis | numeric | How many times does the white-shirt player return the ball? | exact (protocol_v1) | bare, fixed, protocol_v1 |
| 61 | tennis | numeric | How many times does the blue-shirt player return the ball with backhand? | exact (tennis_v3, 2 of 2) | tennis_v3 (assigned), fixed |
| 62 | tennis | numeric | What's the ratio of the blue-shirt player's forehand to total returns? Round to the nearest integer in percent | **not covered** | - |
| 63 | tennis | numeric | What's the ratio of the blue-shirt player's backhand to total returns? Round to the nearest integer in percent | **not covered** | - |
| 64 | tennis | numeric | How many times does the white-shirt player return the ball with forehand? | within 1 (bare) | bare |
| 65 | tennis | mcq | In the first point, where did the ball land on its fourth-to-last bounce? (Note: only count bounces that occur | exact (bare) | bare, fixed |
| 66 | tennis | mcq | In the second point, where did the ball land on its second-to-last bounce? (Note: only count bounces that occu | exact (bare) | bare, fixed |
| 67 | tennis | mcq | In the second point, where did the ball land on its fourth-to-last bounce? (Note: only count bounces that occu | exact (bare) | bare, fixed |
| 68 | tennis | mcq | In the second point, which area was most frequently hit by the ball? (Note: only count hit that occur while th | exact (bare) | bare, fixed |
| 69 | tennis | mcq | In what order do the players score throughout the video? | exact (fixed) | fixed |

Q62 and Q63 are complementary ratios over the same set of strokes; that pair drove all the work below.

## Assigned harness

**Workflow harness, tennis variant** (`tools/video_mcp_workflow` and frozen copies):

| Variant | Folder / launcher | What it adds | Runs (Q62 / Q63) |
|---|---|---|---|
| `tennis_v1` (frozen) | `tools/video_mcp_workflow_tennis_v1/`, `run_deepseek_workflow_tennis_v1.sh` | workflow + actor check + serve/event type + side measurement (image sides) | t11 wrong/wrong, t12 right/right |
| `tennis_v2` (frozen) | `tools/video_mcp_workflow_tennis_v2/`, `run_deepseek_workflow_tennis_v2.sh` | per-event facing + image side, converted to the actor's own side by the tool | t13 right/wrong, t14 right/wrong |
| **`tennis_v3` (ASSIGNED)** | `tools/video_mcp_workflow_tennis_v3/`, `run_deepseek_workflow_tennis_v3.sh --blind` | ball-track hits (`workflow_ball_hits`), question-blind labelling, ball-direction check, session and gate fixes | t19 right/right, t20 right/right, v3_c right/right, v3_d right/right |
| **`table_tennis_v1` (ASSIGNED, Q57; frozen)** | `tools/video_mcp_workflow_table_tennis_v1/`, `run_deepseek_workflow_table_tennis_v1.sh` | tennis_v3 with table-tennis shots (ball flights along the table: a shot starts each flight, i.e. the first visible flight and every reversal; hitter = the player-sized person behind the flight's start; the last shot marked) and a `decisive_event` family (the asked event's key frames, actor, outcome after it, option; answer computed from that verdict) | tt_v1_a right, tt_v1_b right (both decided from the measured shot order; see MANIFEST) |
| `tennis_v4` (Q58: v4_a right, v4_b wrong - read a serve's toss as a ball from the far end) | `tools/video_mcp_workflow_tennis_v4/`, `run_deepseek_workflow_tennis_v4.sh --blind` | tennis_v3 plus: candidate rows split between measured hits; a row holding a measured hit is excluded only with key frames at that hit; when the counted actions are not responses, excluding a hit with no incoming ball needs start_of_play_reason; the agent's shell has no web (HTTP(S) proxied to a closed port except the DeepSeek API and npm) | not yet run |
| **`tennis_v5` (ASSIGNED, Q58; frozen)** | `tools/video_mcp_workflow_tennis_v5/`, `run_deepseek_workflow_tennis_v5.sh --blind` | tennis_v4 plus measured starts of play: per hit, whether any hit was measured since the last scene cut or the start (a return needs the opponent's hit first) and the toss shape (ball held nearly still above the hitter before contact); such a hit with no incoming ball is neither counted as a response nor dropped from a count of starts of play unless the opponent's earlier hit is shown in key frames | v5_a right, v5_b right |
| `tennis_v6` (Q60: 8 and 6; Q64: 4 and 4 - false hits counted with an invented swing, returns without a measured hit missed) | `tools/video_mcp_workflow_tennis_v6/`, `run_deepseek_workflow_tennis_v6.sh --blind` | tennis_v5 plus contact_motion per measured hit (a ball that does not move at contact is flagged static: usually the tracker locked onto a still player) and, for every included return, the swing recorded on its key frames (racket back, then through the ball, the contact between them) | not yet run |
| `tennis_v7` (in validation, Q60, Q64) | `tools/video_mcp_workflow_tennis_v7/`, `run_deepseek_workflow_tennis_v7.sh --blind` | tennis_v6 plus the rally's structure: implied hits where two consecutive real hits in one point come from the same end (the other player must have hit in between; excluded only with a reason naming the bracketing hit that is not real); every counted return records where the ball goes after contact (back over, net, out - a ball not reached is no return); a static-ball hit can never be a return | not yet run |
| `tennis_bounce_v1` (Q65) | `tools/video_mcp_workflow_tennis_bounce_v1/`, `run_deepseek_workflow_tennis_bounce_v1.sh` | tennis_v7 plus the bounce_ledger family: the court fitted from its four outer corners by a homography (court.py; the drawn lines are checked against the painted ones), each point's shots and flights, one bounce record per flight (a seen bounce's image point is mapped to a zone, a point within 1.5 px of a line counts as on it; an unseen bounce is inferred from visible evidence such as the receiver's measured position), the answer computed from the ordered bounces | not yet run |

Each frozen folder has a `MANIFEST.md` with file hashes and the runs it reproduces. **`tennis_v3` is the
assigned harness for Q62/Q63**: runs t19 and t20 answered both questions correctly (they used its tool files
with the evaluator from just before the import-order fix, i.e. the old evidence gate instead of the workflow
gate; their answers equal those computed from their own verdicts; audits show no failures).

## How the tennis harness works (tennis_v3)

1. **Start:** the agent declares the `quick_events` family, the counting unit, `excluded_types` (e.g.
   serves) and `counts_responses: true`. It cannot later escape to the loose `other` family.
2. **Overview:** a dense scan of the whole video (gap between viewed frames is checked).
3. **Reference:** whose actions count (`subject_appearance`, e.g. "blue shirt"), the viewpoint, the labels
   (forehand/backhand) and `side_labels` in the player's OWN terms (own-right = forehand for a right-hander).
4. **Measured hits (`workflow_ball_hits`):** a ball tracker (WASB-SBDT, tennis checkpoint, MIT) and a
   person detector + pose model (RTMDet-m + RTMPose-m, mmpose, Apache-2.0) run once per video. A hit is a
   dense cluster of confident ball detections at a player (the ball is faint in flight but dense at the
   racket). Per hit: contact time; hitter box, half and torso colours; **incoming** = the ball was at a
   player on the other end within 2 s before (>=2 detections), never looking back across a scene cut
   (cuts detected automatically as isolated whole-frame change spikes); **side** = ball offset from the
   hitter's torso at contact, in image terms. Hits become candidate event rows.
5. **Other candidates:** `video_change_events` bursts; every burst and hit is an event row.
6. **Dense strips and key frames:** every row gets a dense strip; every row that may count gets 12
   consecutive native frames around its decisive moment (centred on the measured motion peak).
7. **Per-event verdict (`workflow_review`):** start / key moment / end, include or exclude, label, the
   actor seen (`actor_is_subject` must be true to include), `event_type` (not an excluded type),
   `ball_before` (a ball tossed or held by the actor starts play and cannot be included), and
   `actor_facing` + `contact_side_image` - the tool converts these to the player's own side and checks the
   label. A verdict that contradicts a measured hit (its side, or "no incoming ball") needs a stated reason.
8. **Checks before answering:** included events closer than 1 s must be confirmed as separate actions;
   all-identical labels force re-checks on new views.
9. **Question-blind labelling (`--blind`):** a no-tools call rewrites the question into a neutral task
   ("label every return of the blue player forehand or backhand"); a first session labels every event; the
   labels are locked; a second session answers the real question with `workflow_answer`, which computes the
   ratio from the locked verdicts.
10. **Gate:** the final ANSWER must equal the computed answer; otherwise the session is resumed with the
    missing steps (up to 3 times).

## Development history (2026-10-30 / 31)

Diagnostic per-stroke scoring used hand-labelled stroke times kept outside the repository (never in a
harness, prompt or tool). Summary of what each round found and changed:

| Round | Finding | Change |
|---|---|---|
| Protocol v3-v5 | agent judged strokes from one frame; follow-through looked like the opposite stroke | v5 directions rule: decide from where the motion starts; settle the reference (hand, mirror) first |
| Workflow t1-t2 | first workflow run right, second wrong: the decisive frame fell between strip samples | `workflow_key_frames`: every native frame at the decisive moment |
| t3-t4 | one stroke split across two rows; key moment placed on the follow-through | motion-peak anchoring (>0.25 s off needs a reason); close pairs (<1 s) must be confirmed |
| t5-t8 | per-stroke side still near coin-flip for a ~40 px player | pose side measurement (RTMPose); unreliable under small crop/time changes |
| offline | optical-flow swing direction: right where pose failed, confidently wrong elsewhere | combined vote raised per-run correctness 5/16 -> 8/16; not enough |
| user review | the contested stroke was the blue player's **serve**, and the white player's backhand return | actor check (`actor_seen`, `actor_is_subject`), `event_type` vs `excluded_types` |
| t9 | agents escaped to the `other` family to skip steps | `other` locked once a specific family is started |
| t11 | the far player's facing assumed wrong once in prose; all far strokes mirrored wrongly | `actor_facing` + `contact_side_image` per event, own side computed by the tool -> **tennis_v1/v2** |
| t13-t14 | Q62 right, Q63 wrong in both; most runs missed many of the hand-labelled returns; "count backhands" found backhands | question-blind labelling; `counts_responses` + `ball_before` |
| offline | WASB ball track (MIT) has dense detections at every hit, faint in flight; at every hand-labelled return the ball is at the blue player, and the measured contact side agrees with the hand labels; the serve has no incoming ball | `workflow_ball_hits` |
| t15-t18 | recall fixed (every hand-labelled return found when the ball track was used), labels agree with the hand labels; but agents guessed the net line (117-182 vs ~105), letting the serve through; t17 skipped the ball track | incoming defined by the ball at a player on the other end (no net line); cuts detected automatically |
| t15-t18 | **two harness bugs**: (a) both passes in one workspace -> evaluator could not identify the answer session -> empty official predictions; (b) the rewrite step put the base tools first on the import path -> the workflow gate was replaced by the old gate | (a) label-pass sessions registered and skipped; (b) path appended, not prepended. These runs' answers exist only in `stdout.txt` and were not gate-checked |

Results from `stdout.txt` for t15-t18 (not recorded or gate-checked because of the bugs above): t15 both
wrong; t16 Q62 wrong, Q63 right; t17 Q62 right, Q63 wrong (no ball track used); t18 both right (ball track
used: all returns found, all labels right, serve still included).

## Table tennis (Q57, 2026-11-01)

Bare DeepSeek runs disagreed on Q57: one stopped tracking the ball partway through the rally. The WASB
tennis checkpoint tracks the table-tennis ball on this clip (31 of 90 frames confident). tennis_v3's hit rule
(a cluster of detections near a player) misfires on a table, where the ball is always near someone;
table_tennis_v1 finds shots from reversals of the ball along the table instead. How the last shot ends is
left to the agent's key frames.

## Open issues / next steps

1. Done: t19, t20, v3_c and v3_d all correct with `tennis_v3` (v3_c/v3_d with the workflow gate active; every
   return found in all four label passes). Runs v3_a/v3_b do not count: the login node killed the pose-model
   process inside `workflow_ball_hits` (four copies at once plus another run), so they ran without the ball track
   and got 1 of 2 each. Run at most two of these questions at once (`--workers 1`). The serve is still sometimes
   included; harmless here because all included strokes share one label. Earlier note: t19 and t20 both correct with `tennis_v3`'s tools. Weakest remaining spot: small far-court returns
   are sometimes missed (t20); ratio answers survived because nothing was mislabelled.
2. If agents keep skipping `workflow_ball_hits`, make it required when `counts_responses` is true.
3. Share the ball/person track cache across questions on the same video (currently recomputed per
   workspace, ~3 minutes of GPU each).
4. Far-court identity by torso colour is weak (background behind a small far player); the agent confirms
   identity from the hit tiles.
5. Between-point hits (ball bounced or handed back) appear as candidates; the agent must exclude them.
6. Table tennis is covered by bare DeepSeek; the ball-hit tool would need a table-tennis ball checkpoint.

## Artefacts

- Ball-track overlay video and plots for the tennis video: `scripts/evaluation/results/analysis/tennis_ball_track/`.
- Run traces: `scripts/evaluation/results/expanded/agent_traces/train77_workflow_t1`. Tennis runs t2-t20 were deleted to save file quota; their findings are summarised above. The validating runs' predictions, grades, audits, neutral tasks and verdict lists are kept in `scripts/evaluation/results/analysis/tennis_v3_validation/`.
