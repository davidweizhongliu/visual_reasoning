# Harness variant: tennis_returns_v1 (NOT frozen - built 2026-11-02, not yet validated by an agent run)

Copy of tennis_bounce_v1 (tools/video_mcp_workflow_tennis_bounce_v1, unchanged) plus the **return_ledger** family:
counts and ratios of one player's returns in a rally game of a court sport, read from each point's shot sequence
instead of from motion events. All other families (quick_events, bounce_ledger, subject_at_end, distinct_entities,
other) are inherited unchanged; workflow_court and workflow_rallies now serve both bounce_ledger and return_ledger.

Why: with quick_events, counting a player's returns (a) over-counted phantom contacts (motion or tracker events on a
player's body, strokes timed between the real ones) and (b) mirrored forehand/backhand wrongly for the player who
faces the camera, while bounce_ledger's shot list in the same kind of footage was right.

## return_ledger steps
overview -> workflow_court -> workflow_rallies (shots in order, serve first; ids P<point>S<n>) -> workflow_players
(name, appearance, hitting hand cited from a clear stroke; stroke_labels_for) -> workflow_shot_owners -> (when a
label is asked) workflow_stroke_side + workflow_shot_frames + workflow_strokes -> workflow_answer
(returns | returns_with | ratio | option).

- **Shot owners** (`shot_owners.py`, `Workflow.set_shot_owners`): each listed shot is matched to a measured hit
  (ball_hits) when its time lies in the hit's detection cluster widened by 2 native frames; the hitter's feet
  (box bottom centre) are mapped through the court homography to the far/near end (image half without a court).
  Implied hits and static hits (except a first hit after a cut) are not measurements. Consecutive shots of a point
  must come from opposite ends unless a rule_exception ("second serve" | "other") is cited with a
  workflow_shot_frames view; end_overrides need such a view too. A shot with no measured hit is kept only as an
  added shot with frames of the stroke meeting the ball and the ball leaving the racket; its end follows from the
  alternation (which must still hold). S1 and second serves are serves; a return is a non-serve shot answering the
  opponent's previous shot. Measured hits during a point that match no listed shot are returned as unlisted_hits.
  Nothing outside the shot list can be labelled or counted.
- **Stroke side** (`stroke_side.py`, tool workflow_stroke_side): RTMPose on the hitter around the contact
  (pose_side.measure's decode/track). In torso lengths: keypoint noise sigma from robust second differences of the
  shoulder/hip offsets (floor: half a source pixel); a reading counts beyond 2 sigma. Acting wrist = fastest wrist
  near contact (search = ball_hits.GAP + 1 frame). Side = acting wrist's image side of the torso 0.08-0.16 s before
  the speed peak (frames from the video's fps); stable if all samples share the median's sign beyond the bound.
  Facing: votes from keypoint left/right order (model LEFT shoulder/hip on image-right = facing the camera) and the
  court end (players face the net: far = toward camera); tie -> court end. Face visibility is reported only
  (in the first trial it read "toward camera" for both near-end hitters). Own side = image side mirrored when
  facing the camera; with the hand -> forehand/backhand. A body-axis projection on the model's hip axis is a
  cross-check. status stable | uncertain | unavailable (an unavailable measurement is recorded and never blocks).
- **Strokes** (`Workflow.set_strokes`): label, actor_facing, contact_side_image, contact frame in a shot-frames
  view; the tool mirrors and checks the label against the hand; a facing against the court end needs facing_note;
  a label against a STABLE measurement needs measurement_note; a measurement attempt is required per labelled shot.

## Wiring
    scripts/evaluation/run_deepseek_workflow_tennis_returns_v1.sh
    scripts/evaluation/inference/expanded_evaluation_workflow_tennis_returns_v1.py
    scripts/evaluation/inference/agent_evaluation_v2_workflow_tennis_returns_v1.py
    scripts/evaluation/inference/workflow_protocol_tennis_returns_v1.txt   (return_ledger section added)

    bash scripts/evaluation/run_deepseek_workflow_tennis_returns_v1.sh --dataset datasets/fable_test_data --blind --base <tag> --index <i> --workers 1

shared_track_cache/ starts empty (ball/person tracks are recomputed or can be pointed elsewhere with
VR_BALL_SHARED_CACHE). Shared code not copied: tools/video_mcp_v2, tools/video_mcp_expanded, the RTMPose and WASB
model builds (jobs 003eff1080f8... and 135214280d9f...), linked through ball_model_root/ and pose_model_root/.

## Tests
test_tennis_returns_v1.py (12 tests) plus the inherited test_workflow, test_tennis_v4..v7, test_tennis_bounce_v1
(39 tests): all pass (`python -m unittest` with tools/video_mcp_v2/.venv).

## Status
Not validated with an agent run; not frozen. Freeze (sha256 list) only after a reproducible validation.
