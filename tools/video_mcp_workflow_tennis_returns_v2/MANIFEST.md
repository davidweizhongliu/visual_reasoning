# Harness variant: tennis_returns_v2 (NOT frozen - built 2026-11-03, not yet validated by an agent run)

Copy of tennis_returns_v1 (tools/video_mcp_workflow_tennis_returns_v1, unchanged) with measured gates on the return
ledger's point structure and on stroke-side overrides. Every other family and step is inherited unchanged.

Why (v1 runs on the dev clip, read for failure behaviour only): (1) a "serve" opening a new point was recorded in
the middle of continuous play with no serve evidence, and the same stroke was also listed shortly before as a
return (two shots for one contact); (2) a "return" was counted where the player stood still with no swing (the
only measured hit there was static); (3) in another run, stable stroke_side measurements were overruled by
free-text readings of the frames (v1 accepted any 20-character measurement_note).

## Changes from v1

New module `rally_checks.py` (pure functions on the cached ball track; all scales come from the clip itself):
- `clip_timing`: flights = gaps between consecutive real measured hits from opposite ends (no cut between, at
  most ball_hits.IMPLIED_MAX). typical_interval = median, shortest_flight = minimum (fallback: ball_hits.IMPLIED_MIN).
  window = typical_interval; same_player_min = 2 x shortest_flight; dead_ball = 2 x typical_interval.
- `direction`: ball detections before/after a contact (window cut short at the neighbouring listed contacts and at
  scene cuts), minus stuck detections and detections on a person's box; Theil-Sen line per side; travel signed
  toward the hitter's opponent in image y (far hitter: down the frame); decisive beyond TRAVEL_SHARE (0.15) of the
  hitter's half-court image length (homography). A side must be one coherent flight (70% of detections on one
  straight track, curvature allowance 25% of the distance covered); an outgoing flight must start at the contact
  (its early detections' line taken back to the contact time within 3 travel thresholds of the ball there).
  status returned | no direction change | not toward opponent | unmeasured.
- `there_and_back`: between two contacts of one player, the ball goes toward the opponent and back (both by the
  threshold).
- `feet_position`: a hitter's feet mapped through the court: metres in front of the baseline and a tolerance from
  the court fit plus 10% of the box height, in metres at that point.

`workflow.py` - `set_shot_owners(..., evidence=None)`; the server always passes evidence (None keeps v1 behaviour
for the inherited structural tests). New per-point fields: `start` ("serve" default | "in progress"),
`serve_evidence`, `ball_reads`. All refusals of one call are reported together with their measurements.
- Serve gating (`_serve_gate`, S1 of a "serve" point and second serves): (a) dead ball - no listed shot of any point
  within dead_ball seconds before it unless a detected scene cut lies between, and no ball measured at the opponent
  (ball_hits incoming) within that interval; (b) toss - ball_hits start_of_play.toss detected, else serve_evidence
  toss_seconds on a frame of a workflow_shot_frames view of that shot, before the contact, with a note; (c) position
  - the measured hitter box's feet at or behind the baseline within tolerance (server_feet_xy on a cited frame only
  when no hitter box was measured or the end was overridden). Otherwise refused: it is a rally shot (merge points).
- "in progress" start: allowed only when no other point's shot lies between the last scene cut (or clip start) and
  S1; that S1 is not a serve and counts as a return only when the ball is seen arriving (track or ball_before reads).
- Return validation (`_return_gate`, every shot answering the opponent): the track's direction decides -
  "returned" confirms; "not toward opponent" / "no direction change" dismiss with the measurement shown; a shot
  whose only nearby measured hit is static (shot_owners now reports `static_hit`) is dismissed unless the track
  shows the ball going back. `ball_reads` (swing-back and contact frames, >= 2 ball positions after the contact
  in source pixels on cited workflow_shot_frames frames, travelling >= the threshold toward the opponent) count only
  where the track is unmeasured, or mid-rally when the opponent's next shot is a measured hit (the rally's
  structure then corroborates a stroke the tracker missed).
- One contact, one shot (`_duplicate_contacts`): one player's two shots (any points) closer than same_player_min are
  refused unless `there_and_back` holds.
- Stroke side (`set_strokes`): a STABLE measurement decides the label. It must have been taken within KEY_HALF (2)
  native frames of the cited contact_seconds (else re-run workflow_stroke_side with contact_seconds). A label
  against it is accepted only with measurement_override "posed person is not the hitter" AND the measurement's own
  hitter_check.mismatch (posed person's centre > 0.5 hitter heights from the tracker's hitter box). measurement_note
  is informational only. Uncertain/unavailable measurements are still decided from the frames. Re-measurements
  keep the earlier readings in `history`.

`stroke_side.py` - `measure(..., hitter_box=None)` reports `contact_seconds` and `hitter_check`.
`shot_owners.py` - `static_hit` on rows whose only nearby measured hit is static.
`server.py` - workflow_shot_owners builds the evidence (track, detected cuts, hits, clip timing) and returns
`timing`; workflow_stroke_side takes `contact_seconds` (within 0.5 s of the listed time) and passes the hitter box;
workflow_shot_frames returns `to_source` (tile pixels -> source pixels) for ball_reads; docstrings updated.
Protocol (`workflow_protocol_tennis_returns_v2.txt`): return_ledger b, d, e reworded for the above.

## Wiring
    scripts/evaluation/run_deepseek_workflow_tennis_returns_v2.sh
    scripts/evaluation/inference/expanded_evaluation_workflow_tennis_returns_v2.py
    scripts/evaluation/inference/agent_evaluation_v2_workflow_tennis_returns_v2.py
    scripts/evaluation/inference/workflow_protocol_tennis_returns_v2.txt

    bash scripts/evaluation/run_deepseek_workflow_tennis_returns_v2.sh --dataset datasets/fable_test_data --blind --base <tag> --index <i> --workers 1

shared_track_cache/ was copied from v1 (ball/person tracker output for the dev clip; no labels). Shared code not
copied: tools/video_mcp_v2, tools/video_mcp_expanded, the RTMPose and WASB model builds, linked through
ball_model_root/ and pose_model_root/. pose_side.py (with the GPU slot flock) is unchanged from v1.

## Tests
test_tennis_returns_v2.py (17 tests: serve gating, in-progress starts, duplicate contacts, return validation by
ball direction / static hits / frame reads, track coherence and origin, clip timing, stroke overrides,
hitter_check) plus the inherited test_workflow, test_tennis_v4..v7, test_tennis_bounce_v1, test_tennis_returns_v1
(51 tests): 68 pass (`python -m unittest` with tools/video_mcp_v2/.venv). One inherited test was changed:
test_tennis_returns_v1.StrokeTests.test_a_label_against_a_stable_measurement_needs_a_note now asserts that a
measurement_note no longer overrides a stable measurement (the v1 rule v2 replaces).

## Status
Not validated with an agent run; not frozen. Freeze (sha256 list) only after a reproducible validation.
