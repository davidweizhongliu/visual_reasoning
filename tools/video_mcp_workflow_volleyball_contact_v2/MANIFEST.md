# volleyball_contact_v2 (not frozen)

Built 2026-11-02 as a copy of the first contact_ledger harness (tilt_box_v1 plus the contact_ledger family) with
every touch tied to a measured body and to the rally's structure.

- people.py (new): reads a SAM3 "person" result (manifest.json, frames/NNNNNN.json, masks/NNNNNN.npz) into per-frame
  boxes per track; the reach envelope of a body, sized from the player's own stature in the image (larger box side,
  or the 90th percentile of the same track within 1 s): sideways half the arm span (0.5 x stature, arm span ~
  stature), upward 0.33 x stature above the box (standing reach ~ 1.33 x stature), the ball's radius (0.055 x
  stature) on every side, frames f-1..f+1.
- contacts.py: unchanged except ball_path() uses bisect (it is now computed for every frame).
- workflow.py, contact_ledger: steps player_tracks -> players (each linked to person tracks with time stretches and
  a view) -> ball_track -> contact_frames -> contacts -> rally_end. Hits and blocks name player + track_id; link,
  presence and reach are verified; every other track in reach needs a workflow_touch_view and others_not_touching;
  an estimated ball position needs the body part in seen (ball_xy may give the point); a touch outside every
  candidate needs measurement_note. Kinds: hit | block | toss | fake | net | other | floor | out | net_fault |
  other_end (the last four end a rally). rallies = number of covered rallies; exactly one end each; nothing after
  the last end; each rally has a hit before its end; at most 3 hits by a team in a row (a block resets the count and
  must follow the other team's hit); no player twice in a row - else rule_exception {evidence, inspection_id}.
  Answer ops: hits (labels include_blocks | exclude_blocks required once a block is recorded), team_touchers (block
  counts as a touch), team_non_touchers, contact_sequence (block labels as for hits), option.
- server.py: new workflow_player_tracks, workflow_touch_view; workflow_contact_frames draws track labels and lists
  tracks in reach per frame; workflow_ball_track stores the per-frame ball path (workflow/ball_path.json); person
  boxes in workflow/people.json.
- Protocol: scripts/evaluation/inference/workflow_protocol_volleyball_contact_v2.txt.
- Launcher: scripts/evaluation/run_deepseek_workflow_volleyball_contact_v2.sh.
- Tests: test_volleyball_contact_v2.py (plus the inherited suites). Not yet run with an agent.
