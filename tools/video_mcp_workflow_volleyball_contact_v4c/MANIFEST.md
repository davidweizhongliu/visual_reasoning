# volleyball_contact_v4 (not frozen)

Built 2026-11-02 as a copy of volleyball_contact_v3 (caches not copied; empty volleyball_track_cache/ and
shared_track_cache/ created) with three changes; everything else is v3.

- Unmeasured blocks (workflow._verify_block, _block_evidence): where contacts.turn_at cannot test the ball path
  around a block (fewer than 3 detections on a side within 8 frames, or no compensated detections stored), the block
  needs block_evidence {inspection_id: a magnified workflow_contact_frames or workflow_touch_view (magnified as for
  identity views) showing frames f-1..f+1, contact: where the ball meets the blocker's hands/arms (a body part named),
  ball_before / ball_after: {seconds: a frame of that view before / after the block, direction}} (the two directions
  must differ as text). Recorded as block_measured false; measured blocks get block_measured true. Hits unchanged.
- Close successive touches (workflow._close_touches): for consecutive touches (hit/block; fakes skipped; any other
  contact or a rally end breaks the pair) by different players, distance = gap between the two credited bodies'
  boxes (track box at f or f+-1, an absent track's predicted box, an untracked:N box, or the ball point for
  "untracked"), each mapped into its shot's pan-compensated coordinates (contacts.frame_transforms, stored as
  workflow/frame_ref.json), or the distance between the two detected ball points when both touches have detections
  and that is larger. Speed = the largest of the median step speeds (detections <= 2 frames apart, same shot) within
  8 frames before the first touch, between the touches, and within 8 frames after the second; else the clip's median
  step speed; plus 3 x sqrt(2) x the track's measured position noise sigma. Required frames = distance / speed;
  available = frame gap + 2 (each touch may be one frame off). If available < required, the later touch needs
  touch_inspection_id (a touch view whose rows include both contact frames and whose columns include both credited
  tracks; workflow_touch_view has a new start_seconds, at most 16 rows) and both_touches_evidence (>= 40 chars,
  naming both player ids). Pairs are reported in workflow_contacts' result (close_touches). Not checked across a
  scene cut or when no body position or speed is known (reported as unknown).
- Measured turns (contacts.analyse, workflow._measured_turn / _unchanged_evidence): every candidate reports
  strongest_junction {frames, seconds, over_bound, turn_deg} and measured_turn (strongest statistic > bound);
  workflow_ball_track also lists measured_turns. Dismissing a measured-turn candidate (or a direction candidate
  without junction data) needs unchanged_evidence {inspection_id: a contact-frames view or list of consecutive pages
  covering that junction, seen: >= 30 chars}. workflow_contacts reports measured_turns_unsettled.
- Protocol: scripts/evaluation/inference/workflow_protocol_volleyball_contact_v4.txt.
- Launcher: scripts/evaluation/run_deepseek_workflow_volleyball_contact_v4.sh.
- Tests: test_volleyball_contact_v4.py (the v3 tests, adapted only where v4 adds a required input: block_evidence for
  blocks without a measured path, plus the v4 tests) and the inherited suites. Not yet run with an agent.

# volleyball_contact_v3 (history)

Built 2026-11-02 as a copy of volleyball_contact_v2 (caches not copied) with three changes; everything else is v2.

- People near the ball without a track (people.py near_absent / untracked_people; workflow._verify_touch,
  people_near): at every hit or block the tool also lists (i) tracks absent at frame-1..frame+1 but present within
  0.5 s whose predicted box (interpolated between the boxes either side of the break, or held from the nearest box)
  puts the ball inside their reach envelope, widened by the track's own measured centre speed x frames to the
  contact; (ii) OpenCV HOG person detections (default people detector, CPU) inside the reach region around the ball,
  kept when their height lies within the range of track statures in that frame, the ball is within their reach and
  less than half of their central strip lies inside any track's box at f-1..f+1 (boxes, not masks: on the real clip
  a thin body's mask left a tracked player's strip 36% covered) (untracked:N; cached in workflow/untracked.json).
  The reach region is sized from the largest track whose box centre is within 1.5 of its own sizes of the ball
  (else the frame's median track size). Neither check reaches across a scene cut (ball-track breaks).
  HOG misses jumping/overlapping players, so the touch view always adds an "untracked region" column with every
  track's box drawn. Every listed person other than the credited one needs others_not_touching and the touch view
  must contain them. A player whose track is absent at the contact is credited through the absent linked track or
  track_id "untracked" (not allowed while the player's linked track is present) with identity_view {inspection_id
  (magnified, showing frame f+-1), features, position naming a registered team-mate}; stored as
  identity_rests_on_view, track_at_contact false.
- Blocks (workflow._verify_block, contacts.turn_at): direction_frames {before_seconds < t < after_seconds, within
  1 s, inspection_id a contact view showing both}; where >= 3 detections lie on each side of the block within 8
  frames (same shot) and no junction within 2 frames exceeds the chi-square 3-sigma bound (the measured noise, as
  for candidates), the block needs measurement_note. Compensated detections are stored in workflow/ball_ref.json.
- Ball side (workflow_net, workflow.set_net / ball_sides / _side_checks, contacts.side_of): the agent marks two floor
  points under the net and a floor point per team at one frame (more_marks per shot after a cut, or
  not_visible_reason). Margin = 3 sigma (ball track noise) + ball diameter (0.11 x median track stature at the mark).
  A detection's side is certain when the ball's height (0 .. frame height along the image's up direction) cannot
  move it across the line. Rejected without rule_exception: a hit with a detection at f-1..f+1 measured on the other
  team's side; a hit after the ball was measured on the other side (between the previous touch and this one, the
  touches' own frames left out) and then followed with no gap of 3+ frames, never apparent on the hitter's side, and
  too far from the line to cross in the remaining frames at its measured speed. Unknown sides never block and are
  returned in side_unknown. Blocks are exempt from the side checks (a blocker reaches over the net).
- New step "net" (before contacts); workflow_contacts refuses without it.
- Protocol: scripts/evaluation/inference/workflow_protocol_volleyball_contact_v3.txt.
- Launcher: scripts/evaluation/run_deepseek_workflow_volleyball_contact_v3.sh.
- Tests: test_volleyball_contact_v3.py (the v2 tests, adapted only for the new required inputs, plus the v3 tests)
  and the inherited suites. Not yet run with an agent.

# volleyball_contact_v2 (history)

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
- Tests: test_volleyball_contact_v2.py (plus the inherited suites).
