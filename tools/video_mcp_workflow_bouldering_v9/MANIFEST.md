# Harness variant: bouldering_v9 - NOT FROZEN (built 2026-11-02, not yet run with an agent)

Copied from the frozen bouldering_v8 (tools/video_mcp_workflow_bouldering_v8 and its wiring), with the
contact_ledger family changed to count from LIMB TIMELINES.

Why: v8 proposes touches from limb proximity/motion rows and the agent decides rows. Hands are found, but most
foot placements are missed: feet low in a moving camera view move little when placed, shoes cover the object's
light, and a limb's starting position on an object is never a motion event.

What changed (contact_ledger only; the other families are unchanged):
- `limb_track.py` (new): pose keypoints (RTMPose, the same build/upscaling as holds.py; largest person) for the
  whole video, cached by content hash (video sha256 + adapter sha256) in `$VR_LIMB_TRACK_CACHE` or
  `<workspace>/workflow/pose_cache`. Per limb end (wrists, ankles), wall-relative motion (chained homographies),
  scaled by the climber's torso length per frame. Placement candidates = still stretches within reach of a
  counted object, starting positions included. Bounds, all derived (see the module docstring):
  noise sigma from robust second differences (floor 0.5 px); still radius = sigma*sqrt(-2 ln 0.05); minimum
  stay = max(3 frames, 2 x still radius / the limb's own median moving speed); reach = hand or foot length
  over torso length (Winter's segment proportions) + still radius + the object's measured blob radius.
  `holds.limbs` now reads the same cached keypoints (one pose run).
- `workflow_holds`: optional `counted` per object (default true); uncounted objects can be named in timelines.
  Changing the objects keeps recorded timelines and requires a new limb track.
- `workflow_limb_track` (new, required): runs/caches the track; one sheet per limb (time plot + candidate
  tiles), every page viewed.
- `workflow_limb_timeline` (new, required, one per limb): segments tiling [0, end] (tolerance one frame) with
  state on (registered object or "unlit/other surface") / free / not visible, each citing a view of its start
  (frame within 0.5 s); every candidate of that limb covered by an "on" segment on one of its near objects
  (overlap >= half the candidate) or dismissed with a reason and a non-sheet view inside its stretch.
- Answer: `touch_count`, `max_on_one` (`max_touches` = same) from the timelines; consecutive on-segments on one
  object = one touch; a stay shorter than the limb's minimum stay is reported but not counted; on/not
  visible/on the same object counts two (with a warning).
- v8 rows (`workflow_touch_candidates` / `_touch_frames` / `_touch_review`) are optional; `workflow_touch_frames`
  also takes limb-track candidate ids. Consistency step: every review "new touch" (and more_touches) must lie in
  an "on" segment on that object in some timeline.
- Protocol `scripts/evaluation/inference/workflow_protocol_bouldering_v9.txt`: contact_ledger section rewritten.

Launch (not yet run):

    bash scripts/evaluation/run_deepseek_workflow_bouldering_v9.sh --dataset datasets/fable_test_data --base <tag> --index <i> --workers 1

Tests: `test_bouldering_v9.py` (new); inherited tests run in this folder; `test_bouldering_v1.py` was adapted
(the review is no longer a required step and the answer waits for timelines).

Known limits: the pose model's CPU start-up is too slow for a short run here (a 5-frame CPU call did not finish
in 110 s); on GPU the 908-frame test clip took 94 s. The minimum stay often comes out at its 3-frame floor, so
brief touch-and-leave reaches are proposed (over-proposal) and only the agent's timeline decides them.
The pose model's left/right labels can swap; a swapped candidate must be dismissed with that reason.
Shared code not copied: tools/video_mcp_v2, tools/video_mcp_expanded, the RTMPose build behind pose_model_root.
