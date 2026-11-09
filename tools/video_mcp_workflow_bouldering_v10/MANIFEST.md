# Harness variant: bouldering_v10 - NOT FROZEN (built 2026-11-03, not yet run with an agent)

Copied from bouldering_v9 (tools/video_mcp_workflow_bouldering_v9 and its wiring, both left unchanged), with
GEOMETRIC contact for the contact_ledger family. The other families are unchanged.

Wiring: `scripts/evaluation/run_deepseek_workflow_bouldering_v10.sh` ->
`scripts/evaluation/inference/expanded_evaluation_workflow_bouldering_v10.py` ->
`scripts/evaluation/inference/agent_evaluation_v2_workflow_bouldering_v10.py` (tool dir = this folder), protocol
`scripts/evaluation/inference/workflow_protocol_bouldering_v10.txt`. The three scripts differ from v9 only in the
v9 -> v10 names.

Why (from the v9 traces' behaviour; no grades were used): the limb tracker proposed the foot placements, but the
answering agent dismissed most of them because the object's light was beside the shoe or "stayed visible" - which
is what a shoe standing on a lit object looks like (its light is hidden or shows only at the edge). It also
stopped trusting the nearest-object lists because one physical object had several registrations, and put a limb
that started on an object on an "unlit" one.

What changed:
- Contact is geometric (`limb_track.py`, `workflow.py`): a limb end is on an object when its distance to the
  object's followed position, less the object's radius, is within the limb's reach (v9's reach: hand or foot
  length + still radius, torso units). Every placement candidate carries `geometric_contact`, `reach_torso` and
  `hold_distances_torso` (its still position's distance to every registered object within twice its reach).
  Lit-ness comes from the registration (`counted`), judged where the object is uncovered.
- LED visibility is report-only: `led_visible_share` per candidate (1 - the median covered share of the object's
  outline, holds._covered, at the stretch's first, middle and last frames). Tool text says a covered light is
  expected during contact and is no evidence against it.
- Dismissals (`workflow_limb_timeline`) need `reason_kind`, each with measured support:
  - `limb elsewhere`: `seen` [{seconds, xy}] at frames of the cited view inside the stretch, each outside the
    object's extent plus reach (else rejected: "geometrically the limb is on the object there");
  - `on another object`: `other_hold_id` (registered, not merged with this object) and `seen` points nearer to it
    than to this object;
  - `other limb`: another limb's candidate (or starting check) is measured on the same object at the same time;
  - `in motion`: `seen` at two frames, wall-relative displacement (homography chain) larger than the reach.
  A reason whose text rests on the light (LIGHT_WORDS: led/light/lit/unlit/glow/illuminated/bright/uncovered,
  "stays/remains/fully visible", "not/without ... cover") is rejected.
- One id per physical object (`limb_track.same_objects`, run in `workflow_limb_track`): two registrations merge
  when (a) their followed positions' median distance over the frames where both are in view is within the larger
  object radius (half a hand length when no blob was measured), or (b) at the two anchors nearest in time one's
  followed position lies inside the other's bright blob (holds.outline; the blob must hold the anchor). Closed
  transitively; the kept id is the first counted one in registration order. The merged object is followed from all
  its anchors; it is counted if any registration is. Track output: `merged`, `merge_evidence`, `counted`.
  Timelines (and optional review verdicts) may name a merged id; it counts as the kept id
  (`registered_as` records the name used). `workflow_hold_follow` draws merged objects once after the track.
- First-frame check (`limb_track.start_checks`): per limb, at the first frame where it is measured within
  max(0.5 s, one frame), its nearest counted object, distance and verdict on/off (plus the nearest registered
  object of any kind). An "on" (id e.g. `LF00`) must be covered by the timeline's segment at that instant being
  "on" that object, or dismissed with a geometric reason_kind like a candidate. `workflow_touch_frames` accepts
  the check id.
- Protocol and tool docstrings: contact_ledger text updated to the above (neutral, no clip-specific content).

Unchanged: tools, answer ops (`touch_count`, `max_on_one`/`max_touches`), timeline tiling rules, minimum stay,
pose run and cache (same cache key, so v9's cached keypoints are reused), GPU slot lock in `pose_side.py`.

Tests: `test_bouldering_v10.py` (new: geometric contact with the light hidden, light-based and unsupported
dismissals rejected, merging of a duplicate registration and the two merge tests, starting checks). Inherited
tests pass; `test_bouldering_v9.py` was adapted (its recorded track's bounds carry `reach_torso`/`torso_px_median`
and its dismissal gives `reason_kind` with a seen point).

Launch (not yet run):

    bash scripts/evaluation/run_deepseek_workflow_bouldering_v10.sh --dataset datasets/fable_test_data --base <tag> --index <i> --workers 1

Known limits: the merge tests can join two distinct objects whose bright blobs touch (one connected blob); merges
are listed with their evidence in the limb-track output. `on another object` needs the other object registered
(counted false). Everything else as in v9 (pose label swaps, 3-frame minimum stay floor, GPU start-up time).
Shared code not copied: tools/video_mcp_v2, tools/video_mcp_expanded, the RTMPose build behind pose_model_root.
