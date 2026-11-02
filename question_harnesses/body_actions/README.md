# Body actions (boxing, bouldering)

## Questions in train-77

| Q | Task | Type | Question (abridged) | Coverage (one run, any arm) | Arms that covered it |
|---|---|---|---|---|---|
| 6 | bouldering | numeric | How many times does the climber's hands or feet touch the lit holds? | within 1 (bare) | bare |
| 7 | bouldering | numeric | What's the maximum number of touches the climber's hands or feet make to a single lit holds? | within 1 (bare) | bare, expanding, fixed, protocol_v1 |
| 8 | boxing | numeric | How many punches does the boxer with red and white gloves throw? | within 1 (protocol_v1) | protocol_v1 |

## Assigned harness

Covered only loosely by bare or protocol arms (boxing Q8 within 1, bouldering Q6/Q7 within 1). Review of the
traces (2026-11-01): the bare Q6 answer was an estimate, not a count; every Q7 run gave the same wrong count;
the Q8 runs closest to the answer enumerated punches and named the doubtful one.

| Variant | Folder / launcher | What it adds | Runs |
|---|---|---|---|
| `bouldering_v1` (in validation, Q7) | `tools/video_mcp_workflow_bouldering_v1/`, `run_deepseek_workflow_bouldering_v1.sh` | tennis_v6 plus the contact_ledger family: the agent marks each lit hold; the tool follows every hold through the camera's motion (the wall is planar: chained frame-to-frame homographies from tracked features, RANSAC ignoring the climber; re-anchored where a circle drifts) and proposes touch candidates where a wrist or toe (extrapolated from the ankle along the shin) comes within reach of a followed hold (RTMPose, Apache-2.0); the agent decides each candidate from drawn native frames (new touch, continues, no touch); the answer is counted per hold from those verdicts | Q7: 1 of 2 |
| `bouldering_v2` (Q7) | `tools/video_mcp_workflow_bouldering_v2/`, `run_deepseek_workflow_bouldering_v2.sh` | bouldering_v1 with a wider reach (0.8 shin lengths) and rows of one limb joined across breaks under 0.5 s; touch frames mark every limb end and inset a magnified, unmarked view around the object; a row can record further touches (more_touches); the guidance no longer equates a visible light with no contact | Q7: 0 of 2 |
| `bouldering_v3` (Q7) | `tools/video_mcp_workflow_bouldering_v3/`, `run_deepseek_workflow_bouldering_v3.sh` | bouldering_v2 with the touch frames' inset pairing the object at a clear moment (the nearest frame with every limb end, of any pose confidence, beyond 1.2 shin lengths; warped into the current frame by the chained homographies) with the current view, and a tighter crop (0.6 shin lengths); the guidance asks for that comparison | Q7: 0 of 2 |
| `bouldering_v4` (Q7) | `tools/video_mcp_workflow_bouldering_v4/`, `run_deepseek_workflow_bouldering_v4.sh` | bouldering_v3 with the object's outline (the light blob at it in the clear view) drawn on both inset views, clear moments skipped when the object's blob is much larger than usual (something the pose model missed is on it), and the guidance that a foot stands on a hold with the tip or edge of its shoe | Q7: 0 of 2 faithful |
| `bouldering_v5` (Q7) | `tools/video_mcp_workflow_bouldering_v5/`, `run_deepseek_workflow_bouldering_v5.sh` | bouldering_v4 with each candidate row's median speed of the limb relative to the object (shin lengths per second; a measurement with no cut-off, compared across rows) | Q7: 0 of 2 |
| `bouldering_v6` (Q7) | `tools/video_mcp_workflow_bouldering_v6/`, `run_deepseek_workflow_bouldering_v6.sh` | bouldering_v5 with covered (median fraction of the object's outline, from the clear view, that is covered over the row) and resting_contact (covered >= 0.2, limb speed <= 1.5 shin lengths/s, row >= 1 s; HARDCODED, fitted on the Q7 clip with the operator's approval) per row; a resting_contact row cannot be decided "no touch" (the agent still decides new vs continuing, the limb and the frame) | Q7: 0 of 2 |
| `bouldering_v7` (Q7) | `tools/video_mcp_workflow_bouldering_v7/`, `run_deepseek_workflow_bouldering_v7.sh` | bouldering_v6 with handover_from per row: another limb of the same kind starts on the object within 0.5 s of a row's end, the first limb is out of reach and the second in reach in >= 60% of the next second's frames, and the second stays at least a second longer (HARDCODED); such a row cannot be decided as continuing the other limb's touch | Q7: 1 of 2 |
| `bouldering_v8` (Q7) | `tools/video_mcp_workflow_bouldering_v8/`, `run_deepseek_workflow_bouldering_v8.sh` | bouldering_v7 with inside_grip per row: a row that is not resting contact and lies wholly within another same-kind limb's resting-contact row on the object (HARDCODED) cannot be a new touch | **Q7: 2 of 2, FROZEN and assigned** (see its MANIFEST.md) |

## Diagnoses and design notes

- **Boxing**: counting punches is a quick-events problem with actor attribution (which boxer). On the
  held-out VSTAT boxing MCQs, the expanding harness with an RTMPose pose model scored 5/6 against Astra's
  2/6 (bare and fixed were not run on those six).
- **Bouldering**: a hold "used" is not the same as a hold covered in 2D - a foot can occlude a lit hold
  without touching it (raised by the user); a 2D measurement layer cannot settle contact. Needs either
  careful frame review or a 3D/contact cue.
- **Bouldering, why runs undercount touches on one hold**: the camera tilts and climbs during the climb, so a
  hold touched early sits elsewhere in the frame later, and a shoe on a hold covers its light. Runs could not
  tell that the hold under the feet later was one touched earlier. Following each hold through the camera's
  motion makes that identity visible; the agent still decides every touch from the frames.

## Next steps

Exact answers for the near misses; pose-based punch candidates with per-boxer attribution if needed.
