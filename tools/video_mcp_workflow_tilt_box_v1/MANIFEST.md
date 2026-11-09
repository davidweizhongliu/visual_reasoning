# tilt_box_v1 (FROZEN)

Frozen 2026-11-02 after solving its target question reproducibly (2 of 2 runs). Do not edit; make tilt_box_v2 for any change.

- Lineage: tennis_bounce_v1 plus the tilt_ledger family (box.py; workflow_object_start, workflow_box_pose,
  workflow_tilt_frames, workflow_tilts; protocol scripts/evaluation/inference/workflow_protocol_tilt_box_v1.txt).
- Launcher: scripts/evaluation/run_deepseek_workflow_tilt_box_v1.sh.
- Known weakness: setting the box down after being held reads as a near-edge tilt in the pose measurement; the
  agent may record it as a tilt.
