# volleyball_contact_v1 (not frozen)

Built 2026-11-02 as a copy of tilt_box_v1 (FROZEN) plus the contact_ledger family: ball contacts in a volleyball
rally (hits in total, how many players of a team touch the ball or do not, the team order of hits).

- contacts.py: WASB-SBDT ResTrackNetV2 volleyball checkpoint (nttcom/WASB-SBDT, MIT; volleyball_ball_root/adapter.py,
  CPU by default, VR_VBALL_DEVICE=cuda to use a GPU) cached per video content in volleyball_track_cache/
  (VR_VBALL_SHARED_CACHE); camera pan compensated by a RANSAC similarity fit on background corners; candidates =
  velocity changes beyond a chi-square(2) 3-sigma bound scaled by the track's measured scatter, plus every
  undetected stretch.
- workflow.py / server.py: workflow_players, workflow_ball_track, workflow_contact_frames, workflow_contacts;
  answer operations hits | team_touchers | team_non_touchers | contact_sequence | option.
- Protocol: scripts/evaluation/inference/workflow_protocol_volleyball_contact_v1.txt.
- Launcher: scripts/evaluation/run_deepseek_workflow_volleyball_contact_v1.sh.
- Not yet run with an agent.
