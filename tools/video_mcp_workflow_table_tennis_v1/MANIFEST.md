# Frozen harness variant: table_tennis_v1 - ASSIGNED harness for train-77 Q57 (2026-11-01)

tennis_v3 plus: table-tennis shots in workflow_ball_hits (ball_hits.shots: flights of the ball along the table's
long axis; a shot starts every flight - the first visible one and every reversal; the hitter is the player-sized
person behind the flight's start; the last shot is marked, how it ends is not judged), and the decisive_event family
(workflow_decide: the asked event's row, key frames at its decisive moment, the actor seen, the outcome seen after it
from at least 3 frames, the option, and a reason for every other row; a later measured shot needs a reason;
workflow_answer operation choice). Launch:

    bash scripts/evaluation/run_deepseek_workflow_table_tennis_v1.sh --dataset datasets/fable_test_data --base <tag> --index 57 --workers 1

Validation: runs train77_tt_v1_a and train77_tt_v1_b both answered correctly; in both the gate's computed answer
equalled the final line. Evidence in scripts/evaluation/results/analysis/table_tennis_v1_validation/{a,b}/.
Audits: no failures, "review" in both. Known weaknesses (accepted for now, to fix in a later variant):
- Neither run observed how the asked shot ended; both decided from the measured shot order (the only shot not
  answered by the opponent), and run b's reasoning also leaned on the question's premise ("review": answer-key
  reasoning). outcome_seen is free text; a later variant should record it as a category checked against the track.
- A long motion burst merges several shots into one candidate row; run a re-ran workflow_candidates without the
  change-event analysis to separate them. Rows should be split at measured shots.
- The agent's shell has network access (as in all --shell launchers); the audit is the only guard.
Shared code not copied: tools/video_mcp_v2 (video.py and event_strips.py hashed below), tools/video_mcp_expanded,
the RTMPose and WASB model builds (jobs 003eff1080f8... and 135214280d9f...).

## sha256
    61619d92f6391dcef9e4685b16638bfc5608cad25cd1c2d73c68807d55a8f998  tools/video_mcp_workflow_table_tennis_v1/ball_hits.py
    231393e7a965e75954b89d7935b5b035c0704d4cd700bbb86b30c4534433c733  tools/video_mcp_workflow_table_tennis_v1/evidence_repair.py
    66ffdf7b6a5d615aaae92e812df2c6bd0fde9712868c71fd7e48256215417ead  tools/video_mcp_workflow_table_tennis_v1/pose_side.py
    15c2adb9d754b92fd6b4e84b549f0969cbd2efd426a66bde21745e9240ac2cae  tools/video_mcp_workflow_table_tennis_v1/server.py
    2929e0058eaa762ff0b6c9cfbfadc19587861c2cff6d6dd0a02f52be18cb50de  tools/video_mcp_workflow_table_tennis_v1/subject_motion.py
    9b83274d98b7bb1bd708fcf47edd896c1d380807c6c6e457a401280e5ab2d431  tools/video_mcp_workflow_table_tennis_v1/test_table_tennis.py
    c745d9087af05e4a127ef24210413f888de5cdfe0b6f4b3f5f122c595063e47f  tools/video_mcp_workflow_table_tennis_v1/test_workflow.py
    5c79db75deb046194a6d56763b63d15d4cdc82d49eda62be2d9ad80714cc4d36  tools/video_mcp_workflow_table_tennis_v1/workflow.py
    ef78667fb71b6fece58c8bcc88d94ebe7c4e150e9c0beabb445889341b13a47b  tools/video_mcp_workflow_table_tennis_v1/ball_model_root/adapter.py
    6f13fab9585a68e383a1c949b339531473c56ae4c6a09d6c61d29bc56ef13350  tools/video_mcp_workflow_table_tennis_v1/pose_model_root/adapter.py
    c515fa14a34de56a86a0ff8e7332cc3921419741ee7a85f0d5fc5ad37abc132c  scripts/evaluation/inference/workflow_protocol_table_tennis_v1.txt
    401e20c075ec6577a41a4eac8342372743b79f4591934908c25884b54fbd762f  scripts/evaluation/inference/agent_evaluation_v2_workflow_table_tennis_v1.py
    f3742054ec199b35e4e778423707cc41c295a385bed72f15de09ac92ffe09909  scripts/evaluation/inference/expanded_evaluation_workflow_table_tennis_v1.py
    fa0b98d4e14d6573b8c9e3f701804dea67a64fb3643be166d4cd025e2958def2  scripts/evaluation/run_deepseek_workflow_table_tennis_v1.sh
    545000f91622b5bc4e56895400ea22dc7d836bb013936d4f89b1dc43542950a1  tools/video_mcp_v2/video.py
    Changed 2026-11-01 (a3837bb4... -> 545000f9...): frames are decoded after seeking near them and picked by
    presentation time instead of counting from the first frame (identical frames, verified pixel for pixel on all
    39 train-77 videos and 10 Video-Index videos; dense_scan, change_events, motion, periodicity,
    prediction_overlay, sam3_inspect, d4rt_results and d4rt_inference use the same helper).
    cf8f868188e8ef04ebcdbb8f78ab5a830b320dab0686124167d0c2e948b95d78  tools/video_mcp_v2/event_strips.py
