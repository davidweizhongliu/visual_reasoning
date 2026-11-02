# Frozen harness variant: tennis_v5 - ASSIGNED harness for train-77 Q58 (2026-11-01)

tennis_v4 (tennis_v3 plus: candidate rows split between measured hits; a row holding a measured hit is excluded only
with key frames at that hit; when the counted actions are not responses, excluding a hit with no incoming ball needs
start_of_play_reason; no web from the agent's shell - HTTP(S) proxied to a closed port except the DeepSeek API and
npm) plus measured starts of play: workflow_ball_hits reports per hit start_of_play.first_hit_since_cut (no hit by
anyone measured since the last scene cut or the start, so nothing could have been returned) and start_of_play.toss
(the ball held nearly still above the hitter's head in the 0.8 s before contact). Such a hit with no incoming ball is
neither counted as a response nor dropped from a count of starts of play unless the opponent's earlier hit (after the
cut) is shown in key frames; another player's start of play is excluded with actor_is_subject false. Launch:

    bash scripts/evaluation/run_deepseek_workflow_tennis_v5.sh --dataset datasets/fable_test_data --blind --base <tag> --index 58 --workers 1

Validation: runs train77_tennis_v5_q58_a and train77_tennis_v5_q58_b (run concurrently) both answered correctly;
in both the gate's computed answer equalled the final line and the counted events were exactly the measured starts
of play, each with key frames. Audits: no failures; "review" for reasoning about the label format and, in run a, one
passage speculating about the likely answer (the count came from its verdicts). Evidence in
scripts/evaluation/results/analysis/tennis_v5_validation/{a,b}/.
Background: tennis_v3 and tennis_v4 each got Q58 right in 1 of 2 runs; the failing runs read a serve's toss
(seen from a high camera, a descending toss looks like a ball arriving from the far court) as a return.
Shared code not copied: tools/video_mcp_v2 (hashed files below), tools/video_mcp_expanded, the RTMPose and WASB model
builds (jobs 003eff1080f8... and 135214280d9f...).

## sha256
    0576349154b95f0408b99d484ddc190045d485400b23da2bdc0df1f1db986003  tools/video_mcp_workflow_tennis_v5/ball_hits.py
    231393e7a965e75954b89d7935b5b035c0704d4cd700bbb86b30c4534433c733  tools/video_mcp_workflow_tennis_v5/evidence_repair.py
    66ffdf7b6a5d615aaae92e812df2c6bd0fde9712868c71fd7e48256215417ead  tools/video_mcp_workflow_tennis_v5/pose_side.py
    673f832f9f20870d0a47b8f633148ee4966b3b2874feb9d28d9015f2d624d751  tools/video_mcp_workflow_tennis_v5/server.py
    2929e0058eaa762ff0b6c9cfbfadc19587861c2cff6d6dd0a02f52be18cb50de  tools/video_mcp_workflow_tennis_v5/subject_motion.py
    5f83b05483d0841df13b634d7990aab0bc0c99674fdaaa2d850f6fe643d36e8a  tools/video_mcp_workflow_tennis_v5/test_tennis_v4.py
    c02224cad18177600f4fa8f505fce398547be0e29495f4ded2c5cffa5da31083  tools/video_mcp_workflow_tennis_v5/test_tennis_v5.py
    c745d9087af05e4a127ef24210413f888de5cdfe0b6f4b3f5f122c595063e47f  tools/video_mcp_workflow_tennis_v5/test_workflow.py
    ba49438645186e0fceb010dbc6b36b1983099e357fd230d9dd77b1c319dadd2e  tools/video_mcp_workflow_tennis_v5/workflow.py
    ef78667fb71b6fece58c8bcc88d94ebe7c4e150e9c0beabb445889341b13a47b  tools/video_mcp_workflow_tennis_v5/ball_model_root/adapter.py
    6f13fab9585a68e383a1c949b339531473c56ae4c6a09d6c61d29bc56ef13350  tools/video_mcp_workflow_tennis_v5/pose_model_root/adapter.py
    4545ca1b7dec1f5efbf6347fe1cd3cc2c8ab5445fdc4eaf4bf1335e42ed08390  scripts/evaluation/inference/workflow_protocol_tennis_v5.txt
    ad68671cd484fa012fb2e8999df4f004a6ca6f3fd1ae2389a5be60500ddd65d7  scripts/evaluation/inference/agent_evaluation_v2_workflow_tennis_v5.py
    cf39ca202e684f300670d737c5e69f2d93a412ccea7ffe1d1836a6a7ffe24b9f  scripts/evaluation/inference/expanded_evaluation_workflow_tennis_v5.py
    1955f7821f5b75d7eea4be3644bc00c6c81dd3cef298851f47c7d7bf52e581dd  scripts/evaluation/run_deepseek_workflow_tennis_v5.sh
    545000f91622b5bc4e56895400ea22dc7d836bb013936d4f89b1dc43542950a1  tools/video_mcp_v2/video.py
    cf8f868188e8ef04ebcdbb8f78ab5a830b320dab0686124167d0c2e948b95d78  tools/video_mcp_v2/event_strips.py
    bda63efc8f8646df87e03d07040680c0bb098f9d1e1443a72361b07fe03d23db  tools/video_mcp_v2/dense_scan.py
    c0e966e8ae4925fa9a62bbdf39c7370313f4da4d1419a3acd843514b9500e76a  tools/video_mcp_v2/change_events.py
