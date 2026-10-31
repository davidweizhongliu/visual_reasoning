# Frozen harness variant: tennis_v3 (CANDIDATE - frozen 2026-10-31 before its first clean runs t19/t20)

tennis_v2 plus: workflow_ball_hits (WASB-SBDT ball track + RTMDet/RTMPose players: hit time, hitter, incoming
ball from the other end, contact side; scene cuts detected automatically), question-blind labelling (--blind),
counts_responses + ball_before, the session-lookup fix for two passes in one workspace, and the import-order fix
that keeps the workflow gate active. Launch (always with --blind):

    bash scripts/evaluation/run_deepseek_workflow_tennis_v3.sh --dataset datasets/fable_test_data --blind --base <tag> --index 62 --index 63

Not yet validated: promote to "frozen" only after >=2 of 3 clean runs answer both questions correctly.
Shared code not copied: tools/video_mcp_v2, tools/video_mcp_expanded, the RTMPose and WASB model builds.

## sha256
    739bdd147c6e279513b64ad60624dffe236ee123486686c746ca653085dd8f55  tools/video_mcp_workflow_tennis_v3/ball_hits.py
    231393e7a965e75954b89d7935b5b035c0704d4cd700bbb86b30c4534433c733  tools/video_mcp_workflow_tennis_v3/evidence_repair.py
    66ffdf7b6a5d615aaae92e812df2c6bd0fde9712868c71fd7e48256215417ead  tools/video_mcp_workflow_tennis_v3/pose_side.py
    7c228695d59c1a688f886ae24fa9912c894ed3283fc9953feadd3775327a3759  tools/video_mcp_workflow_tennis_v3/server.py
    2929e0058eaa762ff0b6c9cfbfadc19587861c2cff6d6dd0a02f52be18cb50de  tools/video_mcp_workflow_tennis_v3/subject_motion.py
    c745d9087af05e4a127ef24210413f888de5cdfe0b6f4b3f5f122c595063e47f  tools/video_mcp_workflow_tennis_v3/test_workflow.py
    e9fbab128295457e0cb54c921ef38acf76177ee35aada2c7f00139c3718ac9ea  tools/video_mcp_workflow_tennis_v3/workflow.py
    55f8e1f3a685967cbfeae7745f1b6eab947a7e0ee584027e648821bbd4ef3343  scripts/evaluation/inference/workflow_protocol_tennis_v3.txt
    be9bbef34d0690c831a486ed5f24d0fe2af204a85a9d604c9a43cf781d423513  scripts/evaluation/inference/agent_evaluation_v2_workflow_tennis_v3.py
    e2032b91b048e3705e5d25653a0d594e0c79e9b95a9c20e80df1847ffc32b682  scripts/evaluation/inference/expanded_evaluation_workflow_tennis_v3.py
    1399588e7daef3a37213cd8a23b9686518538a294724ca6c350dfda6f8c93516  scripts/evaluation/run_deepseek_workflow_tennis_v3.sh
    cf8f868188e8ef04ebcdbb8f78ab5a830b320dab0686124167d0c2e948b95d78  tools/video_mcp_v2/event_strips.py
    032871ac5411b02c806ab7b39705415218d3834afae47309a0c0d8239b8768c4  tools/video_mcp_v2/video.py
