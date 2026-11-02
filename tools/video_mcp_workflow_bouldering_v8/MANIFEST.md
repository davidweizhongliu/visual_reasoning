# Frozen harness variant: bouldering_v8 - ASSIGNED harness for train-77 Q7 (2026-11-02)

The contact_ledger family (touches of hands and feet on fixed objects): the agent marks each lit hold; holds are
followed through the moving camera (chained homographies); RTMPose limb points propose candidate rows; the agent
decides each row from drawn native frames with a magnified clear-versus-now inset and the hold's outline. Measured
constraints, HARDCODED and fitted on the Q7 clip with the operator's approval:
- resting_contact (v6): outline covered >= 0.2, limb speed relative to the hold <= 1.5 shin lengths/s, row >= 1 s:
  the row cannot be "no touch";
- handover_from (v7): another limb of the same kind takes the hold over as the first leaves: a new touch, not a
  continuation;
- inside_grip (v8): a brief, non-resting row wholly within another same-kind limb's resting grip cannot be a new
  touch.
Launch:

    bash scripts/evaluation/run_deepseek_workflow_bouldering_v8.sh --dataset datasets/fable_test_data --base <tag> --index 7 --workers 1

Validation: train77_bouldering_v8_q7_a and _b both answered correctly, and the touches they counted matched
the operator's review of the video (as did bouldering_v7 run a). Run b's verdicts were the agent's own; in run
a one touch was kept only because the measured rules refused the agent's other verdicts for that row. Audits:
no failures; run b "review" for an aside about cropping with ffmpeg.
Evidence in scripts/evaluation/results/analysis/bouldering_v8_validation/{a,b,v7_a}/.
Shared code not copied: tools/video_mcp_v2 (video.py hashed below), the RTMPose build behind pose_model_root.

## sha256
    b03b8ca283ceb028d74af9ee3775b60a6720f23dec0d941f00452e2cab54db68  tools/video_mcp_workflow_bouldering_v8/ball_hits.py
    ef78667fb71b6fece58c8bcc88d94ebe7c4e150e9c0beabb445889341b13a47b  tools/video_mcp_workflow_bouldering_v8/ball_model_root/adapter.py
    231393e7a965e75954b89d7935b5b035c0704d4cd700bbb86b30c4534433c733  tools/video_mcp_workflow_bouldering_v8/evidence_repair.py
    f499c7e883111977f3a0f4db18e9c84f93d8e40fe4c6fe04fee16749e72187ad  tools/video_mcp_workflow_bouldering_v8/holds.py
    6f13fab9585a68e383a1c949b339531473c56ae4c6a09d6c61d29bc56ef13350  tools/video_mcp_workflow_bouldering_v8/pose_model_root/adapter.py
    66ffdf7b6a5d615aaae92e812df2c6bd0fde9712868c71fd7e48256215417ead  tools/video_mcp_workflow_bouldering_v8/pose_side.py
    86d8146d6b45d4ca04d73950ccf7733da52d970112b06f893dc1d9f1cafee099  tools/video_mcp_workflow_bouldering_v8/server.py
    2929e0058eaa762ff0b6c9cfbfadc19587861c2cff6d6dd0a02f52be18cb50de  tools/video_mcp_workflow_bouldering_v8/subject_motion.py
    ebb154ffc298d7ec788b3f3aec17f872005ac6c9ec86850fb441a27abae1d89a  tools/video_mcp_workflow_bouldering_v8/test_bouldering_v1.py
    99e68d6d4c2bb94c073c1908c20cfc6630fe9ede84fc579ee5062554a0979ac3  tools/video_mcp_workflow_bouldering_v8/test_bouldering_v2.py
    da4dc55554bed33ce7445813df55d70f1dd24f153e6bf88cf42df581bed957b5  tools/video_mcp_workflow_bouldering_v8/test_bouldering_v3.py
    8a8bacea4a7ca2440351d10a703688794e2ab0471d56b837916317edaf3c8caf  tools/video_mcp_workflow_bouldering_v8/test_bouldering_v4.py
    e6ffcb901e13fbe7a4fc41072f40298e10885575813a0af6ceea55e4bc1e7164  tools/video_mcp_workflow_bouldering_v8/test_bouldering_v5.py
    1e1957aab4714882d9e50a79ace651ce7febb95f2c8d92eb10f1978e9da6e1ca  tools/video_mcp_workflow_bouldering_v8/test_bouldering_v6.py
    1fbc5a9608dede3dcdeccd8f62584443287326cbc95d3cddbff87dc5d030f290  tools/video_mcp_workflow_bouldering_v8/test_bouldering_v7.py
    4e43ceb77ca0c18f995de7836372d7ce6465dfc2548647af20112d4a470d38da  tools/video_mcp_workflow_bouldering_v8/test_bouldering_v8.py
    8b8a081d93e76099086257eb1aa1dec424594a4a0a8938e43b66da459f1c285e  tools/video_mcp_workflow_bouldering_v8/test_workflow.py
    c1bf4cad447a83ec0a7a1d21b4df7ca06bae8992c0d77caf3306473592eeda38  tools/video_mcp_workflow_bouldering_v8/workflow.py
    6753001b05eae6d3ce03b9f339ec8f7eb879291875e55610610892ec4e76bb17  scripts/evaluation/inference/workflow_protocol_bouldering_v8.txt
    c9a0b6ca3519da8fbf63c41c3b059e768247f080df1196e4931717c44ad573d5  scripts/evaluation/inference/agent_evaluation_v2_workflow_bouldering_v8.py
    cd43a65557ae733baaca38b0025486587aa5eb4abf72358695be2b73d2ec1042  scripts/evaluation/inference/expanded_evaluation_workflow_bouldering_v8.py
    6313c3dde1530432c8f57a3d9d833f01318a6e50b3383dc305f45d153d9e5504  scripts/evaluation/run_deepseek_workflow_bouldering_v8.sh
    545000f91622b5bc4e56895400ea22dc7d836bb013936d4f89b1dc43542950a1  tools/video_mcp_v2/video.py
