# Frozen harness variant: tennis_v1 (do not edit; make a new variant instead)

Exact configuration of runs train77_workflow_tennis_t11 / t12 (started 2026-10-31 02:48:09), copied
unchanged on 2026-10-31. Questions: train-77 Q62, Q63 (tennis-0001-pt1). Launch:

    bash scripts/evaluation/run_deepseek_workflow_tennis_v1.sh --dataset datasets/fable_test_data --base <tag> --index 62 --index 63

Results so far: t11 both wrong, t12 both right. Coverage needs >=2 of 3.
Shared code NOT copied (still live, may change): tools/video_mcp_v2/*, tools/video_mcp_expanded/*,
tools/video_mcp_v2/.venv, the RTMPose build referenced by pose_side.py.

## sha256
    497c6f1f30d0e7b3d60b2cd1d004022a0ea2716bc503a4f668f82996334509e5  tools/video_mcp_workflow_tennis_v1/evidence_repair.py
    66ffdf7b6a5d615aaae92e812df2c6bd0fde9712868c71fd7e48256215417ead  tools/video_mcp_workflow_tennis_v1/pose_side.py
    b094ec6a65b7d6e1de8845df2a0396c2861aee0be41dd07e0c25ddd6c420aed6  tools/video_mcp_workflow_tennis_v1/server.py
    d5ca23980fdf74b1cb140874fe6aeb45aaf3c85369dd7d0cd357047ba871f122  tools/video_mcp_workflow_tennis_v1/test_workflow.py
    2b175879da0d0259b620a7adc6b736526738735b2e504717d744e268d1d7b02d  tools/video_mcp_workflow_tennis_v1/workflow.py
    9f15a09970299fbfb15e0cc7fa92a6a8ec49ba8b815332bad5cabf41d72ffe2e  scripts/evaluation/inference/workflow_protocol_tennis_v1.txt
    eb563b9068d2a1fc8f2b1d19911d4146761a43f2e181342b6bc93793fc7e5300  scripts/evaluation/inference/agent_evaluation_v2_workflow_tennis_v1.py
    b3f37e28581ecf89207461cc2251135996f487a208065ede1ad5859c9bddf1e7  scripts/evaluation/inference/expanded_evaluation_workflow_tennis_v1.py
    424e78cc63564efd8c0c1c3307209c67e80c5099a63a9cf67aba04dea583828e  scripts/evaluation/run_deepseek_workflow_tennis_v1.sh
    cf8f868188e8ef04ebcdbb8f78ab5a830b320dab0686124167d0c2e948b95d78  tools/video_mcp_v2/event_strips.py
    032871ac5411b02c806ab7b39705415218d3834afae47309a0c0d8239b8768c4  tools/video_mcp_v2/video.py
