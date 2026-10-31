# Frozen harness variant: tennis_v2 (do not edit; make a new variant instead)

Exact configuration of runs train77_workflow_tennis_t13 / t14 (started 2026-10-31 14:08:58): tennis_v1 plus
per-event actor_facing + contact_side_image converted to the actor's own side, side_labels in own terms,
optional pose measurement. Launch: bash scripts/evaluation/run_deepseek_workflow_tennis_v2.sh --dataset
datasets/fable_test_data --base <tag> --index 62 --index 63

Results: t13 Q62 right / Q63 wrong, t14 Q62 right / Q63 wrong. Shared code not copied: tools/video_mcp_v2,
tools/video_mcp_expanded, the RTMPose build.

## sha256
    497c6f1f30d0e7b3d60b2cd1d004022a0ea2716bc503a4f668f82996334509e5  tools/video_mcp_workflow_tennis_v2/evidence_repair.py
    66ffdf7b6a5d615aaae92e812df2c6bd0fde9712868c71fd7e48256215417ead  tools/video_mcp_workflow_tennis_v2/pose_side.py
    085db3bfc0b5e20872852933fab3fc693c0705ba0c2097dfa66c2e3d3f7ae6d1  tools/video_mcp_workflow_tennis_v2/server.py
    6264c86a3a1cc707719b8def692f84747e24ef4408e8d116ef53c2e9d2014e20  tools/video_mcp_workflow_tennis_v2/test_workflow.py
    0f8f456c264228485ca88842cc1de661ff765564cd57a4960e076dfdf44a7f7d  tools/video_mcp_workflow_tennis_v2/workflow.py
    bfaf433c38cfb7b7d49c83dc8f663cb14312ec95b753ffebb353c416748c9543  scripts/evaluation/inference/workflow_protocol_tennis_v2.txt
    d7a569049c94e216328b1b1cf646ac82eae48f5fcbd2cbd14170166031dd5cde  scripts/evaluation/inference/agent_evaluation_v2_workflow_tennis_v2.py
    f9e4202be6d2a7bb67d380fb7a7e626b83bd0deca715b3ae0936c6b6bab7dc04  scripts/evaluation/inference/expanded_evaluation_workflow_tennis_v2.py
    07ac4ef418b044310505bd9af4a849f6c5ceb94c96ab1be4e0f6d45040e7463f  scripts/evaluation/run_deepseek_workflow_tennis_v2.sh
