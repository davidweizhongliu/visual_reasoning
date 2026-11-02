# Frozen harness variant: tennis_v3 - ASSIGNED harness for train-77 Q62/Q63 (2026-10-31)

tennis_v2 plus: workflow_ball_hits (WASB-SBDT ball track + RTMDet/RTMPose players: hit time, hitter, incoming
ball from the other end, contact side; scene cuts detected automatically), question-blind labelling (--blind),
counts_responses + ball_before, the session-lookup fix for two passes in one workspace, and the import-order fix
that keeps the workflow gate active. Launch (always with --blind):

    bash scripts/evaluation/run_deepseek_workflow_tennis_v3.sh --dataset datasets/fable_test_data --blind --base <tag> --index 62 --index 63

Validation: runs train77_workflow_tennis_t19 and t20 (folders deleted; evidence in
scripts/evaluation/results/analysis/tennis_v3_validation/) answered both questions correctly (2 of 2; audit: no
failures, "review" only for reasoning about the harness's answer line). They ran these tool files with the
evaluator as it was just before the import-order fix, so the old evidence gate ran instead of the workflow
gate; their answers equal those computed from their own recorded verdicts.

Also assigned to Q61 (count of one stroke label; 2026-11-01): runs train77_tennis_v3_more_a and _more_b (--blind,
--workers 1) both answered exactly; every return of the subject was found and labelled consistently with the
diagnostic hand labels, the gate's computed answer equalled the final line, audits had no failures ("review" for
reasoning about the locked label ledger). Evidence in scripts/evaluation/results/analysis/tennis_v3_validation/more_a, more_b.

Tried on Q58 (count of serves; 2026-11-01), NOT assigned: run train77_tennis_v3_q58_a (--blind, --workers 1)
answered exactly (audit: no failures); run q58_b answered wrongly - it excluded a row holding a measured
no-incoming hit from a strip without key frames (excluded rows need none here) - and its audit failed (a web
search from the agent's shell). Serves show in the ball track as hits
with no incoming ball; a rally shot whose incoming ball was barely tracked can look the same and must be rejected
from its key frames.
Evidence in scripts/evaluation/results/analysis/tennis_v3_validation/q58_a/. No tool file changed.

Confirmed with the current evaluator (workflow gate active): runs train77_tennis_v3_c and train77_tennis_v3_d
(2026-10-31, `--workers 1`) answered both questions correctly (4 of 4 answers; the gate's computed answer matched
each final ANSWER; audit: no failures). workflow_ball_hits ran in every label pass. Evidence in
scripts/evaluation/results/analysis/tennis_v3_validation/{c,d}/. Runs train77_tennis_v3_a/b are NOT evidence
against this variant: the login node killed the pose-model process in all their workflow_ball_hits calls (four
concurrent jobs plus another run's load), so they ran without the ball track. Run at most two of these questions
at once.
Known weakness: the blue player's serve (~14 s) was still included in 3 of the 4 label passes of c/d; it did not
change the answers because every included stroke had the same label.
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
    545000f91622b5bc4e56895400ea22dc7d836bb013936d4f89b1dc43542950a1  tools/video_mcp_v2/video.py
    (shared file; was 032871ac5411b02c806ab7b39705415218d3834afae47309a0c0d8239b8768c4 at freezing. Changed
    2026-10-31 22:02: no default duration limit, frame-list timeout scaled with duration. Identical behaviour on
    videos up to 600 s; runs c/d started before the change and some of their sessions used each version.
    Changed 2026-11-01 (d10983055a6f... -> a3837bb4...): the default decode timeout of a loaded video is
    max(30 s, frame count / 50), so long videos can be decoded; unchanged at 30 s for the 737-frame tennis video.)
    Changed 2026-11-01 (a3837bb4... -> 545000f9...): frames are decoded after seeking near them and picked by
    presentation time instead of counting from the first frame (identical frames, verified pixel for pixel on all
    39 train-77 videos and 10 Video-Index videos; dense_scan, change_events, motion, periodicity,
    prediction_overlay, sam3_inspect, d4rt_results and d4rt_inference use the same helper).
