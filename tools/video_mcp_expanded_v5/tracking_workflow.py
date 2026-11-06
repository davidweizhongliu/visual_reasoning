import os
import shared
from external_results import GUIDANCE

base = shared.load('tracking_workflow')
VIDEO_TOOLS_INTRO = 'You have source-video inspection, SAM3, D4RT, audio proposals and prepared external models (run on the spans you choose).\n' + GUIDANCE
REASONING_GUARDRAILS = base.REASONING_GUARDRAILS
TRACKING_GUIDANCE = base.TRACKING_GUIDANCE.split('Standard specialists:')[0] + '\nRepair:' + base.TRACKING_GUIDANCE.split('\nRepair:', 1)[1]

# v6 (VR_EVIDENCE_GATE=off): the agent's own final answer is scored, so it ends with its own ANSWER line (an option
# letter for multiple choice, not a returned value), and there are no repair turns to describe.
if os.environ.get('VR_EVIDENCE_GATE', 'on') == 'off':
    TRACKING_GUIDANCE = TRACKING_GUIDANCE.replace(
        'End with exactly its returned ANSWER line.',
        'End with your final ANSWER line; for multiple choice give the option letter.')
    TRACKING_GUIDANCE = TRACKING_GUIDANCE.split('\nRepair:', 1)[0].rstrip() + '\n'
