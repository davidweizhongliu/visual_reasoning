import shared
from external_results import GUIDANCE

base = shared.load('tracking_workflow')
VIDEO_TOOLS_INTRO = 'You have source-video inspection, SAM3, D4RT, audio proposals and prepared external models (run on the spans you choose).\n' + GUIDANCE
REASONING_GUARDRAILS = base.REASONING_GUARDRAILS
TRACKING_GUIDANCE = base.TRACKING_GUIDANCE.split('Standard specialists:')[0] + '\nRepair:' + base.TRACKING_GUIDANCE.split('\nRepair:', 1)[1]
