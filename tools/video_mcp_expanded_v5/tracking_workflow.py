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

# VR_ANSWER_GUIDANCE=general: task-neutral answering guidance. It keeps the external-model guidance, general
# reasoning cautions, a short workflow, the optional-tool overview and the answer line, and drops the guidance
# written for particular counting tasks (pose-based actor series, exact-count procedure, dense-scan/periodicity/
# settled-step counting routes, identity and contact attribution, count_summary fields). Those tools remain
# available and are described by their own tool descriptions. "full" (the default) reproduces v5/v6.
ANSWER_GUIDANCE = os.environ.get('VR_ANSWER_GUIDANCE', 'full')
if ANSWER_GUIDANCE not in {'full', 'general'}:
    raise ValueError('VR_ANSWER_GUIDANCE must be full or general')
if ANSWER_GUIDANCE == 'general':
    _ACTOR = 'To count actions by one person'
    if _ACTOR not in GUIDANCE:
        raise RuntimeError('external_results.GUIDANCE changed; update VR_ANSWER_GUIDANCE=general')
    _gate_off = os.environ.get('VR_EVIDENCE_GATE', 'on') == 'off'
    VIDEO_TOOLS_INTRO = (
        'You have source-video inspection tools, SAM3 segmentation and tracking, D4RT point tracking, audio\n'
        'proposals, and external models prepared for this video (run on the spans you choose). Choose tools to\n'
        'resolve a specific uncertainty. Start with video_info and a source overview. Source frame indices are\n'
        'zero-based; only displayed frames were observed.\n\n'
        + GUIDANCE.split(_ACTOR, 1)[0].rstrip() + '\n\n')
    REASONING_GUARDRAILS = '''Observations and predictions are fallible. Track identity, proximity,
trajectory turns, audio peaks and occlusion alone do not prove a requested event.
An initial state does not locate its cause within the clip. Check boundary frames.
Sparse sampling leaves unknown intervals; keep track of what you have and have not inspected.
Source images can support inference without continuous tracking or perfect certainty.
'''
    TRACKING_GUIDANCE = REASONING_GUARDRAILS + '''
Workflow:
1. question_contract: record what the question asks (target, interval, what decides the
answer) and any genuine ambiguity. Use the question's wording; do not infer an unstated
dataset convention.
2. Investigate with video_frames (overview, sequence, refine or exact frames). Inspect
before, during and after the moments that matter. record_observation stores literal
observations separately from interpretation.
3. resolve_event_candidate records each event, state or measurement the answer depends on,
as included, excluded or uncertain.
4. submit_evidence_answer computes counts, sums, differences or ratios from recorded rows,
or takes a manual answer (multiple choice and other tasks).
Explain coverage, remaining uncertainty and alternative interpretations. ''' + (
        'End with your final ANSWER line; for multiple choice give the option letter.\n' if _gate_off else
        'End with exactly its returned ANSWER line.\n') + '''
Optional tools: track_query proposes kinematic changes, proximity, region crossings
and discontinuities, with short source windows to verify. It does not interpolate
across skipped/hidden frames. D4RT model_3d uses one request reference camera and an
uncalibrated scale. SAM3 centers describe boxes, not stable anatomical points.
video_audio_candidates proposes energy rises; audio may be absent or asynchronous.
SAM3/D4RT jobs are optional. Choose visible seeds in original pixels; await submitted
jobs with their status tool. Use source/overlay inspections to assess drift. Other
tools (dense scans, periodicity, contact views, actor series, settled steps) are
described in their own tool descriptions; use them only when they fit the question.
''' + ('' if _gate_off else '''
Repair: check one decisive premise, inspect its narrow window, revise that row, and
recompute. If no productive check remains, give the best answer and record why further
inspection will not resolve the uncertainty. Do not repeat unchanged evidence reviews.
''')
