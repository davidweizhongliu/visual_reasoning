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
if ANSWER_GUIDANCE not in {'full', 'general', 'tools'}:
    raise ValueError('VR_ANSWER_GUIDANCE must be full, general or tools')


def _between(text, start, end=None):
    """The part of text from marker start up to marker end (or the end); both markers must exist."""
    if start not in text or (end and end not in text.split(start, 1)[1]):
        raise RuntimeError(f'v5 guidance changed; update tracking_workflow procedures ({start!r}..{end!r})')
    part = start + text.split(start, 1)[1]
    return (part.split(end, 1)[0] if end else part).strip() + '\n'


# v7 (VR_ANSWER_GUIDANCE=tools): the v5 answering guidance, unchanged in wording, moved out of the prompt into tools.
# Each PROCEDURES entry is returned by a procedure_<name> tool (server.py) when the agent decides its question is of
# that kind; the prompt only lists the procedures. Built from the full v5 text above (gate-off form when the evidence
# gate is off), so the procedures say exactly what v5's prompt said.
_ACTOR = 'To count actions by one person'
_FULL = TRACKING_GUIDANCE
PROCEDURES = {
    'counting': ('Use this procedure to count events, actions, repetitions, laps or distinct entities.\n\n'
                 + _between(_FULL, 'Counting: the goal is the EXACT count', 'An attempted action is not a contact')
                 + '\n' + _between(_FULL, 'For counts, include answer_support.count_summary', '\nWorkflow:')
                 + '\nRecord candidates and compute the total with the evidence-ledger tools (procedure_evidence_ledger).'),
    'contact_attribution': ('Use this procedure to decide whether, when, or by whom an object was touched, hit or '
                            'caught.\n\n' + _between(_FULL, 'An attempted action is not a contact',
                                                     'For counts, include answer_support.count_summary')),
    'evidence_ledger': (_FULL.split('Counting: the goal is the EXACT count', 1)[0].strip() + '\n\n'
                        + _between(_FULL, 'Workflow:', 'Optional tools:')),
    'external_models': GUIDANCE.split(_ACTOR, 1)[0].strip() + '\n',
    'actor_actions': _ACTOR + GUIDANCE.split(_ACTOR, 1)[1],
    'optional_tools': _between(_FULL, 'Optional tools:'),
}
# One line per procedure: the prompt's list entry and (server.py) the tool's description.
PROCEDURE_LINES = {
    'counting': 'counting events, actions, repetitions, laps or distinct entities.',
    'contact_attribution': 'whether, when or by whom something was touched, hit or caught.',
    'actor_actions': "counting one person's actions with a prepared pose model.",
    'evidence_ledger': 'recording observations and events, and computing an answer from them.',
    'external_models': 'using the models prepared for this video.',
    'optional_tools': 'notes on tracking, 3D points, kinematic queries and audio proposals.',
}

# v7 variants (VR_PROCEDURE_SET), general procedures written once, never for one question or benchmark:
#   v5       (default) only v5's guidance above.
#   measure  + three measurement procedures distilled from what v5's research briefs did when they helped
#              (enumerating every occurrence, whole-clip state timelines, signed motion measurement).
#   plan     + the agent writes its own measurement plan in the research brief's structure, from its own viewing.
#   inspect  measure + close-inspection tools (video_referent_view, video_compare_extent; referent_view.py) and a
#              spatial-relations procedure; inventory and find_occurrences point at the referent view.
#   inspect2 inspect + the HSS-44 fixes (2026-11-08): a hypothesis ledger whose rejections need a full-rate check
#              (check_hypothesis), video_activity_timeline (every frame, spikes), video_people_map (numbered people,
#              motion against the local background, posture), viewpoint and intent procedures, and a rule against
#              reasoning about how the question was generated.
PROCEDURE_SET = os.environ.get('VR_PROCEDURE_SET', 'v5')
#   planonly v5's answering unchanged plus a required self-written plan (record_plan) after a brief overview.
if PROCEDURE_SET not in {'v5', 'measure', 'plan', 'inspect', 'inspect2', 'planonly'}:
    raise ValueError('VR_PROCEDURE_SET must be v5, measure, plan, inspect, inspect2 or planonly')
INSPECT_SETS = ('inspect', 'inspect2')
# VR_MEASURE_TOOLS=1 (v5/v9 answering): offer video_referent_view, video_depth and video_compare_extent as optional
# tools with one prompt line, and no procedures or gates. On HSS-44 (GPT, inspect2) measured ratios and depth were
# behind the q2 and q187 gains; the rest of inspect2 was not.
MEASURE_TOOLS = os.environ.get('VR_MEASURE_TOOLS', '0') == '1'
if MEASURE_TOOLS and PROCEDURE_SET != 'v5':
    raise ValueError('VR_MEASURE_TOOLS=1 is for VR_PROCEDURE_SET=v5; inspect sets already include these tools')
MEASURE_PROCEDURES = {
    'find_occurrences': ('which moment, object or person the question refers to when it may occur or appear more '
                         'than once.', """Use this when the question refers to an event, action, object or person that may occur
or appear more than once, or when you must find the moment the question means.
1. Scan the whole clip, not only the first plausible moment: video_dense_scan or video_frames overview over the
   full duration (crop with roi when the subject is small).
2. List every candidate occurrence with its start and end frames and what distinguishes it (who, where, what
   happens, what comes before and after).
3. Decide which occurrence or occurrences the question's wording refers to, and state why each other candidate
   does or does not match.
4. Only then analyse the chosen interval closely (sequences, exact frames, tracking, prepared models).
If more than one candidate fits the wording, check whether the answer differs between them and say so.
"""),
    'state_timeline': ('whether something ever happens or changes, how long a state lasts, or what state something is '
                       'in at a given moment.', """Use this for questions about whether something ever happens or changes (appears,
disappears, is covered, leaves the view, returns, touches, separates, changes shape or colour), how long a state
lasts, or what state something is in at a given moment.
1. Define each state in visual terms (what must and must not be visible), and note every reasonable reading of
   the question's terms.
2. Follow the object through the whole clip. Locate possible changes with dense scans, then confirm each one on
   exact frames before and after it. Record every change frame.
3. Separate real state changes from imaging effects: motion blur, compression artefacts, a passing hand or
   body, a cut or a camera move.
4. Write the timeline: the state in each interval, the change frames, and durations in seconds (frames / fps).
5. Answer from the timeline. If the answer depends on how a term is read, give the frames that decide it under
   each reading and choose the reading the question's wording supports.
"""),
    'motion_measurement': ('how the camera, a vehicle, a drone, a person or an object moves: direction, turns, pans, '
                           'tilts, zoom, speed or path.', """Use this for questions about how the camera, a vehicle, a drone, a person or an object
moves: direction, turns, pans, tilts, zoom, speed or path.
1. Fix the sign convention before measuring. Image x points right and y points down. When the whole scene shifts
   right in the image, the camera is turning or moving left; when it shifts down, the camera is tilting up; when
   it expands from a point, the camera moves toward that point or zooms in.
2. Separate rotation from translation: distant structures move almost only with rotation, while near objects
   also shift with translation (parallax). Use the distant structures to judge turning.
3. Measure segment by segment over the whole relevant interval: feature matching or optical flow in the shell,
   a prepared flow, pose or reconstruction model, or exact-frame comparisons of named landmarks.
4. Report each segment (direction, rough size, start and end frames) and the net change over the interval.
   Distinguish brief wobbles and corrections from sustained turns.
5. Before answering, check the sign once more on two adjacent frames with a named landmark. If two methods
   disagree, find out why before trusting either.
"""),
    'option_check': ('choosing between answer options: testing each option against your own observations.',
                     """Use this before choosing among answer options.
1. Fix the decision rule before looking for the answer, in the question's own terms: what observation would make
   each option true (for example, what "main", "first", "began", "after" or "most" means here, and which moment or
   interval the question covers). Do not make it stricter than the wording.
2. Break each option into its claims (who, what, where, when, how many, in what order) and mark each claim
   supported, contradicted or unresolved, citing the frames, transcript lines or measurements behind it.
3. Rule an option out only when your own evidence contradicts it. An option is not wrong because it is loosely
   worded, describes the scene at a different level of detail, or omits something; if two options both fit,
   compare them directly and choose the one the evidence fits better.
4. Never choose an option that your own observations contradict, and do not let one vivid moment override what
   most of the evidence shows.
5. If no option is fully supported, choose the best-supported one and say which claims remain unresolved.
"""),
    'inventory': ('finding what appears in the clip (objects, animals, people, places), and checking where it ends '
                  'relative to where it began.', """Use this for questions about what appears, who is present, how
someone or something looks or feels, or where the camera ends up relative to earlier places.
1. Sweep the whole clip at a resolution where small things are legible: video_dense_scan pages with enough
   tiles per second to catch brief appearances (crop with roi), and native-resolution crops (zoom) where details
   are small. Do not rely on a few small overview tiles.
2. Write an inventory with times: each object, animal, person or place that appears, with first and last frames.
3. For people or characters the question names, crop and enlarge that referent itself (face, hands, posture)
   at the relevant moments, not bystanders or the surrounding crowd.
4. For where the clip ends, inspect the final seconds densely and match their landmarks (signs, furniture,
   doors, colours) against earlier frames to decide whether the end revisits an earlier place.
5. Test each claim of the question or options against the inventory: present, absent, or not determinable.
"""),
    'text_timeline': ('reading text in the video (signs, addresses, labels, screens, captions) and using it to '
                      'locate places or follow a route.', """Use this when visible text could identify a place, an
object, a time, a direction of travel or an event.
1. Collect text across the whole relevant interval, not one frame: if external_model_catalog lists an OCR model,
   query or rerun it on the span; otherwise run tesseract in the shell on enlarged crops (upscale 2-4x, convert
   to grayscale, increase contrast or binarise; try several page-segmentation modes).
2. Read uncertain text by eye on native-resolution crops of several frames; record only what you can read.
3. Build a timeline: frame, text, where it is in the image (left or right side, near or far).
4. Use the order of readings to infer movement: increasing or decreasing street numbers or names, the side on
   which a sign passes, what appears ahead versus behind at the end.
5. State which readings decide the answer and which remain illegible.
"""),
}
PLAN_PROCEDURES = {
    'measurement_plan': ('planning how to establish what decides the answer, before investigating.',
                         """Use this before investigating a question whose answer depends on what can be observed or
measured in the video. Write a short plan from your own viewing; do not assume names or interpretations you have
not checked.
1. What decides the answer: the specific observation or measurement (a quantity, state, time, order, direction
   or identity), stated in visual terms.
2. The referents: which objects, people or events the question means. Find all candidates in the clip, not only
   the first match, and say how you will confirm the right one.
3. Two independent routes to establish it (for example: exact frames by eye, a measurement in the shell, a
   tracking job, a prepared model), easier first.
4. How each route could fail here (occlusion, blur, sampling gaps, camera motion, wrong referent) and the check
   you will apply to its result.
5. How the options differ: which observation would separate them. Do not demand more of an option than its
   wording says; rule an option out only with evidence against it, and compare the remaining options with each
   other.
Then carry out the plan, revise it when the frames contradict it, and answer from what you established.
"""),
}
SPATIAL_PROCEDURES = {
    'physical_reasoning': ('predicting or explaining physical behaviour: what would happen if something changed, '
                           'whether something would tip, fall, hold or move, and why something moves as it does.',
                           """Use this for questions such as "what would happen if ... stopped / let go / were
removed", "would it tip or fall", "what holds it", or "why does it move faster or slower".
1. List the forces and supports acting on the object: what holds it up, where it is attached or rests, where its
   weight is likely concentrated, and every person, tool or object touching it. For anything that could fall,
   swing or be hit, list EVERY possible target of the named kind (including ones on vehicles or in the background)
   and place each in depth: being next to each other in the image does not mean being close. Use where each object
   meets the ground (on level ground, lower in the image is nearer), relative image sizes of similar objects, which
   object hides which, and parallax as the camera moves, and measure it with video_depth; then compare the falling
   object's height laid along the ground from its base with the ground distance to each target. Estimate distances in a common unit from known
   sizes (a container is about 12 m or 6 m long and 2.6 m high, a person about 1.7 m, a car about 4.5 m).
2. For each support, look for evidence of what it is doing in the MOTION, not only in a still pose: tilt or sag over
   time, sway and recovery, corrections that coincide with someone's hand or push, strain, speed changes. Measure
   the relevant quantity frame by frame over the interval where it is visible (for example the object's tilt angle
   from its end points, or its position), and note when it changes.
3. Check every physical argument against that motion before relying on it. A hand on top of an object can hold it
   level by pressing down on its lighter end; a light touch on a balanced load produces no visible corrections; an
   object that keeps returning to level is being held there. Do not decide from where a hand is alone.
   For tipping, find the base of support (wheels, legs, a stand, a platform) and whether the object's centre of
   mass lies over it; an overhanging head or arm tips only if the centre of mass is beyond the outermost support.
   People holding, pushing or pulling something may be steering it rather than carrying its weight: check whether
   any of them are under it bearing load (bent arms, strain, the object dropping when they shift).
   The question's wording is not evidence: "if they let go, would it tip?" or "what would happen if he stopped?"
   allow the answer that nothing changes, and "the people holding it" does not mean they carry its weight. Settle it
   from what the frames show, and do not discard an observed support (a wheel, a stand) because the question seems
   to presuppose otherwise.
4. Use moments where a support changes (released, shifted, added) as natural experiments: what happened to the
   object then is the best evidence for what would happen if it changed again.
   For "if X were absent / removed / never there, would Y still ..." questions, trace where EVERY instance of Y
   comes from over the whole clip, starting with the first: objects people already hold or carry when they enter,
   ones lying elsewhere in the scene, ones brought in later. Inspect each entrance and the frame edges at native
   resolution (video_referent_view for small objects): a small object in a hand at the edge of the frame is easy
   to miss in overview tiles. Only conclude that X is the sole source after every instance has been traced.
5. Predict the outcome of the change from the supported force picture and say how confident the evidence makes you;
   separate what is seen from what is inferred.
"""),
    'spatial_relations': ('judging fit, reach, size, height, distance or line of sight between things in the '
                          'scene.', """Use this for questions about whether something fits, can reach or touch something,
can see something, or is bigger, longer, higher or farther than something else.
1. Identify both referents exactly and the moment or moments that matter. Include EVERY instance of a named
   category, wherever it is (objects carried on vehicles, stacked, in the background); view each referent large
   with video_referent_view rather than judging it from a full frame.
2. Place things in depth, not only left/right in the image: being next to each other in the image does not mean
   being close. Use where each object meets the ground (on level ground, lower in the image is nearer), the
   relative image size of similar objects, which object hides which, and parallax as the camera moves; measure it
   with video_depth (the named objects' relative depth and ground-contact rows on one frame). For something that
   could fall or swing, compare its height (or length) laid along the ground from its base with the ground
   distance to each target.
3. Measure instead of eyeballing: video_compare_extent gives each object's extent along an axis at one moment and
   their ratio. Prefer comparisons of objects at a similar distance from the camera; for objects at different
   depths, use known sizes (a person about 1.7 m, a car about 4.5 m long, a door about 2 m high, a lane about
   3-3.5 m wide) as references near each object.
4. For reach and line of sight, establish where each person stands and which way they face AT THE MOMENT THE
   QUESTION FIXES, from several frames, then what lies between them and the target (bodies, walls, overhangs,
   vehicles). A reach shown at another moment does not transfer: if they were stretching, on tiptoe, leaning or
   standing closer when they reached something, that was their limit from that pose and place; measure their reach
   in their pose and position at the moment asked about (normal stance unless stated), and remember that placing
   something ON a surface needs the hand above that surface. Reach comes from what can grasp or push: the shoulder
   height plus the length of the arms, hands, trunk or tool that can hold the object, not the body's overall height
   or the height of a head, beak or hat; a tall body with very short arms or flippers may reach less than a shorter
   one with long arms. Check each candidate's grasping limbs at native resolution before ranking reaches.
5. Account for what is hidden: parts of an object behind others still count toward its length; state when an
   extent is a lower bound.
6. Answer from the measured comparison and say how large the margin is; a close call should be stated as one.
"""),
}
if PROCEDURE_SET in INSPECT_SETS:
    MEASURE_PROCEDURES['inventory'] =(MEASURE_PROCEDURES['inventory'][0], MEASURE_PROCEDURES['inventory'][1].replace(
        '3. For people or characters the question names, crop and enlarge that referent itself (face, hands, posture)\n'
        '   at the relevant moments, not bystanders or the surrounding crowd.',
        '3. For objects, people or characters the question names, view that referent itself large: video_referent_view\n'
        '   with a short description finds every instance in a span and shows tight crops over time with outlines;\n'
        '   otherwise crop and enlarge it by hand. Do not judge a thin, small or distant referent from a full frame.'))
    MEASURE_PROCEDURES['find_occurrences'] = (MEASURE_PROCEDURES['find_occurrences'][0],
        MEASURE_PROCEDURES['find_occurrences'][1].replace(
        '2. List every candidate occurrence',
        '2. For a described object or person, video_referent_view lists every matching instance in a span. List\n'
        '   every candidate occurrence'))
    if 'video_referent_view' not in MEASURE_PROCEDURES['inventory'][1] + MEASURE_PROCEDURES['find_occurrences'][1]:
        raise RuntimeError('inspect procedure edits did not apply')

# inspect2: the general fixes from the HSS-44 trace review (reviews/hss44_failure_modes.md, patterns 3, 8, 13, 15-19
# and the brief-event theme). Written for kinds of questions, never for one question or benchmark.
NO_BENCHMARK_GUESSING = ('\nDo not reason about how the question was generated, which dataset it comes from or what '
                         'answer it "likely expects"; answer from the frames.\n')
INSPECT2_PROCEDURES = {
    'hypotheses': ('keeping track of candidate explanations, referents or moments, and testing each before rejecting it.',
                   """Use this whenever you consider more than one explanation, cause, referent, moment or answer.
1. record_hypothesis for each candidate as soon as you think of it (including ones you think are unlikely), with the
   time window where it would be visible and what you would see if it were true.
2. A candidate is rejected only after check_hypothesis has shown its window at full rate (every frame for short
   windows; crop to the region with box). Checking a different moment, a different person or a coarse overview does
   not test it. If the window is long, check_hypothesis returns an activity timeline: check its spikes.
3. resolve_hypothesis each one as supported, rejected or undetermined with what the frames showed.
   submit_evidence_answer refuses while any is unresolved or rejected without a check.
4. Do not narrow a second look to some candidates: when you ask yourself (or a sub-agent) to re-check, include every
   open candidate or ask an open question.
"""),
    'viewpoint': ('judging what a person or animal in the scene can see, or where things are from their point of view.',
                  """Use this for "can X see Y", "from X's perspective", "in X's line of sight", "to X's left/behind".
1. Bind X and Y to specific instances (video_people_map gives numbered people; check every candidate against the
   question's description by position, and never relax a stated attribute such as "riding" or "in the middle").
2. Place X's eyes in 3D at the moment the question fixes: which floor or level, which side of the scene, height above
   the ground, and posture at that instant (bending, crouching or sitting changes eye height: video_people_map
   reports box-height drops). Place Y the same way.
3. Find X's facing from body, feet and direction of travel over several frames (video_people_map motion is measured
   against the local background, so camera motion does not fake it). Express directions in the scene's own axes
   (named landmarks: walls, couches, stages, buildings), then convert to X's left/right/front/behind.
4. Trace X's sightline to Y and list every structure along it in 3D: floor slabs, overhangs, railings, walls,
   bodies, vehicles. Use video_depth for what is nearer or farther.
5. What the CAMERA sees is not evidence of what X sees: Y being visible in the frame, or a line drawn between X and Y
   in the camera image, says nothing about X's sightline unless the camera stands where X stands.
"""),
    'intent': ('explaining why someone did something (purpose, intention, what they wanted or believed).',
               """Use this for "why did he/she ...", "what was the purpose of ...", "what did they intend or expect".
1. First describe what the person does, in order, with times, without naming any activity: what they pick up, apply,
   press, lift, show, look at, and what changes as a result. Note what they show to the camera or audience.
   At each key moment, describe HOW each object is held or moved, on frames at full rate: gripped, pinched, pressed
   with a flat palm, balanced, pushed, thrown. The manner is often the point (lifting something without gripping it).
   When the person presents their hands, pauses for the audience or makes a reveal gesture, ask what the audience was
   just shown and what would be surprising about it.
2. Find EVERY instance of the action the question names across the whole clip (the same action can happen more than
   once: during and at the end of a performance): run video_activity_timeline over the clip, cropped to the hands or
   object involved, and look at its spikes and busiest seconds. Decide which instance the question means from its
   wording ("during", "preceding patterns", "first", "after"), and inspect that instance at full rate. Never explain
   an action you have not located and seen: record_hypothesis "the action happens at <time>", check_hypothesis on
   that window, and resolve it as supported (submit_evidence_answer requires this for intent questions).
3. Then propose explanations (record_hypothesis for each) and test each against the decisive action and the props
   actually present. Include explanations in which the substance or tool acts somewhere other than where it is most
   visible (on the hands, on another object, on the audience's perception) and ones in which the visible action is a
   demonstration for viewers rather than a practical task. Drop a familiar script when the frames contradict its props (a metal bowl is not a glass; no
   drink appears) instead of renaming what you see to fit it.
4. Prefer the explanation that accounts for the sequence of actions, including what happens right after.
"""),
}
if PROCEDURE_SET == 'inspect2':
    # The plan replaces research's brief (vidx_gain3_v5_noprep: without the brief's plan q58 and q32 fell from 3/3 and
    # 2/3 to 0/2; model acquisition mattered for none). v7's measurement_plan wording, written by the answering agent.
    INSPECT2_PROCEDURES['measurement_plan'] = (PLAN_PROCEDURES['measurement_plan'][0], (
        PLAN_PROCEDURES['measurement_plan'][1]
        .replace('Use this before investigating a question whose answer depends on what can be observed or\n'
                 'measured in the video. Write a short plan from your own viewing;',
                 'Use this for every question. After question_contract, take a brief overview of the clip (at most 6\n'
                 'inspection calls: video_info, an overview sheet, a quick scan), then record the plan with record_plan\n'
                 'before investigating further (video tools refuse until it exists). Write it from your own viewing;')
        .replace('Then carry out the plan,', 'Write the plan in the question\'s terms, without guessing the answer.\n'
                 'Then carry out the plan,')))
    if 'record_plan' not in INSPECT2_PROCEDURES['measurement_plan'][1]:
        raise RuntimeError('inspect2 plan procedure edit did not apply')
    _fo = MEASURE_PROCEDURES['find_occurrences']
    MEASURE_PROCEDURES['find_occurrences'] = (_fo[0], _fo[1].replace(
        '4. Only then analyse the chosen interval closely',
        '   For brief or repeated actions (a spark, a page turned, a twist, a sway, a replay), run\n'
        '   video_activity_timeline over the stretch (crop with roi to the hands or object): it reads EVERY frame and\n'
        '   ranks moments of change; spaced samples miss events shorter than their gap. Never conclude that\n'
        '   nothing happened from samples seconds apart.\n'
        '   For people, video_people_map numbers everyone in a window; match the question\'s description to an ID\n'
        '   by position, and never relax a stated attribute ("riding", "in the middle") to fit someone you found.\n'
        '4. Only then analyse the chosen interval closely'))
    _st = MEASURE_PROCEDURES['state_timeline']
    MEASURE_PROCEDURES['state_timeline'] = (_st[0], _st[1].replace(
        '2. Follow the object through the whole clip. Locate possible changes with dense scans,',
        '2. Follow the object through the whole clip. Locate possible changes with video_activity_timeline (every\n'
        '   frame, cropped to the object) or dense scans,'))
    _mm = MEASURE_PROCEDURES['motion_measurement']
    MEASURE_PROCEDURES['motion_measurement'] = (_mm[0], _mm[1].replace(
        '4. Report each segment',
        '   For how people or animals move (direction, hopping, crawling, swaying), use positions over time, not\n'
        '   poses in single frames: video_people_map gives each person\'s motion against the local background and\n'
        '   box-height changes; repeated rise-and-fall of the box is hopping or bouncing.\n'
        '4. Report each segment'))
    _sr = SPATIAL_PROCEDURES['spatial_relations']
    SPATIAL_PROCEDURES['spatial_relations'] = (_sr[0], _sr[1].replace(
        '6. Answer from the measured comparison',
        '   Overlap in the image is never reach: a sign "directly above" someone in the frame may be metres behind\n'
        '   and above them; estimate the 3D gap with video_depth and known sizes before answering.\n'
        '   For people, video_people_map lists every candidate with position and height; bind the question\'s\n'
        '   description to one ID by position and do not relax its stated attributes.\n'
        '6. Answer from the measured comparison'))
    for _d in (MEASURE_PROCEDURES, SPATIAL_PROCEDURES):
        for _n, (_l, _s) in list(_d.items()):
            _d[_n] = (_l, _s.rstrip('\n') + NO_BENCHMARK_GUESSING)
    for _n, (_l, _s) in list(INSPECT2_PROCEDURES.items()):
        INSPECT2_PROCEDURES[_n] = (_l, _s.rstrip('\n') + NO_BENCHMARK_GUESSING)
    for _probe in ('video_activity_timeline' in MEASURE_PROCEDURES['find_occurrences'][1],
                   'video_activity_timeline' in MEASURE_PROCEDURES['state_timeline'][1],
                   'video_people_map' in MEASURE_PROCEDURES['motion_measurement'][1],
                   'Overlap in the image is never reach' in SPATIAL_PROCEDURES['spatial_relations'][1]):
        if not _probe:
            raise RuntimeError('inspect2 procedure edits did not apply')
for _name, (_line, _steps) in {**(MEASURE_PROCEDURES if PROCEDURE_SET in ('measure',) + INSPECT_SETS else {}),
                               **(SPATIAL_PROCEDURES if PROCEDURE_SET in INSPECT_SETS else {}),
                               **(INSPECT2_PROCEDURES if PROCEDURE_SET == 'inspect2' else {}),
                               **(PLAN_PROCEDURES if PROCEDURE_SET == 'plan' else {})}.items():
    PROCEDURES[_name], PROCEDURE_LINES[_name] = _steps, _line

# v7 answering surface (VR_ANSWER_GUIDANCE=tools). The agent must pick its procedures before investigating (in v7a,
# offered as optional, they were never called), each procedure tool says when it applies, and the tool list is
# trimmed to what v5 actually used on Video-Index (148 traces): HIDDEN_TOOLS were never or almost never called there.
# They stay in the server for v5, v6 and the per-question harnesses.
HIDDEN_TOOLS = (
    'd4rt_submit', 'd4rt_status', 'd4rt_tracks', 'd4rt_inspect', 'track_query', 'video_audio_candidates',
    'video_periodicity', 'video_settled_steps', 'video_settled_steps_review', 'video_contact_sheet',
    'video_contact_sheet_review', 'video_event_strips', 'video_event_review', 'video_follow_sheet',
    'video_contact_view', 'video_change_events', 'video_motion_candidates', 'video_motion_inspect',
    'external_model_actor_series', 'external_model_actor_sheet', 'external_model_identity_view',
    'external_model_actor_review')
# When each procedure applies: the prompt lists these, and each procedure tool's description starts with them.
TRIGGERS = {
    'counting': 'the answer is a count: how many, how often, number of times, laps, repetitions, distinct people '
                'or objects.',
    'contact_attribution': 'the question asks whether, when or by whom something was touched, hit, caught, passed '
                           'or handled.',
    'evidence_ledger': 'you want to record observations and events and compute a count, sum, difference or ratio '
                       'from them.',
    'external_models': 'models are listed as prepared for this video and you may use them.',
    'find_occurrences': "the question refers to a specific moment, scene, event, object or person ('when', 'after', "
                        "'the part where', 'the man who ...'), or to anything that may appear more than once.",
    'state_timeline': 'the question asks whether something ever happens or changes (appears, disappears, is '
                      'hidden, leaves, returns, touches, separates), how long something lasts, or the state at a '
                      'given moment.',
    'motion_measurement': 'the question asks how the camera, a vehicle, a drone, a person or an object moves: '
                          'direction, turns, pans, tilts, zoom, speed or route.',
    'option_check': 'the question gives answer options (call it before choosing).',
    'inventory': 'the question asks what or who appears, how something or someone looks or feels, or where the '
                 'camera ends up relative to earlier places.',
    'text_timeline': 'visible text (signs, addresses, labels, screens, scoreboards, captions) could identify a '
                     'place, object, time, direction or event.',
    'measurement_plan': 'the answer depends on something observed or measured in the video.',
    'spatial_relations': 'the question asks whether something fits, can reach or touch, can see, or is bigger, '
                         'longer, higher or farther than something else.',
    'physical_reasoning': 'the question asks what would happen if something changed, whether something would tip, '
                          'fall, hold or move, what holds something, or why something moves as it does.',
    'hypotheses': 'you consider more than one explanation, cause, referent, moment or answer (almost always).',
    'viewpoint': 'the question asks what someone in the scene can see, or where things are from their point of '
                 'view (their left, right, front, behind, line of sight).',
    'intent': 'the question asks why someone did something, what they intended, wanted, expected or believed.',
}
EXAMPLES = {
    'v5': ('Example: "How many times does the woman in the red coat open the door?" -> call procedure_counting -> '
           'scan the whole clip and list every candidate opening -> check each one -> answer.'),
    'measure': ('Example: "Which option describes what the cyclist does after passing the bus?" -> call '
                'procedure_find_occurrences, procedure_motion_measurement and procedure_option_check -> find every '
                'moment the cyclist passes a bus -> measure the cyclist\'s motion just after it -> test each '
                "option's claims against what you measured -> answer."),
    'inspect': ('Example: "Could the trailer fit across the road?" -> call procedure_find_occurrences, '
                'procedure_spatial_relations and procedure_option_check -> find the trailer and the road -> view the '
                'trailer large with video_referent_view -> compare trailer length with road width using '
                'video_compare_extent -> answer with the margin.'),
    'inspect2': ('Example: "Why did the woman put the cloth on the table?" -> question_contract with question_kinds '
                 '[intent, which_moment] -> find every time she handles the cloth (video_activity_timeline on her '
                 'hands) -> record_hypothesis for each explanation -> check_hypothesis on each one\'s window -> '
                 'resolve them -> answer.'),
    'plan': ('Example: "Which option describes what the cyclist does after passing the bus?" -> call '
             'procedure_measurement_plan -> write what decides the answer, the candidate moments and two ways to '
             'check them -> carry out the plan -> answer.'),
}
if ANSWER_GUIDANCE == 'tools':
    for _name in ('actor_actions', 'optional_tools'):   # they only describe hidden tools
        PROCEDURES.pop(_name, None)
        PROCEDURE_LINES.pop(_name, None)
    # The counting and contact procedures keep v5's wording minus the sentences about hidden tools.
    _c = PROCEDURES['counting']
    _drop = _between(_c, 'When the camera or scene cycles', 'Question-dependent identity work:')
    PROCEDURES['counting'] = _c.replace(_drop.strip(), '').replace('\n\n\nQuestion-dependent', '\nQuestion-dependent')
    _v = ('(video_contact_view finds the change frame from object positions\nand shows the bodies at it)')
    if _v not in PROCEDURES['contact_attribution']:
        raise RuntimeError('v5 contact guidance changed; update the v7 trim')
    PROCEDURES['contact_attribution'] = PROCEDURES['contact_attribution'].replace(' ' + _v, '')
    for _n, _t in PROCEDURES.items():
        _hidden = [h for h in HIDDEN_TOOLS if h in _t]
        if _hidden:
            raise RuntimeError(f'procedure {_n} still mentions hidden tools {_hidden}')
    VIDEO_TOOLS_INTRO = (
        'Video tools (mcp__video__*) are available: frame and sequence inspection, dense scans, SAM3 segmentation and\n'
        'tracking, an evidence ledger, and models and tools prepared for this video. Source frame indices are\n'
        'zero-based.\n\n')
    TRACKING_GUIDANCE = (
        'Procedure tools return step-by-step instructions for kinds of questions. FIRST, before investigating,\n'
        'decide which procedures match your question and call each of them (or state that none applies); then\n'
        'follow what they return while you investigate. Call a procedure when:\n'
        + ''.join(f'- procedure_{n}: {TRIGGERS[n]}\n' for n in PROCEDURES)
        + EXAMPLES[PROCEDURE_SET] + '\n'
        + ('End with your final ANSWER line; for multiple choice give the option letter.\n'
           if os.environ.get('VR_EVIDENCE_GATE', 'on') == 'off' else 'End with exactly its returned ANSWER line.\n'))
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

# v8 + inspect (VR_ANSWER_GUIDANCE=full, VR_PROCEDURE_SET=inspect): v5's full guidance stays in the prompt unchanged,
# and the general procedures added for v7 (not the four that repeat v5's own guidance) are offered as procedure tools
# with the same "choose first" list; server.py also registers the close-inspection tools. No tools are hidden.
V5_PROCEDURES = ('counting', 'contact_attribution', 'evidence_ledger', 'external_models', 'actor_actions',
                 'optional_tools')
EXTRA_PROCEDURES = {}
if ANSWER_GUIDANCE == 'full' and PROCEDURE_SET in INSPECT_SETS:
    EXTRA_PROCEDURES = {n: v for n, v in PROCEDURES.items() if n not in V5_PROCEDURES}
    TRACKING_GUIDANCE = TRACKING_GUIDANCE.rstrip('\n') + '\n\n' + (
        'Procedure tools return step-by-step instructions for further kinds of questions; video_referent_view shows a\n'
        'named object large, video_compare_extent compares two objects\' sizes, and video_depth tells which named\n'
        'objects are nearer or farther from the camera. '
        + ('video_activity_timeline reads every frame of a window and ranks\n'
           'moments of change (for brief events), video_people_map numbers the people in a window with their motion\n'
           'and posture, and record_hypothesis / check_hypothesis / resolve_hypothesis keep each candidate\n'
           'explanation open until its window has been looked at closely. Your FIRST step, before looking at any\n'
           'frames (video tools, shell or images), is question_contract with question_kinds: video tools refuse until\n'
           'it is made, and its procedures shape how you investigate, so they must come before any conclusion. After a\n'
           'brief overview (at most 6 inspection calls), write your plan with record_plan (what decides the answer,\n'
           'the decision rule in the question\'s terms, and how you will establish each fact); video tools refuse\n'
           'further work until it exists. '
           if PROCEDURE_SET == 'inspect2' else '')
        + 'Before investigating,\n'
        'decide which procedures match your question and call each of them (or state that none applies); follow them\n'
        'together with the workflow above. Call a procedure when:\n'
        + ''.join(f'- procedure_{n}: {TRIGGERS[n]}\n' for n in EXTRA_PROCEDURES)
        + EXAMPLES[PROCEDURE_SET] + '\n')

# v8 + inspect: question_contract (required first step of v5's ledger) takes question_kinds and returns the matching
# procedures' steps with its result, so the procedures arrive through a step the agent always takes.
QUESTION_KINDS = {
    'count': ('counting', 'how many, how often, number of times or distinct things'),
    'contact': ('contact_attribution', 'whether, when or by whom something was touched, hit, caught or handled'),
    'which_moment': ('find_occurrences', 'a specific moment, scene, object or person that may occur more than once'),
    'state_change': ('state_timeline', 'whether something ever happens or changes, how long it lasts, its state at '
                                       'a moment'),
    'motion': ('motion_measurement', 'how the camera, a vehicle, a person or an object moves'),
    'options': ('option_check', 'the question gives answer options'),
    'appearance': ('inventory', 'what or who appears, how something looks or feels, where the camera ends up'),
    'text': ('text_timeline', 'visible text could identify a place, object, time or direction'),
    'physical': ('physical_reasoning', 'what would happen if something changed, would it tip/fall/hold, what holds '
                                       'it, why it moves as it does'),
    'spatial': ('spatial_relations', 'fit, reach, size, height, distance, depth or line of sight'),
    'none': (None, 'none of the above applies'),
}
if PROCEDURE_SET == 'inspect2':
    QUESTION_KINDS.update({
        'viewpoint': ('viewpoint', "what someone in the scene can see, or directions from their point of view"),
        'intent': ('intent', 'why someone did something, what they intended, wanted or believed'),
    })
if EXTRA_PROCEDURES:
    TRACKING_GUIDANCE = TRACKING_GUIDANCE.replace(
        'Before investigating,\ndecide which procedures match your question and call each of them',
        'question_contract requires question_kinds and returns the matching procedures. Before investigating,\n'
        'decide which procedures match your question and call each of them', 1)
    if 'question_contract requires question_kinds' not in TRACKING_GUIDANCE:
        raise RuntimeError('v8 inspect prompt edit did not apply')


if ANSWER_GUIDANCE == 'full' and MEASURE_TOOLS:
    TRACKING_GUIDANCE = TRACKING_GUIDANCE.rstrip('\n') + '\n\n' + (
        'Optional measuring tools, if the question turns on size, distance, reach, fit or what is nearer:\n'
        'video_compare_extent compares the lengths of things at one moment (draw a line along each), video_depth\n'
        'tells which things are nearer or farther from the camera, and video_referent_view shows a named object or\n'
        'region large over a span. Use them when they would settle something the frames leave unclear.\n')


# planonly (VR_ANSWER_GUIDANCE=full, VR_PROCEDURE_SET=planonly): v5's full guidance unchanged plus the plan step that
# replaces research's brief; server.add_plan_only enforces it (contract first, at most 6 looks, record_plan required).
if ANSWER_GUIDANCE == 'full' and PROCEDURE_SET == 'planonly':
    TRACKING_GUIDANCE = TRACKING_GUIDANCE.rstrip('\n') + '\n\n' + (
        'Plan before investigating. Your FIRST step, before looking at any frames (video tools, shell or images), is\n'
        'question_contract: video tools refuse until it exists. Then take a brief overview (at most 6 inspection\n'
        'calls) and write your plan with record_plan: what decides the answer, the decision rule in the question\'s\n'
        'own terms (not stricter than its wording), and for each fact to establish, how you will establish it (where\n'
        'and when to look, at what rate or crop, which tool or measurement, how you will find every candidate rather\n'
        'than the first), plus alternative readings that would change the answer. Write it from your own viewing,\n'
        'without guessing the answer; then carry it out and revise it when the frames contradict it.\n')
