"""Version 4 probe reports (v4 variant of the v2 research): research starts from the observations that decide the
answer, then a compact verified shortlist of specialised measurement models, or a measurement the build stage
writes itself (build_custom_measurement with a measurement_spec), or none."""
from pathlib import Path
import sys
from typing import Literal

BASE = Path(__file__).resolve().parents[1] / 'video_mcp_probe'
V2 = BASE.parent / 'video_mcp_v2'
sys.path[:0] = [str(BASE), str(V2)]

from pydantic import Field
import os
import re
from report import (CATALOG as BASE_CATALOG, GUIDANCE as BASE_GUIDANCE, ProbeReport as BaseReport,
                    StrictModel, validate_report as validate_base_report)
from sam3_jobs import write_json
from model_quality import quality_for

# v2: the inventory also lists the answering agent's own capabilities, so research does not
# acquire weaker copies of them. A new dict; the base report.CATALOG object is never modified.
AGENT_TOOLS = {
    'answering_model_vision': ('The answering agent is itself a strong vision-language model: it views frames and '
        'crops at native resolution and can describe scenes, recognise objects, people, actions and text, and '
        'compare frames. It is limited by what is visible in the frames it chooses to view and by counting or '
        'tracking many small or fast things over long spans (that is what measurement tools are for).'),
}
SHELL_TOOL = {
    'agent_shell': ("The answering agent's own shell with ffmpeg/ffprobe and Python (OpenCV, Pillow, NumPy), for "
        'frame extraction, crops, differencing, simple optical flow and pixel measurements.'),
}
SPEECH_TOOL = {
    'speech_transcription': ('Offline speech transcription (faster-whisper large-v3 and small) in the answering '
        "agent's own shell."),
}


def answering_agent_tools(environ=None):
    """The answering agent's own capabilities in this run (shell/speech only when the run provides them)."""
    environ = os.environ if environ is None else environ
    tools = dict(AGENT_TOOLS)
    if 'shell' in Path(environ.get('VR_DEEPSEEK_PATCH', '')).name:   # run_deepseek_full_sample*.sh --shell
        tools.update(SHELL_TOOL)
    if environ.get('VR_PROMPT_EXTRA_FILE'):                           # --whisper: Video-Index speech toolbox
        tools.update(SHELL_TOOL)
        tools.update(SPEECH_TOOL)
    return tools


def current_catalog(environ=None):
    return {**BASE_CATALOG, **answering_agent_tools(environ)}


CATALOG = current_catalog()
AGENT_TOOL_IDS = set(AGENT_TOOLS) | set(SHELL_TOOL) | set(SPEECH_TOOL)

INVENTORY_GUIDANCE = ('''
CURRENT TOOLS INCLUDE THE ANSWERING AGENT'S OWN CAPABILITIES (v2): probe_catalog
current_tools lists the harness tools and also the answering agent's own capabilities
in this run (valid current_tools IDs):
''' + '\n'.join(f'- {k}: {v}' for k, v in answering_agent_tools().items()) + '''
For each task, first decide which existing capabilities (harness tools or the
answering agent's own) already cover it, and list them in current_tools. Search for
external models only for the remaining gap, and that gap must be a measurement the
answering model cannot do reliably by viewing frames itself.
''')

DECIDING_GUIDANCE = INVENTORY_GUIDANCE + '''
DECIDE WHAT DECIDES THE ANSWER FIRST (v2; before any model search):
After inspecting the video and before searching for models, state in
deciding_observations the observation(s) that would decide between the possible
answers (the answer options, or the possible values of the requested quantity): what
exactly must be observed or measured, on which object/person/region, and at what time
scale (single frame, a few consecutive frames, a sub-second motion, the whole clip).
For each one record measured_best_by: "answering_agent_frames" when the answering
agent, which views frames and crops itself and is a stronger general viewer than any
model you could prepare, can establish it by looking; or "specialised_model" only when
a specialised model would measure it better (more precisely, densely or consistently)
than looking at frames, with the reason. Only shortlist models whose OUTPUT measures a
deciding observation marked specialised_model; a model that measures something else
in the scene (other objects, attributes or events that do not separate the answers)
must not be shortlisted, however well documented. If no deciding observation needs a
specialised model, say so in research_summary and select no model (statuses
use_current_tools / no_suitable_candidate, no first/fallback/complement repositories);
the pipeline then skips download and inference. Selecting nothing is a valid outcome.

DO NOT PREPARE WHAT THE ANSWERING AGENT ALREADY HAS:
- Speech transcription (Whisper and similar ASR) is already available to the answering
  agent in its own shell; do not select ASR models.
- General-purpose vision-language or video-language chat/caption/QA models (models that
  take frames plus a text prompt and answer in free text) are NOT measurement tools:
  the answering model is a stronger viewer, so do not select them for any requirement.
- Select specialised measurement models (object/point trackers, detectors, segmenters,
  pose/keypoint estimators, depth, optical flow, OCR/text spotting, audio event
  detectors, action/temporal localisers with defined label sets, etc.) and only when
  they measure a deciding observation.
'''

ROUTE_GUIDANCE = '''
SEVERAL ROUTES TO THE SAME FACT (v4). The same deciding observation can often be
established in more than one way, at very different effort: the result of an action may
be visible directly as a change of state, while measuring the action itself needs
tracking. For each deciding observation list routes: what to observe (observe), how
(method: by_eye, current_tools, specialised_model or built_tool), effort (low, medium,
high), the tools it needs (tools), and what could make it fail on this video
(failure_modes). Keep the harder routes listed even when an easier one exists: the
answering agent chooses among them, falls back when one is unclear in this video, or
checks one route against another. When the question gives answer options, the deciding
observation is what tells those options apart: prefer routes that separate the given
options or rule some of them out, even when they do not measure the whole quantity the
question names. A route states what to observe and how; it never states which option or
value is likely.
'''

BUILD_GUIDANCE = '''
A THIRD WAY TO FILL A GAP (v4): build_custom_measurement, a TOOL for the answering agent.
When a route needs a specialised measurement that no model in the documented search or
the cache provides (or none is defensible), and a script could compute it from the
pixels, optionally combined with outputs of the specialists (acquired models, SAM3
tracks, D4RT tracks) - tracking marked objects, counting periodic motion, timing
contacts, camera rotation, colour/region changes over time - choose status
build_custom_measurement and give a measurement_spec describing the tool: what (what it
computes, on which objects/regions), inputs (the video, and any specialist outputs it
takes), parameters (what the answering agent sets when calling it: the frame span to run
on and any named settings), output_schema (records per frame and/or series and/or
discrete events, with units), validation_plan (which frames a checker compares with the
drawn output, and what a correct output looks like there; include at least one
transformation a correct output must survive, e.g. a horizontal mirror swaps left and
right, dropping alternate frames keeps an event count), specialists (the specialist
tools it uses, if any) and route_ids (the routes it serves). A build stage writes and
validates the tool; the answering agent can then call it on the spans it chooses. The
spec states WHAT the tool computes, never which answer option a value would support,
and never a guessed answer. custom_recipe_search lists cached validated tools; prefer a
matching one and name it in measurement_spec.recipe_hint. Do not build what the
answering agent can read by looking.
'''

GUIDANCE = BASE_GUIDANCE + DECIDING_GUIDANCE + ROUTE_GUIDANCE + BUILD_GUIDANCE + '''
RANKED TESTING PLAN (required for every requirement):
Return exactly one requirement_plan per requirement, using its requirement_id.
Choose test_external_candidates, build_custom_measurement, use_current_tools,
no_suitable_candidate, or research_incomplete. Use research_incomplete when no selection is defensible and
discovery queries failed/returned empty or an upstream lead remains unresolved.
For test_external_candidates, select one first_candidate and an ordered list of
fallback_candidates (best fallback first). These are priorities for FUTURE TESTS,
not claims of measured superiority. Rank within a requirement, never globally
across unrelated capabilities. Explain the comparison using the inspected video
and cited candidate documentation: domain, scale/blur, input/output fit, available
weights, integration effort, compute and relevant documented performance. Unknowns
remain unknown. Popularity and release year alone do not establish suitability.
For every choice give the reason, prerequisite_conditions (empty if none), and a
concrete validation_test. Each fallback also needs a switch_trigger explaining
when to abandon the earlier option and try it. A model with missing weights or
required retraining must state that prerequisite; do not present it as runnable.
Only shortlist/conditional candidates may be selected. Use repository IDs already
assessed in external_candidates, linked there to this requirement. Keep rejected
and insufficiently documented candidates in the assessment, outside the ranking.
Do not force a winner: no_suitable_candidate means no defensible candidate was
found in this search, not proof none exists. For use_current_tools list the actual
catalog tools and explain why they suffice. All statuses without external testing require a null
first_candidate and empty fallback_candidates.
List complementary_tools separately from competing alternatives. Each complement
names its requirement_id, purpose, and exactly one of current_tool or repository_id
(the other is null). For an external complement, reference an eligible candidate
assessed for that requirement. Explain how the complementary capability combines
with the chosen tool; it is not another fallback. Record unresolved_gaps explicitly.
comparison_summary must justify the testing order or the decision not to select a
candidate. Missing documentation is uncertainty, not evidence that retraining is
necessary or that the model will fail. No downloads, installs or inference occur.
cache_check records, for this task, what model_library_capability returned for each
of its capabilities and what you decided (verified as a candidate, kept as a
complement, or not used and why), including for use_current_tools tasks.
'''


class CandidateTest(StrictModel):
    repository_id: str
    reason: str = Field(min_length=1)
    prerequisite_conditions: list[str]
    validation_test: str = Field(min_length=1)


class FallbackTest(CandidateTest):
    switch_trigger: str = Field(min_length=1)


class ComplementaryTool(StrictModel):
    requirement_id: str
    current_tool: str | None
    repository_id: str | None
    purpose: str = Field(min_length=1)


class MeasurementSpec(StrictModel):
    """A tool for the build stage to create (v4): the answering agent calls it with its own span/parameters."""
    what: str = Field(min_length=20)
    inputs: str = Field(min_length=1)
    parameters: str = Field(min_length=1)
    output_schema: str = Field(min_length=10)
    validation_plan: str = Field(min_length=20)
    specialists: list[str] = []
    recipe_hint: str | None = None
    route_ids: list[str] = []


# Words that would turn a spec into an answer hint: the spec says what to measure, not what the answer is.
ANSWER_HINT = re.compile(r'\b(answer|correct option|option [a-e]\b|gold|ground truth|expected (value|count|result) is)\b', re.I)
# Routes may talk about telling the options apart, but never say which option or value is likely.
ROUTE_HINT = re.compile(r'\b(correct (option|answer|choice)|likely (answer|option|choice|value)|the answer is|'
                        r'gold|ground truth|expected (value|count|result) is|answer key)\b', re.I)


class RequirementPlan(StrictModel):
    requirement_id: str
    status: Literal['test_external_candidates', 'build_custom_measurement', 'use_current_tools',
                    'no_suitable_candidate', 'research_incomplete']
    measurement_spec: MeasurementSpec | None = None
    first_candidate: CandidateTest | None
    fallback_candidates: list[FallbackTest]
    current_tools: list[str]
    complementary_tools: list[ComplementaryTool]
    comparison_summary: str = Field(min_length=1)
    unresolved_gaps: list[str]
    cache_check: str = ''


class Route(StrictModel):
    """One way to establish a deciding observation (v4). Several routes may reach the same fact."""
    route_id: str = Field(min_length=1)
    observe: str = Field(min_length=10)
    method: Literal['by_eye', 'current_tools', 'specialised_model', 'built_tool']
    effort: Literal['low', 'medium', 'high']
    tools: list[str]
    failure_modes: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1)


class DecidingObservation(StrictModel):
    observation: str = Field(min_length=1)
    time_scale: str = Field(min_length=1)
    measured_best_by: Literal['answering_agent_frames', 'specialised_model']
    reason: str = Field(min_length=1)
    routes: list[Route] = Field(min_length=1)


class ProbeReport(BaseReport):
    deciding_observations: list[DecidingObservation] = Field(min_length=1)
    requirement_plans: list[RequirementPlan] = Field(min_length=1)


def selected_repositories(report):
    """Every external repository a plan selects (first, fallbacks, complements)."""
    chosen = []
    for plan in report.requirement_plans:
        if plan.first_candidate:
            chosen.append(plan.first_candidate.repository_id)
        chosen += [c.repository_id for c in plan.fallback_candidates]
        chosen += [t.repository_id for t in plan.complementary_tools if t.repository_id is not None]
    return chosen


def validate_plans(report):
    requirements = {r.id: r for r in report.requirements}
    if selected_repositories(report) and not any(o.measured_best_by == 'specialised_model'
                                                 for o in report.deciding_observations):
        raise ValueError('deciding_observations: every deciding observation is marked answering_agent_frames, '
                         'yet external models are selected. Select models only to measure a deciding observation '
                         'that a specialised model measures better than viewing frames; otherwise select none.')
    route_ids = []
    for i, o in enumerate(report.deciding_observations):
        for r in o.routes:
            route_ids.append(r.route_id)
            text = ' '.join([r.observe, r.reason, *r.failure_modes])
            if ROUTE_HINT.search(text):
                raise ValueError(f'deciding_observations[{i}].routes[{r.route_id}] states a likely answer '
                                 f'("{ROUTE_HINT.search(text).group(0)}"); a route says what to observe, not which outcome')
        if o.measured_best_by == 'specialised_model' and not any(r.method in {'specialised_model', 'built_tool'} for r in o.routes):
            raise ValueError(f'deciding_observations[{i}] is marked specialised_model but lists no route that uses a '
                             'specialised model or a built tool')
    if len(route_ids) != len(set(route_ids)):
        raise ValueError('route_id values must be unique across deciding_observations')
    for plan in report.requirement_plans:
        if plan.measurement_spec and set(plan.measurement_spec.route_ids) - set(route_ids):
            raise ValueError(f'{plan.requirement_id}: measurement_spec.route_ids must name routes in deciding_observations')
    plan_ids = [p.requirement_id for p in report.requirement_plans]
    if len(plan_ids) != len(set(plan_ids)) or set(plan_ids) != set(requirements):
        raise ValueError('Provide exactly one testing plan for every requirement')
    from model_library import configured
    if configured() is not None:
        missing = [p.requirement_id for p in report.requirement_plans if not p.cache_check.strip()]
        if missing:
            raise ValueError('Record each task\'s model_library_capability result and decision in cache_check: '
                             + ', '.join(missing))
    candidates = {c.repository_id: c for c in report.external_candidates}
    if len(candidates) != len(report.external_candidates):
        raise ValueError('Candidate repository IDs must be unique')

    def eligible(repository_id, requirement_id, path):
        candidate = candidates.get(repository_id)
        index = next((i for i, c in enumerate(report.external_candidates) if c.repository_id == repository_id), None)
        context = f'{path} (requirement {requirement_id}; repository {repository_id}; external_candidates[{index}]): '
        if candidate is None or requirement_id not in candidate.requirement_ids:
            raise ValueError(context + 'Selected candidate must be assessed for the referenced requirement')
        if candidate.decision not in {'shortlist', 'conditional'}:
            raise ValueError(context + 'Selected candidates must have shortlist or conditional decisions')
        quality = quality_for(candidate.model_dump(), requirement_id)
        if not quality['eligible']:
            raise ValueError(context + 'Model quality gate for selected candidate: ' + '; '.join(quality['reasons']))

    for plan_index, plan in enumerate(report.requirement_plans):
        path = f'requirement_plans[{plan_index}]'
        requirement = requirements[plan.requirement_id]
        if len(plan.current_tools) != len(set(plan.current_tools)) or not set(plan.current_tools) <= set(requirement.current_tools):
            raise ValueError('Plan current_tools must be unique tools assessed for this requirement')
        if plan.status == 'build_custom_measurement':
            if plan.measurement_spec is None:
                raise ValueError(f'{path}: build_custom_measurement needs a measurement_spec (what, inputs, '
                                 'output_schema, validation_plan)')
            if requirement.adequacy == 'sufficient':
                raise ValueError(f'{path}: the current tools were assessed sufficient for {requirement.id}; '
                                 'build only for a gap')
            if not any(o.measured_best_by == 'specialised_model' for o in report.deciding_observations):
                raise ValueError(f'{path}: build only for a deciding observation marked specialised_model')
            spec_text = ' '.join(str(v or '') for v in plan.measurement_spec.model_dump().values())
            if ANSWER_HINT.search(spec_text):
                raise ValueError(f'{path}.measurement_spec states an answer or option ("{ANSWER_HINT.search(spec_text).group(0)}"); '
                                 'describe only what to measure and how to check it')
        elif plan.measurement_spec is not None:
            raise ValueError(f'{path}: measurement_spec belongs only to build_custom_measurement plans')
        if plan.status == 'test_external_candidates':
            if plan.first_candidate is None:
                raise ValueError('External testing requires a first candidate')
        elif plan.first_candidate is not None or plan.fallback_candidates:
            raise ValueError('Plans without external testing cannot select first/fallback candidates')
        if plan.status == 'use_current_tools' and (not plan.current_tools or requirement.adequacy != 'sufficient'):
            raise ValueError(f'{path}.status (requirement {requirement.id}, adequacy={requirement.adequacy}): '
                             'use_current_tools requires tools assessed as sufficient. Preserve genuine uncertainty; '
                             'select a plan consistent with the evidence rather than relabeling adequacy to pass.')
        choices = ([plan.first_candidate] if plan.first_candidate else []) + plan.fallback_candidates
        choice_ids = [c.repository_id for c in choices]
        if len(choice_ids) != len(set(choice_ids)):
            raise ValueError('First and fallback candidates must be distinct')
        if plan.first_candidate:
            eligible(plan.first_candidate.repository_id, plan.requirement_id, path + '.first_candidate')
        for i, choice in enumerate(plan.fallback_candidates):
            eligible(choice.repository_id, plan.requirement_id, f'{path}.fallback_candidates[{i}]')
        complements = set()
        for i, tool in enumerate(plan.complementary_tools):
            if tool.requirement_id not in requirements:
                raise ValueError('Complement references unknown requirement')
            if (tool.current_tool is None) == (tool.repository_id is None):
                raise ValueError('Complement must name exactly one current tool or repository')
            if tool.current_tool is not None and tool.current_tool not in requirements[tool.requirement_id].current_tools:
                raise ValueError('Complement current tool must be assessed for its requirement')
            if tool.repository_id is not None:
                eligible(tool.repository_id, tool.requirement_id, f'{path}.complementary_tools[{i}]')
                if tool.requirement_id == plan.requirement_id and tool.repository_id in choice_ids:
                    raise ValueError('An alternative cannot also be its own complement')
            key = (tool.requirement_id, tool.current_tool, tool.repository_id)
            if key in complements:
                raise ValueError('Complementary tools must be distinct')
            complements.add(key)


def validate_report(report, workspace):
    report = ProbeReport.model_validate(report)
    catalog = current_catalog()
    for r in report.requirements:
        if not set(r.current_tools) <= catalog.keys():
            raise ValueError(f'{r.id}: use current_tools IDs from probe_catalog: ' + ', '.join(sorted(catalog)))
    validate_plans(report)
    base_input = report.model_dump(exclude={'requirement_plans', 'deciding_observations'})
    # The base validator only knows the harness inventory; the answering agent's own tools were
    # checked above, so they stand in as source inspection there and are restored afterwards.
    for r in base_input['requirements']:
        r['current_tools'] = [t if t not in AGENT_TOOL_IDS else 'source_inspection' for t in r['current_tools']]
    result = validate_base_report(base_input, workspace)
    for r, original in zip(result['report']['requirements'], report.requirements):
        r['current_tools'] = list(original.current_tools)
    result.update(schema_version=4, probe_variant='ranked')
    incomplete = set(result['research_coverage']['incomplete_requirement_ids'])
    for plan in report.requirement_plans:
        if plan.requirement_id in incomplete and plan.status == 'no_suitable_candidate':
            raise ValueError(f'{plan.requirement_id}: discovery is incomplete; use research_incomplete and explain the search/lead gaps.')
        if plan.requirement_id in incomplete and not plan.unresolved_gaps:
            raise ValueError(f'{plan.requirement_id}: record incomplete research in unresolved_gaps, even when a candidate was selected.')
    result['report']['deciding_observations'] = [o.model_dump() for o in report.deciding_observations]
    result['report']['requirement_plans'] = [p.model_dump() for p in report.requirement_plans]
    result['validation_scope'] += ' All external selections, including complements, must pass the same documented quality gate. Testing priorities remain provisional.'
    return result


def save_report(report, workspace):
    result = validate_report(report, workspace)
    write_json(Path(workspace) / 'probe_report.json', result)
    return {'status': 'recorded', 'requirements': len(result['report']['requirements']),
            'candidates': len(result['report']['external_candidates']),
            'requirement_plans': len(result['report']['requirement_plans']),
            'note': result['validation_scope']}


def plans_markdown(report):
    candidates = {c['repository_id']: c['repository'] for c in report['external_candidates']}

    def label(repository_id):
        repo = candidates[repository_id]
        return f"[{repo['repo_id']}]({repo['url']})"

    def choice_lines(choice):
        lines = ['', choice['reason'], '', '**Prerequisites:**']
        lines += ['- ' + s for s in choice['prerequisite_conditions']] or ['- None identified.']
        lines += ['', '**Validation before use:** ' + choice['validation_test'], '']
        return lines

    lines = []
    if report.get('deciding_observations'):
        lines += ['## Observations that decide the answer', '']
        for o in report['deciding_observations']:
            lines += [f"- {o['observation']} (time scale: {o['time_scale']}; best measured by: "
                      f"{o['measured_best_by']}): {o['reason']}"]
            for r in o.get('routes', []):
                lines += [f"  - route {r['route_id']} ({r['method']}, {r['effort']} effort): {r['observe']}"
                          + (f" [tools: {', '.join(r['tools'])}]" if r['tools'] else '')
                          + f"; may fail if: {'; '.join(r['failure_modes'])}"]
        lines += ['']
    lines += ['## Testing priorities by requirement', '',
              'Provisional testing order, not measured performance. No models have been run.', '']
    for plan in report['requirement_plans']:
        lines += [f"### {plan['requirement_id']}: {plan['status']}", '', plan['comparison_summary'], '']
        if plan['current_tools']:
            lines += ['Current tools: ' + ', '.join(plan['current_tools']), '']
        if plan.get('measurement_spec'):
            spec = plan['measurement_spec']
            lines += ['**Tool to build:** ' + spec['what'], '', '- Inputs: ' + spec['inputs'],
                      '- Called with: ' + spec['parameters'], '- Output: ' + spec['output_schema'],
                      '- Validation: ' + spec['validation_plan']]
            if spec.get('specialists'):
                lines += ['- Specialists it may use: ' + ', '.join(spec['specialists'])]
            if spec.get('recipe_hint'):
                lines += ['- Cached recipe: ' + spec['recipe_hint']]
            lines += ['']
        if plan['first_candidate']:
            first = plan['first_candidate']
            lines += ['**First candidate to test:** ' + label(first['repository_id'])]
            lines += choice_lines(first)
        else:
            lines += ['**First candidate to test:** None.', '']
        for i, fallback in enumerate(plan['fallback_candidates'], 1):
            lines += [f"**Fallback {i}:** " + label(fallback['repository_id']), '',
                      '**Switch when:** ' + fallback['switch_trigger']]
            lines += choice_lines(fallback)
        if plan['complementary_tools']:
            lines += ['**Complementary tools:**', '']
            for tool in plan['complementary_tools']:
                name = tool['current_tool'] if tool['current_tool'] is not None else label(tool['repository_id'])
                lines += [f"- {name} ({tool['requirement_id']}): {tool['purpose']}"]
            lines += ['']
        if plan['unresolved_gaps']:
            lines += ['**Unresolved gaps:**', ''] + ['- ' + s for s in plan['unresolved_gaps']] + ['']
    return '\n'.join(lines)
