"""Version 4 probe reports: staged discovery and a compact verified shortlist."""
from pathlib import Path
import sys
from typing import Literal

BASE = Path(__file__).resolve().parents[1] / 'video_mcp_probe'
V2 = BASE.parent / 'video_mcp_v2'
sys.path[:0] = [str(BASE), str(V2)]

from pydantic import Field
from report import (CATALOG, GUIDANCE as BASE_GUIDANCE, ProbeReport as BaseReport,
                    StrictModel, validate_report as validate_base_report)
from sam3_jobs import write_json
from model_quality import quality_for

GUIDANCE = BASE_GUIDANCE + '''
RANKED TESTING PLAN (required for every requirement):
Return exactly one requirement_plan per requirement, using its requirement_id.
Choose test_external_candidates, use_current_tools, no_suitable_candidate, or
research_incomplete. Use research_incomplete when no selection is defensible and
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


class RequirementPlan(StrictModel):
    requirement_id: str
    status: Literal['test_external_candidates', 'use_current_tools', 'no_suitable_candidate', 'research_incomplete']
    first_candidate: CandidateTest | None
    fallback_candidates: list[FallbackTest]
    current_tools: list[str]
    complementary_tools: list[ComplementaryTool]
    comparison_summary: str = Field(min_length=1)
    unresolved_gaps: list[str]
    cache_check: str = ''


class ProbeReport(BaseReport):
    requirement_plans: list[RequirementPlan] = Field(min_length=1)


def validate_plans(report):
    requirements = {r.id: r for r in report.requirements}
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
    validate_plans(report)
    result = validate_base_report(report.model_dump(exclude={'requirement_plans'}), workspace)
    result.update(schema_version=4, probe_variant='ranked')
    incomplete = set(result['research_coverage']['incomplete_requirement_ids'])
    for plan in report.requirement_plans:
        if plan.requirement_id in incomplete and plan.status == 'no_suitable_candidate':
            raise ValueError(f'{plan.requirement_id}: discovery is incomplete; use research_incomplete and explain the search/lead gaps.')
        if plan.requirement_id in incomplete and not plan.unresolved_gaps:
            raise ValueError(f'{plan.requirement_id}: record incomplete research in unresolved_gaps, even when a candidate was selected.')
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

    lines = ['## Testing priorities by requirement', '',
             'Provisional testing order, not measured performance. No models have been run.', '']
    for plan in report['requirement_plans']:
        lines += [f"### {plan['requirement_id']}: {plan['status']}", '', plan['comparison_summary'], '']
        if plan['current_tools']:
            lines += ['Current tools: ' + ', '.join(plan['current_tools']), '']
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
