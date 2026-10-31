"""Auditable research stages and named upstream leads; no network or inference."""
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sam3_jobs import write_json
from candidate_queue import CandidateQueue, normalized_name

WORKFLOW_VERSION = 2
MAX_SHORTLIST = 3


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class SearchBrief(StrictModel):
    requirement_id: str
    use_case: str = Field(min_length=1)
    # One specific query plus a broader reformulation avoids a single brittle search.
    queries: list[str] = Field(min_length=2, max_length=4)


class DiscoveryLead(StrictModel):
    name: str = Field(min_length=1)
    requirement_ids: list[str] = Field(min_length=1)
    source_document_id: str | None
    source_url: str | None
    source_quote: str | None = Field(min_length=8, max_length=600)
    upstream_queries: list[str]
    repository_id: str | None
    status: Literal['pending', 'assessed', 'ruled_out', 'unresolved']
    finding: str = Field(min_length=1)


GUIDANCE = '''
STAGED MODEL RESEARCH (checkpoint each stage with probe_research_stage):
1. ASSESS. Inspect the video and question, read probe_catalog, and save
video_assessment, question_semantics, ambiguities and requirements with
probe_report_patch. Decide what the existing tools can supply before searching.
Read probe_catalog.training_evidence when present: models recommended, or rated
useful/uncertain/unusable after source-frame validation, on earlier training videos
of the same domain and similar format. Add recommended and useful-rated models for a
matching domain to your candidate list first; prefer them over unrated or
poorly rated alternatives when documentation and fit are otherwise comparable. Still
verify each one's documentation and fit for this video as usual.
If the question depends on WHO performed object events (e.g. which or how many
players touched a ball), plan an object/ball tracker AND a person detector/tracker
as a complementary tool: inference can feed the tracker's completed output into the
person model (input_requests) to attribute contacts to nearby people.
Save search_briefs: one per insufficient/uncertain requirement, each with a use_case
derived from observed conditions and 2-4 concise queries (a specific query and a
broader reformulation). No briefs are needed when all tools suffice. Use
probe_candidates_add to SAVE every named model you already propose to investigate,
including names recalled from prior knowledge; a name and reason are enough, no
source or benchmark is needed yet. Use [] if you have no initial suggestions.
This writes candidate_models.json and creates pending discovery_leads rows for you.
Then call probe_research_stage(stage="discover"). Planning prose is not the saved
candidate list: turn every proposed model name into an entry immediately.
2. DISCOVER. Execute the briefs using general web_search FIRST. Search for models
and papers for the specific capability, observed domain/conditions, input and
required output. Broaden sparse results; GitHub/HF metadata search supplements
general search, not replaces it. Read promising sources. Record promising named
models immediately with probe_candidates_add, even if mentioned only inside another
project or paper. Add source_document_id, source_url and exact source_quote to its
created discovery_leads row when available; these may be null before investigation.
Do not discard a promising name just because verification has not happened yet.
Do not stop after
finding one promising downstream pipeline. Compare established and newer options.
The discovery list has NO three-model cap; the cap applies only to the FINAL
shortlist. Read probe_candidates_read and checkpoint stage="verify" to hand off
the saved candidate list. Do not write external_candidates quality assessments
before that handoff. Add new names if later evidence reveals another lead.
3. VERIFY. CACHE CHECK first: for EVERY capability of EVERY task, including tasks
the current tools cover, call model_library_capability (with the observed domain).
It lists cached models for that capability with use case, license, ratings per
footage domain and whether a working integration recipe exists. Add a cached model
worth testing with probe_candidates_add and verify it like any other lead; for a
task the current tools cover, add a cached model rated useful on a matching domain
as a complementary tool or say why not. Record what each check found and decided in
that task's plan (cache_check). Then read probe_candidates_read and work through its pending_models,
starting with next_model. Do not generate a different list from memory. Follow
EACH saved model name to its original project/model card,
paper (including arXiv full text/PDF), and checkpoint/inference documentation.
Use name-directed web searches containing the saved name or one of its registered
aliases, and record the actual strings in upstream_queries,
or directly open and read its upstream repository. A downstream project's missing
fine-tuned weights says nothing about availability of the original model's weights.
Keep these variants and their benchmark claims distinct. Read the full relevant
benchmark table: heading, model row, domain subset, threshold, split and protocol.
Explicitly compare this video's requirements against each model's documented
conditions using the compatibility comparisons in MODEL QUALITY GATE below.
Record release year when documented, training/purpose, domain and input fit,
quantitative performance, available weights, inference, license and compute.
Assess each verified repository in external_candidates; link the lead via
repository_id and status=assessed. For an explicitly irrelevant lead use ruled_out
with documentary evidence and the reason. Failed access or absent verification is
unresolved, not proof of unsuitability. No pending leads may be silently dropped.
Keep every promising named model encountered in this audit, including upstream
models mentioned in downstream READMEs and relevant paper comparisons.
4. FILTER AND SELECT. Discard from recommendations models without verified
documentation AND applicable quantitative results, unsupported training/purpose
or domain fit, unavailable weights/inference, or a demonstrably dominating
alternative. Keep excluded models and reasons in the research audit. Only claim
dominance with comparable evidence and no relevant compensating advantage;
different benchmarks cannot establish it. An older/lower-scoring model may remain
a fallback for a documented input, compute, licensing or robustness tradeoff.
Keep at most THREE distinct external models per question across all first choices,
fallbacks and external complements, not three for every requirement. Fewer or zero
is valid; never pad the list. Prefer coverage of the actual capability gaps. Any
uncovered requirement stays explicit. Save final candidates/plans, resolve the
lead statuses, then call probe_research_stage(stage="select") and submit the draft.
Failed/empty searches and unresolved leads make research incomplete. A completed
report may honestly describe incomplete research; it cannot claim that no suitable
model exists. Repeat/reformulate failed searches where useful, without retry loops.
No model downloads, installation, inference, or answers during any stage.
'''


def _read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _norm(text):
    return ' '.join(text.split()).casefold()


def validate_briefs(requirements, briefs):
    known = {r.id: r for r in requirements}
    ids = [b.requirement_id for b in briefs]
    needed = {r.id for r in requirements if r.adequacy != 'sufficient'}
    if len(ids) != len(set(ids)) or not needed <= set(ids) or not set(ids) <= known.keys():
        raise ValueError('search_briefs needs one brief for every insufficient/uncertain requirement; use known requirement IDs.')
    for brief in briefs:
        if len({_norm(q) for q in brief.queries if q.strip()}) != len(brief.queries):
            raise ValueError('Use distinct, nonempty specific/broader queries in each search brief.')


def validate_discovery(requirements, briefs, research):
    validate_briefs(requirements, briefs)
    capabilities = {r.id: r.capabilities for r in requirements}
    web = {(h['capability'], _norm(h['query'])) for h in research['history'] if h['action'] == 'web_search'}
    for brief in briefs:
        for query in brief.queries:
            if not any((c, _norm(query)) in web for c in capabilities[brief.requirement_id]):
                raise ValueError(f'Research the capability with general web_search for {brief.requirement_id}: {query}')


def validate_leads(requirements, leads, candidates, research, *, final, seeds=None):
    known = {r.id: r for r in requirements}
    assessed = {c.repository_id: c for c in candidates}
    names = set()
    for lead in leads:
        if _norm(lead.name) in names:
            raise ValueError('Keep one discovery lead per named model, linking all relevant requirements.')
        names.add(_norm(lead.name))
        if not set(lead.requirement_ids) <= known.keys():
            raise ValueError(f'{lead.name}: unknown requirement in discovery lead')
        if lead.source_document_id:
            doc = research['documents'].get(lead.source_document_id, {})
            content = doc.get('content', '')
            repo = research['repositories'].get(doc.get('repository_id'), {})
            urls = {doc.get('url'), doc.get('requested_url'), repo.get('url')}
            if not lead.source_quote or lead.source_url not in urls or _norm(lead.source_quote) not in _norm(content):
                raise ValueError(f'{lead.name}: cite the actual saved document URL/repository and source quote')
        elif lead.source_url is not None or lead.source_quote is not None:
            if not lead.source_url or not lead.source_quote:
                raise ValueError(f'{lead.name}: provide both source_url and source_quote, or leave both null until investigated')
            items = [item for h in research['history'] if h['action'] == 'web_search'
                     for item in h.get('results', []) if item['url'] == lead.source_url]
            if not any(_norm(lead.source_quote) in _norm(item['title'] + ' ' + item['snippet']) for item in items):
                raise ValueError(f'{lead.name}: discovery source must be an actual search result or saved document')
        if not final:
            continue
        if lead.status == 'pending':
            raise ValueError(f'{lead.name}: follow the upstream lead and record its disposition before selection')
        histories = [h for h in research['history'] if h['action'] == 'web_search'
                     and h['capability'] in {c for r in lead.requirement_ids for c in known[r].capabilities}]
        if any(not any(_norm(q) == _norm(h['query']) for h in histories) for q in lead.upstream_queries):
            raise ValueError(f'{lead.name}: upstream_queries must name searches actually attempted for this capability')
        direct = lead.repository_id and any(d.get('repository_id') == lead.repository_id
                                           for d in research['documents'].values())
        seed = (seeds or {}).get(normalized_name(lead.name), {})
        search_names = [lead.name] + seed.get('aliases', [])
        targeted = any((' ' + normalized_name(name) + ' ') in (' ' + normalized_name(query) + ' ')
                       for name in search_names for query in lead.upstream_queries)
        if not targeted and not direct:
            raise ValueError(f'{lead.name}: perform a targeted upstream search or read its original repository')
        if lead.status == 'assessed':
            candidate = assessed.get(lead.repository_id)
            if not candidate or not set(lead.requirement_ids) <= set(candidate.requirement_ids):
                raise ValueError(f'{lead.name}: assessed lead must link to an external candidate for its requirements')
        elif lead.status == 'ruled_out' and not lead.source_document_id:
            raise ValueError(f'{lead.name}: a search snippet alone cannot verify a rejection; read documentation or mark unresolved')
    if final:
        linked = {lead.repository_id for lead in leads if lead.status == 'assessed'}
        if not assessed.keys() <= linked:
            raise ValueError('Record a named, assessed discovery lead for every external candidate')
        if sum(c.decision in {'shortlist', 'conditional'} for c in candidates) > MAX_SHORTLIST:
            raise ValueError('Keep at most three distinct external models per question; retain the rest as excluded assessments')


def research_coverage(requirements, briefs, leads, research):
    incomplete = set()
    capabilities = {r.id: r.capabilities for r in requirements}
    latest = {(h['capability'], _norm(h['query'])): h for h in research['history'] if h['action'] == 'web_search'}
    queries = [(b.requirement_id, q) for b in briefs for q in b.queries]
    queries += [(r, q) for lead in leads for r in lead.requirement_ids for q in lead.upstream_queries]
    for rid, query in queries:
        if not any(latest.get((c, _norm(query)), {}).get('status') == 'complete' for c in capabilities[rid]):
            incomplete.add(rid)
    for lead in leads:
        if lead.status in {'pending', 'unresolved'}:
            incomplete.update(lead.requirement_ids)
    failures = [h for h in research['history'] if h['action'] == 'web_search' and h.get('status') != 'complete']
    return {'status': 'incomplete' if incomplete else 'documented_search_completed',
            'incomplete_requirement_ids': sorted(incomplete), 'search_failures': failures,
            'note': 'Search coverage is bounded, never proof that no other suitable model exists.'}


class ResearchWorkflow:
    def __init__(self, workspace):
        self.workspace = Path(workspace)
        self.path = self.workspace / 'probe_workflow.json'

    def require_started(self):
        if not self.path.exists():
            raise ValueError('Assess the video/current tools, save requirements and search_briefs, then call probe_research_stage(stage="discover") before research.')

    def advance(self, stage):
        # Import lazily to keep the shared report schema free of circular imports.
        from report import VideoAssessment, Requirement, Candidate, validate_assessment
        draft = _read(self.workspace / 'probe_report_draft.json', {})
        assessment = VideoAssessment.model_validate(draft.get('video_assessment'))
        requirements = [Requirement.model_validate(r) for r in draft.get('requirements', [])]
        if not requirements or not draft.get('question_semantics'):
            raise ValueError('Save the question semantics and requirements before starting research')
        validate_assessment(assessment, requirements, self.workspace)
        briefs = [SearchBrief.model_validate(b) for b in draft.get('search_briefs', [])]
        leads = [DiscoveryLead.model_validate(l) for l in draft.get('discovery_leads', [])]
        validate_briefs(requirements, briefs)
        state = _read(self.path, {'version': WORKFLOW_VERSION, 'stages': []})
        if state.get('version') != WORKFLOW_VERSION:
            if stage != 'discover':
                raise ValueError('Restart at discover using the saved candidate queue for this workflow version')
            state = {'version': WORKFLOW_VERSION, 'stages': []}
        queue = CandidateQueue(self.workspace)
        seeds = queue.validate(leads)
        research = _read(self.workspace / 'model_repositories.json', {'history': [], 'repositories': {}, 'documents': {}})
        if stage == 'discover':
            state['assessment'] = {'video_assessment': assessment.model_dump(),
                                   'requirements': [r.model_dump() for r in requirements],
                                   'search_briefs': [b.model_dump() for b in briefs]}
        elif stage in {'verify', 'select'}:
            prerequisite = 'discover' if stage == 'verify' else 'verify'
            if prerequisite not in state['stages']:
                raise ValueError(f'Complete the {prerequisite} checkpoint before {stage}')
            validate_discovery(requirements, briefs, research)
            candidates = [Candidate.model_validate(c) for c in draft.get('external_candidates', [])] if stage == 'select' else []
            validate_leads(requirements, leads, candidates, research, final=stage == 'select', seeds=seeds)
            if stage == 'verify':
                state['discovery_candidates'] = queue.load()['candidates']
        else:
            raise ValueError('Use discover, verify, or select')
        if stage not in state['stages']:
            state['stages'].append(stage)
        recorded = set(state.get('lead_names', []))
        if stage == 'select' and not recorded <= {_norm(l.name) for l in leads}:
            raise ValueError('Keep every previously recorded discovery lead, including exclusions and unresolved models')
        state['lead_names'] = sorted(recorded | {_norm(l.name) for l in leads})
        state['stage'] = stage
        write_json(self.path, state)
        (self.workspace / 'probe_report.json').unlink(missing_ok=True)
        return {'stage': stage, 'recorded': True,
                'coverage': research_coverage(requirements, briefs, leads, research),
                'candidate_queue': queue.read(),
                'shortlist_limit': MAX_SHORTLIST}


def validate_workflow(report, workspace, research):
    state = _read(Path(workspace) / 'probe_workflow.json', {})
    if state.get('version') != WORKFLOW_VERSION or state.get('stage') != 'select':
        raise ValueError('Complete discover, verify and select using probe_research_stage before submitting')
    seeds = CandidateQueue(workspace).validate(report.discovery_leads)
    if not set(state.get('lead_names', [])) <= {_norm(l.name) for l in report.discovery_leads}:
        raise ValueError('A previously recorded discovery lead was dropped; keep its disposition in the audit')
    validate_discovery(report.requirements, report.search_briefs, research)
    validate_leads(report.requirements, report.discovery_leads, report.external_candidates, research, final=True, seeds=seeds)
    coverage = research_coverage(report.requirements, report.search_briefs, report.discovery_leads, research)
    if coverage['incomplete_requirement_ids'] and not report.remaining_gaps:
        raise ValueError('Document incomplete discovery/unresolved upstream leads in remaining_gaps')
    return coverage


def register_workflow_tools(server, workspace):
    workflow = ResearchWorkflow(workspace)

    @server.tool()
    def probe_research_stage(stage: Literal['discover', 'verify', 'select']) -> dict:
        """Checkpoint stages using the saved report draft. Discover requires inspected
        video/current-tool assessments and search_briefs; verify requires general web
        discovery queries and source-backed named leads; select requires every lead
        resolved/explicitly unresolved and at most three shortlisted models.
        Continue research if new leads emerge. Never upgrade uncertainty to pass.
        """
        return workflow.advance(stage)
