"""Evidence requirements for recommending external models; no inference or network."""
from datetime import datetime, timezone
from decimal import Decimal
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

QUALITY_POLICY_VERSION = 4
# Version 4 added the license gate; cached research facts from version 3 stay valid.
CACHED_FACTS_VERSION = 3


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class Evidence(StrictModel):
    document_id: str
    quote: str = Field(min_length=8, max_length=600)
    supports: str = Field(min_length=1)


class Release(StrictModel):
    year: int | None = Field(ge=1900, le=2100)
    kind: Literal['model_release', 'checkpoint_release', 'repository_created', 'unknown']
    citation: Evidence | None


class Benchmark(StrictModel):
    metric: str = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)
    unit: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    split: str = Field(min_length=1)
    protocol: str = Field(min_length=1)
    evaluated_model: str = Field(min_length=1)
    applies_to_candidate: bool
    requirement_ids: list[str] = Field(min_length=1)
    assessment: Literal['meets_need', 'below_need', 'uncertain']
    relevance_and_limitations: str = Field(min_length=1)
    citations: list[Evidence] = Field(min_length=1)


class DomainEvidence(StrictModel):
    requirement_id: str
    status: Literal['supported', 'uncertain', 'mismatch']
    rationale: str = Field(min_length=1)
    inspection_ids: list[str] = Field(min_length=1)
    citations: list[Evidence]


class Comparison(StrictModel):
    repository_id: str
    requirement_ids: list[str] = Field(min_length=1)
    benchmark_comparability: Literal['same_protocol', 'not_comparable', 'unknown']
    conclusion: Literal['candidate_preferred', 'alternative_dominates', 'tradeoff', 'inconclusive']
    rationale: str = Field(min_length=1)


PROFILE_ASPECTS = ('use_case', 'training_domain', 'strength', 'weakness', 'compute')
# A profile describes the model for any future question, never the current video.
VIDEO_SPECIFIC = re.compile(r'\b(this|the|our|current|target) (video|clip|footage|question|task)\b', re.I)


class ProfileItem(StrictModel):
    aspect: Literal[PROFILE_ASPECTS]
    statement: str = Field(min_length=8, max_length=300)
    citation: Evidence


class ModelQuality(StrictModel):
    release: Release
    benchmarks: list[Benchmark]
    domain_evidence: list[DomainEvidence] = Field(min_length=1)
    weights_status: Literal['available', 'missing', 'unknown']
    weights_citations: list[Evidence]
    inference_status: Literal['documented', 'missing', 'unknown']
    inference_citations: list[Evidence]
    # Use needs a license granting it; public code without one is all rights reserved.
    license_status: Literal['permits_use', 'restricted', 'none_found', 'unknown']
    license_name: str = Field(min_length=1, max_length=200)
    license_citations: list[Evidence]
    # Video-independent description, cached for later questions.
    profile: list[ProfileItem] = Field(min_length=1, max_length=16)
    comparisons: list[Comparison]
    recent_alternatives_review: str = Field(min_length=1)
    # Explicitly acknowledge research limitations rather than inventing evidence.
    research_limitations: list[str]


GUIDANCE = '''
MODEL QUALITY GATE (required for every external candidate):
Discovery is not recommendation. Research release dates as comparison metadata,
and distinguish model/checkpoint release from repository creation. Cite a release
year when documented; otherwise use year=null, kind=unknown, citation=null and
record the limitation. Unknown release dates do NOT disqualify a candidate. Do not
search unrelated copyright/build dates merely to fill this field. Compare newer
and established alternatives; recency, stars and
downloads are not quality evidence. Record recent_alternatives_review and compare
at least one other assessed candidate for the same capability before recommending.
For each benchmark report the exact published metric, numeric value and unit,
dataset/split, evaluation protocol, evaluated model/checkpoint, applicability to
THIS candidate, and which requirements the score supports. Cite source words
containing the metric, value, dataset and model name; whitespace/line wrapping may
differ but words, numbers and punctuation must match. For tables use separate short
citations for the relevant headings, model row and caption/protocol as needed;
they need not fit in one quote. Use document_search and document_read to retrieve
the full relevant table section before concluding that evidence is missing.
Do not transfer a base-model
score to an untested fine-tune. Explain why the result meets the requirement's
precision, with limitations. Scores from incompatible protocols are not rankings.
Set comparison.conclusion to candidate_preferred, alternative_dominates, tradeoff,
or inconclusive. alternative_dominates means the alternative is verified suitable,
has comparable better performance, and has no relevant disadvantage in input fit,
compute, availability or integration. Exclude that dominated candidate from the
shortlist. Use tradeoff, with a concrete rationale, when keeping a fallback despite
a lower comparable score. Never infer dominance from unrelated benchmark numbers.
For each linked requirement, explicitly align the video/task with this exact
model/checkpoint in domain_evidence.rationale. Use compact comparisons:
observed/required -> documented model conditions -> match, adaptable, mismatch or
unknown -> consequence for this requirement. Cite inspected video and primary docs.
Cover relevant task subtypes (e.g. volleyball vs beach volleyball), indoor/outdoor
environment, viewpoint/lighting/background, RGB/grayscale input, native target size,
blur/occlusion, frame rate/sequence length, and required outputs/precision. Explain
irrelevant differences briefly; do not demand an identical domain for unrelated
capabilities. Identify training purpose and benchmark conditions separately.
Distinguish input compatibility from evidence of performance: RGB can be converted
to grayscale for a compatible ball tracker, but that discards colour cues and
cannot itself supply colour-based team identity. State which RGB tool supplies
those cues if needed. Grayscale is not automatically unsuitable. Resizing does
not recover lost detail or verify transfer between environments/task subtypes.
An untested material domain difference stays uncertain; runnable inputs or a
shared task name do not make domain_evidence supported. Changing uncertain to
supported requires new supporting evidence, not a more permissive interpretation
to retain a recommendation. Keep documented facts, adaptations and assumptions
distinct. Record compatibility in existing fields; do not duplicate the report.
LICENSE: read the repository's LICENSE file (repository_files lists it) and any
separate weights/model-card terms, then cite the grant. Set license_name to the
license as written. permits_use: an open-source license (MIT, Apache, BSD, GPL,
AGPL, CeCILL, ...) or terms allowing non-commercial research use (CC BY-NC,
research-only model cards), covering BOTH the code and the weights we would run;
where the weights carry separate terms, the more restrictive terms apply.
restricted: "all rights reserved", "viewing/reference only", use requiring
permission, an application or acceptance of terms. none_found: no license file or
grant was found. Public visibility on GitHub/Hugging Face is NOT permission; code
without a license is all rights reserved. unknown: the license could not be read.
Only permits_use may be shortlisted or conditional.
PROFILE: describe the model itself so a later question in any domain can judge it:
use_case (task, outputs, typical inputs), training_domain (data, sport/setting,
viewpoint, resolution), strength and weakness (documented accuracy, robustness,
failure modes, limits) and compute. One short statement per item, each citing
the documentation. At least one use_case. Never mention the current video or
question here; fit to this video belongs in domain_evidence.
Document actual weights and inference instructions with citations. Record unknowns
honestly. Only candidates with applicable performance
evidence meeting the requirement, available weights, documented inference, a cited
license permitting use, an assessed alternative and a domain fit that is not a
mismatch can be shortlist/conditional. Shortlist needs documented (supported) fit to
this footage. When fit is uncertain only because no benchmark matches these exact
conditions (lighting, resolution, viewpoint, occlusion), choose conditional: the
inference stage runs the model on this video and validates it, which is how that
uncertainty gets resolved. Conditional means integration or on-video validation
remains, not missing quality evidence. Otherwise choose insufficient_documentation or reject and retain
the candidate only as unverified research. This applies equally to FIRST choices,
FALLBACKS and EXTERNAL COMPLEMENTARY tools; optional tools get no exemption.
Do not force a winner. Existing tools may suffice; otherwise report the unresolved
gap. No downloads or inference: passing this documentation gate is not validation
on the target video. Missing evidence is not proof of poor model performance.
'''


def license_permits_use(quality):
    return quality.get('license_status') == 'permits_use' and bool(quality.get('license_citations'))


def quality_for(candidate, requirement_id):
    """Derive eligibility from evidence fields, never a self-reported quality label."""
    q = candidate.get('quality')
    if not q:
        return {'status': 'unverified', 'eligible': False,
                'reasons': ['No structured quality evidence; legacy assessment requires new research.']}
    gaps = []
    release = q['release']
    metadata_warnings = []
    if release['year'] is None or release['kind'] == 'unknown':
        metadata_warnings.append('Model/checkpoint release date is unknown; recency comparison is limited.')
    elif release['kind'] == 'repository_created':
        metadata_warnings.append('Repository creation date is known; model/checkpoint release date remains unknown.')
    if not any(b['applies_to_candidate'] and b['assessment'] == 'meets_need'
               and requirement_id in b['requirement_ids'] for b in q['benchmarks']):
        gaps.append('No applicable benchmark supporting this requirement.')
    fit = next((d for d in q['domain_evidence'] if d['requirement_id'] == requirement_id), None)
    # Uncertain transfer to this footage is what on-video validation in inference tests, so it
    # allows a conditional selection; only a documented fit allows shortlist, and a mismatch blocks.
    conditional_only = bool(fit) and fit['status'] == 'uncertain'
    if not fit or fit['status'] == 'mismatch' or (fit['status'] == 'supported' and not fit['citations']):
        gaps.append('Video-domain suitability is unsupported or mismatched.')
    if q['weights_status'] != 'available' or not q['weights_citations']:
        gaps.append('Available weights are not evidenced.')
    if q['inference_status'] != 'documented' or not q['inference_citations']:
        gaps.append('Inference instructions are not evidenced.')
    if not license_permits_use(q):
        gaps.append('No cited license permits use of the code and weights.')
    if not any(requirement_id in x['requirement_ids'] for x in q['comparisons']):
        gaps.append('No assessed alternative was compared.')
    if any(requirement_id in x['requirement_ids'] and x.get('conclusion') == 'alternative_dominates'
           for x in q['comparisons']):
        gaps.append('A verified comparable alternative dominates this candidate for this requirement.')
    return {'status': 'unverified' if gaps else 'documented_candidate',
            'eligible': not gaps, 'conditional_only': conditional_only and not gaps,
            'reasons': gaps, 'metadata_warnings': metadata_warnings}


def normalize_whitespace(text):
    return ' '.join(text.split())


def comparable_text(text):
    """Case, punctuation, spacing and surrounding quotation marks do not change a cited name."""
    text = str(text).strip().strip('"\'`“”‘’')
    return ' '.join(re.sub(r'[^\w]+', ' ', text.casefold()).split())


def citation_error(citation, repository_id, research):
    doc = research['documents'].get(citation.document_id)
    if not doc:
        return 'Unknown document_id; cite an actually read document using its returned ID.'
    if doc.get('repository_id') != repository_id:
        return 'Document belongs to a different/unassociated repository; read its primary linked source for this candidate.'
    if normalize_whitespace(citation.quote) not in normalize_whitespace(doc.get('content', '')):
        return ('Citation must quote an actually read document from this repository. '
                'Whitespace is normalized, but words/numbers/punctuation must match. '
                'Use document_search/document_read to copy the source excerpt.')
    return None


def validate_quality(report, research):
    """Check citation provenance, factual anchors, cross references and eligibility.

    This cannot prove that quoted benchmarks are honest or semantic fit is correct.
    The report makes that remaining judgment and the future video test explicit.
    """
    candidates = {c.repository_id: c for c in report.external_candidates}
    if len(candidates) != len(report.external_candidates):
        raise ValueError('Candidate repository IDs must be unique')
    requirements = {r.id: r for r in report.requirements}
    errors = []
    for candidate_index, c in enumerate(report.external_candidates):
        q = c.quality
        name = research.get('repositories', {}).get(c.repository_id, {}).get('repo_id', c.repository_id)
        base = f'external_candidates[{candidate_index}]'

        def fail(path, message, document_id=None):
            context = name + (f'; document {document_id}' if document_id else '')
            errors.append(f'{base}{path} ({context}): {message}')

        def check(citation, path):
            error = citation_error(citation, c.repository_id, research)
            if error:
                fail(path, error, citation.document_id)

        for j, citation in enumerate(c.citations):
            check(citation, f'.citations[{j}]')

        release = q.release
        if release.citation:
            check(release.citation, '.quality.release.citation')
        if release.year is not None:
            if release.year > datetime.now(timezone.utc).year:
                fail('.quality.release.year', 'Claimed release year is in the future; use null/unknown if the release is undocumented.')
            if release.kind == 'unknown':
                fail('.quality.release.kind', 'Use year=null with kind=unknown; unknown dates are allowed for recommendations.')
            if not release.citation or not re.search(r'(?<!\d)' + str(release.year) + r'(?!\d)', release.citation.quote):
                fail('.quality.release.citation', 'Claimed release year must occur in the cited release evidence. '
                     'A build filename alone is not a release date. If undocumented, use year=null, kind=unknown, citation=null; eligibility is unaffected.',
                     release.citation.document_id if release.citation else None)
        elif release.kind != 'unknown':
            fail('.quality.release.kind', 'Unknown release year requires unknown release kind.')
        for i, b in enumerate(q.benchmarks):
            path = f'.quality.benchmarks[{i}]'
            for j, citation in enumerate(b.citations):
                check(citation, f'{path}.citations[{j}]')
            quote = ' '.join(x.quote for x in b.citations)
            values = {Decimal(x) for x in re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])', quote)}
            if Decimal(str(b.value)) not in values:
                fail(path + '.value', 'Benchmark value must appear in cited source text using the reported unit.')
            for field in ('metric', 'dataset', 'evaluated_model'):
                claimed = getattr(b, field)
                if not comparable_text(claimed) or comparable_text(claimed) not in comparable_text(quote):
                    fail(path + '.' + field, f'{field} value {claimed!r} does not occur in this benchmark\'s cited '
                         'quotes (compared ignoring case, punctuation, spacing and surrounding quotation marks). '
                         'Use the wording of the source; table headings, model row and caption may be separate citations.')
            if not set(b.requirement_ids) <= set(c.requirement_ids):
                fail(path + '.requirement_ids', 'Benchmark references an unassessed requirement.')
        domain_ids = [d.requirement_id for d in q.domain_evidence]
        if len(set(domain_ids)) != len(domain_ids) or set(domain_ids) != set(c.requirement_ids):
            fail('.quality.domain_evidence', 'Quality needs exactly one domain assessment per candidate requirement.')
        for i, d in enumerate(q.domain_evidence):
            path = f'.quality.domain_evidence[{i}]'
            if d.requirement_id not in requirements or not set(d.inspection_ids) <= set(requirements[d.requirement_id].inspection_ids):
                fail(path + '.inspection_ids', 'Domain evidence must reference video inspections for this requirement.')
            for j, citation in enumerate(d.citations):
                check(citation, f'{path}.citations[{j}]')
        if q.license_status == 'permits_use' and not q.license_citations:
            fail('.quality.license_citations', 'permits_use requires a citation of the license grant.')
        if not any(item.aspect == 'use_case' for item in q.profile):
            fail('.quality.profile', 'Describe at least one documented use_case.')
        for j, item in enumerate(q.profile):
            check(item.citation, f'.quality.profile[{j}].citation')
            if VIDEO_SPECIFIC.search(item.statement):
                fail(f'.quality.profile[{j}].statement', 'Profiles describe the model for any question; '
                     'move fit to the current video into domain_evidence.')
        for field in ('weights_citations', 'inference_citations', 'license_citations'):
            for j, citation in enumerate(getattr(q, field)):
                check(citation, f'.quality.{field}[{j}]')
        compared = set()
        for i, comparison in enumerate(q.comparisons):
            path = f'.quality.comparisons[{i}]'
            other = candidates.get(comparison.repository_id)
            if (not other or other is c or other.repository_id in compared
                    or not set(other.requirement_ids) & set(c.requirement_ids)):
                fail(path + '.repository_id', 'Compare distinct assessed alternatives for a shared requirement.')
                continue
            if not set(comparison.requirement_ids) <= (set(c.requirement_ids) & set(other.requirement_ids)):
                fail(path + '.requirement_ids', 'Comparison must apply to shared assessed requirements.')
            if comparison.benchmark_comparability == 'same_protocol':
                def signatures(candidate):
                    return {tuple(comparable_text(x) for x in (b.metric, b.unit, b.dataset, b.split, b.protocol))
                            for b in candidate.quality.benchmarks
                            if b.applies_to_candidate and set(b.requirement_ids) & set(comparison.requirement_ids)}
                if not signatures(c) & signatures(other):
                    fail(path + '.benchmark_comparability', 'Same-protocol comparison requires matching applicable metric/unit/dataset/split/protocol evidence.')
            if comparison.conclusion == 'alternative_dominates':
                if comparison.benchmark_comparability != 'same_protocol':
                    fail(path + '.conclusion', 'Dominance requires comparable benchmark evidence; otherwise record a tradeoff or uncertainty.')
                for rid in comparison.requirement_ids:
                    if not quality_for(other.model_dump(), rid)['eligible']:
                        fail(path + '.conclusion', 'A dominating alternative must itself have verified quality for this requirement.')
            compared.add(other.repository_id)
        if c.decision in {'shortlist', 'conditional'}:
            checks = [quality_for(c.model_dump(), rid) for rid in c.requirement_ids]
            if not any(x['eligible'] for x in checks):
                reasons = sorted({reason for result in checks for reason in result['reasons']})
                fail('.decision', 'Model quality gate: ' + '; '.join(reasons) +
                     ' Research missing evidence or leave this candidate unverified; do not strengthen unsupported claims.')
            elif c.decision == 'shortlist' and all(x['conditional_only'] for x in checks if x['eligible']):
                fail('.decision', 'Fit to this footage is uncertain: choose conditional (inference tests it on the '
                     'video) or document the fit for shortlist.')
    if errors:
        shown = errors[:10]
        remainder = f'\n{len(errors) - len(shown)} further errors remain; fix these fields and resubmit.' if len(errors) > len(shown) else ''
        raise ValueError(f'{len(errors)} report evidence/quality error(s):\n' + '\n'.join(shown) + remainder)
