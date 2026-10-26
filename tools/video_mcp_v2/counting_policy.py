"""Balanced counting policy and declaration checks; no dataset answers or model calls.

Kept identical in the two standalone harness packages. Validation checks declared
quantities, not visual truth, complete coverage, or the optimal estimate.
"""
from decimal import Decimal, InvalidOperation

COUNTING_GUIDANCE = """Counting under uncertainty: answer the requested total, not just the number
of events you can directly verify. Define the counted unit (events versus distinct
entities), qualifying action and clip boundaries; distinguish starting an action
from completing it. Preserve confirmed observations, justified inferences, unresolved
candidates and exclusions separately. Failure to detect or classify an event does
not make its contribution zero. Equally, an unresolved candidate is not automatically
an extra event. Review omitted intervals, partially visible actors, mistaken identity
merges, rejected candidates and duplicate views in both directions. Re-identifying a
track does not establish the requested semantic identity. A verified subtotal is not
an exhaustive total without a completeness argument. Derive a source-grounded best
estimate of the total when completeness remains uncertain; it may equal the subtotal,
but explain why rather than choosing the smallest defensible number. Do not pad a
count using a typical pace or sequence. Do not raise or lower it just to satisfy a
reviewer. Preserve ambiguity variants and the uncertainty in the final estimate.
When the camera or scene cycles (rotation, laps, loops), establish the period first
(video_periodicity) and apply the same inclusion criterion to every cycle.
"""

COUNT_REVIEW_GUIDANCE = """For numerical counts, audit omissions as well as false additions. Check
whether the candidate substituted a confirmed subtotal for the requested total,
excluded ambiguous events solely for lack of detection, merged uncertain identities,
or counted starts when the question concerns completions. Demand a concrete source-
grounded rationale for either inclusion or exclusion, not perfect visibility. An
honest estimate is not defective merely because it exceeds the confirmed subtotal,
nor should every uncertain candidate be added. Do not prefer the lower number.
If no discriminating observation is available, retain the limitation and assess the
best estimate; repeated uncertainty alone supplies no reason to change the answer.
In cyclic footage, check that every cycle was audited with one criterion: an item
counted in one cycle but not at the same phase of another is a likely omission.
"""

COUNT_SUMMARY_GUIDANCE = """For counts, include answer_support.count_summary with included_count
(nonnegative integer subtotal of accepted events/entities, observed or inferred),
estimated_total (nonnegative integer final total), counting_rule, omission_review,
exclusion_review, duplication_review, and estimate_reason (all nonempty strings).
Cite the underlying evidence in the derivation and keep unresolved candidates in the
ledger. Explain why unresolved candidates or coverage gaps change, or do not change,
the subtotal. If the total is an estimate, set answer_support.kind=estimate; do not
promote uncertain events to supported just to make arithmetic match. If the total is
below included_count, first revise the erroneous event/identity decisions.
"""

COUNT_SUMMARY_TEXT_FIELDS = ('counting_rule', 'omission_review', 'exclusion_review',
                            'duplication_review', 'estimate_reason')
COUNT_SUMMARY_FIELDS = ('included_count', 'estimated_total', *COUNT_SUMMARY_TEXT_FIELDS)


def validate_count_summary(summary, answer=None, included_count=None):
    """Optional for old ledgers and non-count tasks; strict when supplied."""
    if summary is None:
        return
    if not isinstance(summary, dict) or set(summary) != set(COUNT_SUMMARY_FIELDS):
        raise ValueError('count_summary requires exactly: ' + ', '.join(COUNT_SUMMARY_FIELDS))
    for key in ('included_count', 'estimated_total'):
        if type(summary[key]) is not int or summary[key] < 0:
            raise ValueError('count_summary.' + key + ' must be a nonnegative integer')
    for key in COUNT_SUMMARY_TEXT_FIELDS:
        if not isinstance(summary[key], str) or not summary[key].strip() or len(summary[key]) > 1800:
            raise ValueError('count_summary.' + key + ' must be nonempty text, at most 1800 characters')
    if summary['estimated_total'] < summary['included_count']:
        raise ValueError('Revise included events before estimating below included_count')
    if included_count is not None and summary['included_count'] != included_count:
        raise ValueError('count_summary.included_count disagrees with event arithmetic')
    if answer is not None:
        try:
            matches = Decimal(str(answer)) == Decimal(summary['estimated_total'])
        except InvalidOperation:
            matches = False
        if not matches:
            raise ValueError('count_summary.estimated_total must match the answer')


IDENTITY_GUIDANCE = """Question-dependent identity work: distinguish event occurrences from persistent
entities only to the extent needed by the requested answer. For event totals, count
separate occurrences even when the same actor repeats; do not identify names, jersey
numbers or persistent tracks, or launch identity checks, unless actor identity changes
which events qualify or whether two views show the same occurrence. Preserve supported
event counts when actor identity alone is uncertain. For distinct-entity totals and
complements, link events to stable/provisional entity IDs and count unique entities,
not roles, events or tracker IDs. The same entity can perform different actions in
different positions. A!=B and B!=C do not prove A!=C. Check only unresolved identity
links that can change the answer, using existing evidence before extra tools. State
same/different/unresolved with source support; never turn unknown into different or
merge unknown identities just to obtain a smaller count. For complements establish
both the population and unique participating entities. Names are unnecessary.
"""

IDENTITY_REVIEW_GUIDANCE = """Check the counted unit against the question: an event total cannot substitute for a
distinct-entity total. Gate identity review on the question: unresolved persistent actor identity
alone is not a flaw in an event total. Do not request tracking, names, or identity
repair unless it changes event qualification, occurrence deduplication, or the requested
answer. For distinct-entity counts, test event-to-entity links: different roles or
positions at different times do not prove different entities; inequality is not
transitive. Identify a specific answer-changing same/different alternative. Do not
reopen supported contact/event counts merely because their actors are uncertain.
"""

COUNTING_GUIDANCE += IDENTITY_GUIDANCE
COUNT_REVIEW_GUIDANCE += IDENTITY_REVIEW_GUIDANCE
