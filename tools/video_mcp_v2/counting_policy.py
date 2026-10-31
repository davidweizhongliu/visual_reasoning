"""Balanced counting policy and declaration checks; no dataset answers or model calls.

Kept identical in the two standalone harness packages. Validation checks declared
quantities, not visual truth, complete coverage, or the optimal estimate.
"""
from decimal import Decimal, InvalidOperation

COUNTING_GUIDANCE = """Counting: the goal is the EXACT count, obtained by counting. Define the
counted unit (events versus distinct entities), qualifying action and clip boundaries;
distinguish starting an action from completing it. Then enumerate: go through the
entire relevant interval in order and resolve every candidate occurrence one by one,
so that the total is the sum of individually checked events. Never derive a total by
inspecting sample windows and multiplying a rate, pace, duration or events-per-
candidate ratio, and never use a typical pace or sequence; that is estimation, not
counting. Preserve confirmed observations, justified inferences, unresolved candidates
and exclusions separately. Failure to detect or classify an event does not make its
contribution zero; an unresolved candidate is not automatically an extra event either.
Review omitted intervals, partially visible actors, mistaken identity merges, rejected
candidates and duplicate views in both directions. Re-identifying a track does not
establish the requested semantic identity. A verified subtotal is complete only with a
coverage argument: if an interval has not been enumerated, go back and enumerate it.
Only specific occurrences that remain genuinely unresolvable after close inspection
(occluded, off-screen, too blurred) may be handled by a stated, event-by-event
judgement; this is the exception, not a shortcut. Do not raise or lower the count just
to satisfy a reviewer. Preserve ambiguity variants.
Before judging individual events, scan the whole interval with video_dense_scan (24
numbered frames per page, about 2 s each at 12 fps; crop with roi to the action) and list
every candidate occurrence with its frames; 8-frame strips are for zooming into a candidate,
not for the first pass, because they show too little of an action to judge it.
When the camera or scene cycles (rotation, laps, loops), establish the period first
(video_periodicity) and apply the same inclusion criterion to every cycle.
When counting discrete actions performed on one object (turns, flips, placements,
moves), use video_settled_steps over the whole counting interval with the object's SAM3
track: it sets aside steps with no measurable change and shows every changed step as a
settled before/after pair. Give EVERY step a verdict with video_settled_steps_review;
a whole-object reorientation (the same pattern seen from elsewhere) is not an action,
and a step can hold several actions. video_contact_sheet shows the same span as dense
tiles for context; video_change_events only locates spans where the object may change.
Its candidates are over-proposed and are not a count.
"""

COUNT_REVIEW_GUIDANCE = """For numerical counts, audit omissions as well as false additions. A total
obtained by sampling part of the interval and extrapolating a rate or ratio is
defective: require enumeration of the intervals that were not counted. Check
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
the subtotal. estimated_total should equal the enumerated count unless specific events
were genuinely unresolvable; name them in estimate_reason (sampling and extrapolation
are not a reason). If the total is an estimate, set answer_support.kind=estimate; do not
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
An attempted action is not a contact: a jump, approach or swing near the object does
not establish a touch. Attribute a contact only to the actor whose body visibly meets
the object, judged from frames on both sides of it (the object changes direction or
speed at that actor). Locate the contact first: find the frame where the object's motion
changes, from an object track or model output where available, and inspect the frames
just before and after it; assign the contact to the body at the object at that frame,
and seed any actor track there, not on a body that was near or airborne a few frames
earlier. A body that approaches or jumps and leaves without changing the object's
motion did not touch it (video_contact_view finds the change frame from object positions
and shows the bodies at it). Check identity at the deciding event: when actors overlap at a
contact, follow each one through the overlap (positions, paths and appearance just
before and just after it) before assigning the contact, and establish same/different
at the event that decides the count, not only at other events.
"""

IDENTITY_REVIEW_GUIDANCE = """Check the counted unit against the question: an event total cannot substitute for a
distinct-entity total. Gate identity review on the question: unresolved persistent actor identity
alone is not a flaw in an event total. Do not request tracking, names, or identity
repair unless it changes event qualification, occurrence deduplication, or the requested
answer. For distinct-entity counts, test event-to-entity links: different roles or
positions at different times do not prove different entities; inequality is not
transitive. Identify a specific answer-changing same/different alternative. Do not
reopen supported contact/event counts merely because their actors are uncertain.
Check that each contact is attributed to a body that visibly meets the object, not to
a nearby jump or swing, at the frame where the object's motion changes (not a few
frames earlier), and that identities were established at the deciding contact
itself, especially where actors overlap there.
"""

COUNTING_GUIDANCE += IDENTITY_GUIDANCE
COUNT_REVIEW_GUIDANCE += IDENTITY_REVIEW_GUIDANCE
