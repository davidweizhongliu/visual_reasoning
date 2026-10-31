"""Deterministic timestamp-aware inspection plans, not semantic keyframe ranking."""

import bisect
import math


def missing_ranges(first, last, selected):
    """Compact inclusive ranges absent from this selection (not session coverage)."""
    result = []
    cursor = first
    for index in sorted(set(selected)):
        if not first <= index <= last:
            continue
        if cursor < index:
            result.append([cursor, index - 1])
        cursor = index + 1
    if cursor <= last:
        result.append([cursor, last])
    return result


def select_frames(video, *, mode='overview', start_seconds=0, end_seconds=None,
                  count=None, frame_indices=None, center_seconds=None,
                  previous_frame_indices=None, overview_spacing_seconds=2):
    """Select at most 48 source frames, retaining exact-index override semantics."""
    times = video['elapsed']
    total = len(times)
    if frame_indices is not None:
        mode = 'overview'  # explicit frames: any mode word (exact, frames, ...) means the same thing
    elif mode not in {'overview', 'sequence', 'refine'}:
        raise ValueError('mode must be overview, sequence, or refine; for exact frames pass frame_indices '
                         '(mode is then ignored); crop with roi')

    def valid_indices(values, maximum):
        return (1 <= len(values) <= maximum and
                all(type(i) is int and 0 <= i < total for i in values))

    if frame_indices is not None:
        if not valid_indices(frame_indices, 48):
            raise ValueError('Provide 1..48 frame indices within the video')
        chosen = sorted(set(frame_indices))
        first, last = chosen[0], chosen[-1]
        policy = 'explicit'
        details = {}
    else:
        end = times[-1] if end_seconds is None else end_seconds
        if not (math.isfinite(start_seconds) and math.isfinite(end) and
                0 <= start_seconds <= end <= video['duration_seconds']):
            raise ValueError('Expected 0 <= start_seconds <= end_seconds <= duration')
        first = bisect.bisect_left(times, start_seconds)
        last = bisect.bisect_right(times, end) - 1
        if first > last:
            raise ValueError('No source frame falls within this interval')
        if count is not None and (type(count) is not int or not 1 <= count <= 48):
            raise ValueError('count must be 1..48')
        if center_seconds is not None and mode != 'sequence':
            raise ValueError('center_seconds is only supported in sequence mode')
        if previous_frame_indices is not None and mode != 'refine':
            raise ValueError('previous_frame_indices is only supported in refine mode')
        details = {}

        def nearest(target, lo=first, hi=last):
            right = min(hi, max(lo, bisect.bisect_left(times, target, lo, hi + 1)))
            left = max(lo, right - 1)
            return min((left, right), key=lambda i: (abs(times[i] - target), i))

        if mode == 'overview':
            if not math.isfinite(overview_spacing_seconds) or overview_spacing_seconds <= 0:
                raise ValueError('overview_spacing_seconds must be positive and finite')
            desired = max(6, math.ceil(min(48, (end-start_seconds)/overview_spacing_seconds))+1)
            budget = count if count is not None else min(48, desired)
            chosen = sorted({nearest(start_seconds + (end-start_seconds)*j/max(1, budget-1))
                             for j in range(budget)})
            policy = 'uniform_timestamp_overview'
            details = dict(requested_sample_count=budget,
                           automatic_budget_capped=count is None and desired > 48,
                           target_spacing_seconds=overview_spacing_seconds,
                           actual_max_sample_gap_seconds=max(
                               (times[b]-times[a] for a,b in zip(chosen, chosen[1:])), default=0))
        elif mode == 'sequence':
            budget = min(count if count is not None else 16, last-first+1)
            if center_seconds is None:
                begin = first
            else:
                if not math.isfinite(center_seconds) or not start_seconds <= center_seconds <= end:
                    raise ValueError('center_seconds must lie within the requested interval')
                center = nearest(center_seconds)
                begin = min(max(first, center-budget//2), last-budget+1)
            chosen = list(range(begin, begin+budget))
            policy = 'consecutive_source_frames'
            details = dict(next_start_frame=chosen[-1]+1 if chosen[-1] < last else None,
                           next_start_seconds=times[chosen[-1]+1] if chosen[-1] < last else None)
        else:
            if previous_frame_indices is None or not valid_indices(previous_frame_indices, 512):
                raise ValueError('refine requires 1..512 valid previous_frame_indices')
            anchors = sorted({i for i in previous_frame_indices if first <= i <= last})
            if len(anchors) < 2:
                raise ValueError('refine requires at least two distinct previous frames in the interval')
            # Refine between supplied anchors only. They are hints, not verified inspections.
            first, last = anchors[0], anchors[-1]
            known = set(anchors)
            chosen = []
            for _ in range(count if count is not None else 8):
                ordered = sorted(known)
                gaps = [(a,b) for a,b in zip(ordered, ordered[1:]) if b-a > 1]
                if not gaps:
                    break
                a,b = max(gaps, key=lambda pair: (times[pair[1]]-times[pair[0]],
                                                  pair[1]-pair[0], -pair[0]))
                index = nearest((times[a]+times[b])/2, a+1, b-1)
                known.add(index)
                chosen.append(index)
            if not chosen:
                raise ValueError('No missing frames between the supplied anchors; inspect another interval or crop')
            chosen.sort()
            policy = 'largest_timestamp_gap_midpoints'
            details = dict(previous_frame_indices=anchors,
                           remaining_ranges_between_anchors=missing_ranges(first,last,known),
                           anchor_note='Supplied anchors are selection hints, not proof of prior inspection.')
    return chosen, dict(mode=policy, selected_frame_indices=chosen,
                        scope_frame_interval=[first,last],
                        omitted_frame_ranges=missing_ranges(first,last,chosen),
                        coverage_note='Only returned frames/crops are shown. Gaps are not observed; '
                                      'this is call-local sampling metadata, not session-wide coverage.',
                        **details)
