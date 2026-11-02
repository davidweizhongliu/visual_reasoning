"""Candidate actions of ONE subject: follow the subject (template tracking, as video_follow_sheet's point
mode) through each segment and measure motion inside a box centred on it in every frame, so the subject's
own travel is removed and its limb/tool movement remains. Bursts of that motion become candidates, in the
same report format as video_change_events (change_event_reports/<id>.candidates.json), so
workflow_candidates takes its analysis_id. Small and distant subjects get their own candidates instead of
being drowned by whole-frame motion. Frames where the tracker loses the subject are left unmeasured."""
import bisect
import hashlib
import json

import numpy as np

from change_events import _events, SENSITIVITY
from follow_sheet import _template_centres, LOW_MATCH

CONTEXT = 2.2        # analysis box = CONTEXT x the subject box, centred on the subject
MIN_GAP = 0.5        # seconds between separate candidates of one subject
STRONG = 30          # grey-level change counted as a strong (limb/tool) change
SAME = 0.5           # colour similarity to the seed patch below which the subject counts as lost
STUCK_SCORE, STUCK_SECONDS = 0.98, 0.5   # a near-perfect, motionless match this long = stuck on background


def subject_candidates(inspector, video_path, segments, sensitivity='high', timeout=600):
    import cv2
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    if sensitivity not in SENSITIVITY:
        raise ValueError('sensitivity must be high, medium or low')
    if not isinstance(segments, list) or not segments:
        raise ValueError('segments: [{"start_seconds", "end_seconds", "point_xy": [x, y] on the subject, '
                         '"point_seconds", "box": subject size in source pixels}], one per stretch where the '
                         'subject is continuously visible (split at scene cuts)')
    fps = len(elapsed) / max(video['duration_seconds'], 1e-6)
    events, covered, lost, lost_spans = [], [], 0, []
    for k, seg in enumerate(segments):
        start, end = float(seg['start_seconds']), float(seg['end_seconds'])
        point = [float(v) for v in seg['point_xy']]
        at = float(seg.get('point_seconds', start))
        box = int(seg.get('box') or 48)
        if not (0 <= start < end <= video['duration_seconds'] and start <= at <= end):
            raise ValueError(f'segments[{k}]: need 0 <= start < end <= duration and point_seconds inside it')
        if not 12 <= box <= min(video['width'], video['height']) // 2:
            raise ValueError(f'segments[{k}]: box must be 12..{min(video["width"], video["height"]) // 2} pixels')
        seed = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - at))
        tracks, _, _ = _template_centres(video, start, end, seed, point, box, timeout)
        track = tracks['A']
        frames = sorted(track)
        from change_events import _decode
        decoded = _decode(video, frames, timeout)
        colour = {i: np.asarray(decoded[i]) for i in frames}
        grey = {i: cv2.cvtColor(colour[i], cv2.COLOR_RGB2GRAY).astype(np.float32) for i in frames}
        half = int(box * CONTEXT / 2)
        h, w = grey[frames[0]].shape

        def hist(index):  # colour of the subject-sized patch at the tracked position
            cx, cy = track[index][:2]
            x0 = int(min(max(0, round(cx) - box // 2), w - box)); y0 = int(min(max(0, round(cy) - box // 2), h - box))
            hsv = cv2.cvtColor(colour[index][y0:y0 + box, x0:x0 + box], cv2.COLOR_RGB2HSV)
            value = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
            return cv2.normalize(value, value).flatten()
        seed_hist = hist(seed)
        # The template tracker can settle on background and then match it perfectly; judge every frame
        # against the subject's ORIGINAL appearance instead.
        same = {i: float(cv2.compareHist(seed_hist, hist(i), cv2.HISTCMP_CORREL)) for i in frames}
        tracked = {i: track[i][3] >= LOW_MATCH and same[i] >= SAME for i in frames}
        # A template that has settled on background matches it perfectly and stops moving; a real subject's
        # appearance keeps changing. Runs of near-perfect, motionless matches are treated as lost.
        stuck_run = max(2, int(round(STUCK_SECONDS * fps)))
        n = 0
        for a, b in zip(frames, frames[1:]):
            still = (track[b][3] >= STUCK_SCORE and abs(track[b][0] - track[a][0]) < 1 and abs(track[b][1] - track[a][1]) < 1)
            n = n + 1 if still else 0
            if n >= stuck_run:
                for j in frames[frames.index(b) - n:frames.index(b) + 1]:
                    tracked[j] = False
        rows, prev = [], None
        def crop(index):  # a box centred on the subject's tracked position in THIS frame
            cx, cy = track[index][:2]
            x0 = int(min(max(0, round(cx) - half), w - 2 * half)); y0 = int(min(max(0, round(cy) - half), h - 2 * half))
            return grey[index][y0:y0 + 2 * half, x0:x0 + 2 * half]
        for i in frames:
            value = None
            if prev is not None and tracked[i] and tracked[prev]:
                diff = np.abs(crop(i) - crop(prev))  # the subject's travel cancels out
                # Background sliding behind the subject changes many pixels a little; a limb or a tool
                # changes a few pixels a lot. Count only strong changes.
                value = float((diff > max(STRONG, 4 * float(np.median(diff)))).mean())
            elif prev is not None:
                lost += 1
            rows.append(dict(frame_index=i, internal=value, overall=None))
            prev = i
        if sum(r['internal'] is not None for r in rows) >= 8:
            found, _, _ = _events(rows, SENSITIVITY[sensitivity], max(1, int(round(MIN_GAP * fps))))
            for e in found:
                if tracked.get(e['peak_frame']):
                    events.append(dict(e, segment=k))
        # Coverage = stretches where the subject was really tracked; report the rest for re-seeding.
        run = None
        for i in frames + [None]:
            if i is not None and tracked[i]:
                run = run or [elapsed[i], elapsed[i]]; run[1] = elapsed[i]
            elif run:
                if run[1] - run[0] >= 0.2:
                    covered.append([round(run[0], 3), round(run[1], 3)])
                run = None
        gaps = []
        for i in frames:
            if not tracked[i]:
                if gaps and elapsed[i] - gaps[-1][1] <= 0.2: gaps[-1][1] = elapsed[i]
                else: gaps.append([elapsed[i], elapsed[i]])
        lost_spans.extend([round(a, 2), round(b, 2)] for a, b in gaps if b - a >= 0.4)
    events.sort(key=lambda e: e['peak_frame'])
    for n, e in enumerate(events):
        e.update(event_id=f'S{n + 1:03d}', peak_seconds=round(elapsed[e['peak_frame']], 3),
                 before_seconds=round(elapsed[e['before_frame']], 3), after_seconds=round(elapsed[e['after_frame']], 3))
    analysis_id = 's' + hashlib.sha256(json.dumps(dict(video=video['path'], segments=segments, s=sensitivity),
                                                  sort_keys=True).encode()).hexdigest()[:11]
    if not covered:
        raise ValueError('The subject was not tracked in any segment: check point_xy, point_seconds and box')
    report = dict(video_path=video['path'], interval_seconds=[min(a for a, _ in covered), max(b for _, b in covered)],
                  segments=covered, region='subject_track', sensitivity=sensitivity, events=events)
    path = inspector.workspace / 'change_event_reports' / f'{analysis_id}.candidates.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report))
    return dict(analysis_id=analysis_id, candidate_count=len(events), segments=covered,
                frames_without_subject=lost, lost_spans_seconds=lost_spans,
                events=[dict(event_id=e['event_id'], peak_seconds=e['peak_seconds'], window_seconds=[
                    e['before_seconds'], e['after_seconds']], strength=e['strength']) for e in events],
                note=('Bursts of movement of the followed subject itself (its position is re-centred every frame). '
                      'lost_spans_seconds are stretches where the tracker no longer saw the subject (it may have '
                      'drifted onto the background): they are NOT covered; add a segment starting there with a new '
                      'point on the subject. '
                      'Pass analysis_id to workflow_candidates. Candidates over-propose (any arm or body movement); '
                      'each is decided from its strip and key frames.'))
