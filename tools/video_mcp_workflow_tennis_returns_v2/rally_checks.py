"""Point-structure measurements for the return ledger (tennis_returns_v2): the clip's own shot timing, the ball's
direction around a listed contact, a there-and-back check between two contacts, and where a server stands.

Everything is measured from the cached ball track (ball_hits.tracks) and the court homography; nothing here is
tuned to a particular clip. Scales come from the clip itself:

  timing      flights = gaps between consecutive real measured hits (not implied, not static) from OPPOSITE
              ends with no scene cut between them and at most ball_hits.IMPLIED_MAX apart. typical_interval =
              their median, shortest_flight = their minimum. With no such pair the tracker's own constant is used
              (ball_hits.IMPLIED_MIN: the shortest same-end gap that leaves room for one shot between).
              window_seconds = typical_interval (about one flight each side of a contact, cut short at the
              neighbouring listed contacts);
              same_player_min_seconds = 2 x shortest_flight (one player can hit again only after the ball has
              crossed to the opponent and come back); dead_ball_seconds = DEAD_BALL_INTERVALS x typical_interval
              (a new point starts only after the ball has been dead longer than live play ever leaves it).
  direction   In the image, a ball hit from the far end travels down the frame (toward the camera) and one hit
              from the near end travels up it. Let s = the ball's image y, signed so that s grows toward the
              hitter's opponent. Confident detections (ball_hits.CONFIDENT) within window_seconds before and after
              the contact (never across a cut nor past the neighbouring listed contacts), minus "stuck" ones (within ball_hits.STATIC_STEP_PX of a detection
              in the next or previous frame: the tracker on a still player or sign) and ones inside a detected
              person's box (widened by PERSON_MARGIN of its height: the tracker on a body), give a robust (Theil-Sen)
              slope on each side; travel = slope x time span. A side is decisive when it has MIN_SAMPLES samples
              and |travel| >= threshold, the threshold being TRAVEL_SHARE of the hitter's half-court length in the
              image (net line to that baseline, from the homography) or, without a court, of a quarter frame.
              A side's detections must form one ball flight (COHERENT_SHARE of them on one straight track in x
              and y, within the threshold plus CURVE_SHARE of the distance covered), and an outgoing flight must
              start at the contact (its early detections' line taken back to the contact time within ORIGIN_SHARE
              thresholds of the ball's position there); otherwise that side is "insufficient".
              status: "returned" (after: toward the opponent; before: not already toward the opponent),
              "no direction change" (the ball was already travelling toward the opponent before this time: it
              left the racket earlier), "not toward opponent" (after: decisively toward the hitter, or enough
              samples spread over at least half that side's window without travelling), "unmeasured" (too few).
  feet        A hitter's feet (bottom centre of the box) mapped through the court: metres in front of their own
              baseline (negative = behind it), with the tolerance the measurement allows: the court fit (fit_px)
              plus FEET_BOX_SHARE of the box height (a detector box's bottom edge versus the soles), in metres at
              that point.
"""
import numpy as np

from ball_hits import CONFIDENT, GAP, IMPLIED_MAX, IMPLIED_MIN, STATIC_STEP_PX

MIN_SAMPLES = 3            # ball detections needed on one side of a contact to decide its direction
TRAVEL_SHARE = 0.15        # share of the hitter's half-court image length the ball must travel to count as moving
DEAD_BALL_INTERVALS = 2.0  # a serve needs no live shot within this many typical inter-shot intervals before it
FEET_BOX_SHARE = 0.1       # uncertainty of the feet position: this share of the hitter's box height
PERSON_MARGIN = 0.1        # a detection within a person's box widened by this share of its height is on that person
MIN_PERSON_PX = 10         # person boxes at least this tall count (as in ball_hits.analyse)
COHERENT_SHARE = 0.7       # share of one side's detections that must lie on one straight track to be a ball flight
CURVE_SHARE = 0.25         # a flight's curvature (gravity, bounce) allowance: this share of the distance it covers
ORIGIN_SHARE = 3.0         # an outgoing flight must start within this many travel thresholds of the contact point


def clip_timing(hits, cuts_seconds=(), fps=25.0):
    """The clip's shot timing from its measured hits (see module docstring)."""
    cuts = sorted(float(c) for c in cuts_seconds or ())
    real = sorted((h for h in hits if h.get('implied') is None and not (h.get('contact_motion') or {}).get('static')),
                  key=lambda h: h['contact_seconds'])
    flights = []
    for a, b in zip(real, real[1:]):
        gap = b['contact_seconds'] - a['contact_seconds']
        if (a.get('hitter') or {}).get('half') == (b.get('hitter') or {}).get('half'):
            continue
        if any(a['contact_seconds'] < c <= b['contact_seconds'] for c in cuts) or not 0 < gap <= IMPLIED_MAX:
            continue
        flights.append(gap)
    if flights:
        typical, shortest, source = float(np.median(flights)), float(min(flights)), 'measured'
    else:
        typical, shortest, source = float(IMPLIED_MIN), float(IMPLIED_MIN) / 2, 'tracker default (no measured flights)'
    frame = 1.0 / float(fps)
    return dict(flights_measured=len(flights), source=source,
                typical_interval_seconds=round(typical, 3), shortest_flight_seconds=round(shortest, 3),
                window_seconds=round(max(typical, 3 * frame), 3),
                same_player_min_seconds=round(max(2 * shortest, 2 * frame), 3),
                dead_ball_seconds=round(DEAD_BALL_INTERVALS * typical, 3))


def toward_sign(end):
    """+1 when the ball travelling toward the opponent of a hitter at `end` moves down the image (far hitter)."""
    return 1.0 if end == 'far' else -1.0


def travel_threshold(homography=None, end='far', frame_height=None):
    """TRAVEL_SHARE of the hitter's half-court length in the image (pixels)."""
    if homography is not None:
        import court as C
        net = C.to_image(homography, (C.CENTRE, C.NET))[1]
        base = C.to_image(homography, (C.CENTRE, 0.0 if end == 'far' else C.LENGTH))[1]
        return round(TRAVEL_SHARE * abs(net - base), 2)
    return round(TRAVEL_SHARE * 0.25 * float(frame_height or 360), 2)


def _segment(seconds, cuts, window):
    before = max([c for c in cuts if c <= seconds], default=-1e9)
    after = min([c for c in cuts if c > seconds], default=1e9)
    return max(seconds - window, before), min(seconds + window, after)


def _samples(track, lo, hi):
    """Confident, non-stuck detections in [lo, hi] seconds: [(seconds, x, y)]."""
    fps = float(track['fps'])
    ball = track['ball']
    out = []
    for f in range(int(np.floor(lo * fps)), int(np.ceil(hi * fps)) + 1):
        v = ball.get(str(f))
        if not v or v[2] < CONFIDENT or not lo <= f / fps <= hi:
            continue
        stuck = False
        for g in (f - 1, f + 1):
            w = ball.get(str(g))
            if w and w[2] >= CONFIDENT and np.hypot(w[0] - v[0], w[1] - v[1]) <= STATIC_STEP_PX:
                stuck = True
        on_person = any(_inside(v[0], v[1], p['box'], PERSON_MARGIN * p['height'])
                        for p in (track.get('persons') or {}).get(str(f), []) if p.get('height', 0) >= MIN_PERSON_PX)
        if not stuck and not on_person:
            out.append((f / fps, float(v[0]), float(v[1])))
    return out


def _inside(x, y, box, margin):
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin


def _theil_sen(ts, ss):
    slopes = [(ss[j] - ss[i]) / (ts[j] - ts[i]) for i in range(len(ts)) for j in range(i + 1, len(ts)) if ts[j] > ts[i]]
    return float(np.median(slopes)) if slopes else 0.0


def _line(ts, vs):
    """Theil-Sen line v = a + b t: (a, b)."""
    b = _theil_sen(ts, vs)
    return float(np.median([v - b * t for t, v in zip(ts, vs)])), b


def side_motion(points, sign, threshold, span_needed=0.0):
    """points [(seconds, x, y)] -> {samples, travel_px (positive = toward the opponent), direction, line}.
    direction: toward opponent | toward hitter | not moving | insufficient (too few samples, or incoherent: under
    COHERENT_SHARE of them within CURVE_SHARE of the travel, plus the threshold, of one straight track in x and y -
    detections jumping between unrelated places are not one ball flight)."""
    n = len(points)
    if n < MIN_SAMPLES:
        return dict(samples=n, travel_px=None, direction='insufficient')
    ts = [p[0] for p in points]
    span = ts[-1] - ts[0]
    (ax, bx), (ay, by) = _line(ts, [p[1] for p in points]), _line(ts, [p[2] for p in points])
    tol_x, tol_y = threshold + CURVE_SHARE * abs(bx * span), threshold + CURVE_SHARE * abs(by * span)
    inliers = sum(abs(x - (ax + bx * t)) <= tol_x and abs(y - (ay + by * t)) <= tol_y for t, x, y in points)
    travel = sign * by * span
    out = dict(samples=n, span_seconds=round(span, 3), travel_px=round(travel, 1), coherent_share=round(inliers / n, 2),
               line=dict(x=[round(ax, 2), round(bx, 2)], y=[round(ay, 2), round(by, 2)], first_seconds=round(ts[0], 3),
                         last_seconds=round(ts[-1], 3)))
    if inliers < MIN_SAMPLES or inliers / n < COHERENT_SHARE:
        direction = 'insufficient'
    elif travel >= threshold:
        direction = 'toward opponent'
    elif travel <= -threshold:
        direction = 'toward hitter'
    elif span >= span_needed:
        direction = 'not moving'
    else:
        direction = 'insufficient'
    return dict(out, direction=direction)


def classify(before, after):
    if after['direction'] == 'toward opponent':
        return 'no direction change' if before['direction'] == 'toward opponent' else 'returned'
    if after['direction'] in ('toward hitter', 'not moving'):
        return 'not toward opponent'
    return 'unmeasured'


def contact_point(track, seconds, before=None):
    """Where the ball is at the contact: the confident detection nearest the contact within ball_hits.GAP (the ball
    at the racket is next to the hitter, so detections on persons count here), else the incoming flight's line at
    the contact time. None when neither exists."""
    fps = float(track['fps'])
    near = []
    for f in range(int(np.floor((seconds - GAP) * fps)), int(np.ceil((seconds + GAP) * fps)) + 1):
        v = track['ball'].get(str(f))
        if v and v[2] >= CONFIDENT and abs(f / fps - seconds) <= GAP:
            near.append((abs(f / fps - seconds), v[0], v[1]))
    if near:
        _, x, y = min(near)
        return [float(x), float(y)], 'detection at the contact'
    if before and before.get('line') and before['direction'] == 'toward hitter':
        line = before['line']
        return [line['x'][0] + line['x'][1] * seconds, line['y'][0] + line['y'][1] * seconds], 'incoming flight line'
    return None, None


def starts_at_contact(points, point, seconds, threshold, early):
    """Does the outgoing flight start at this contact? Its EARLY detections (within `early` seconds after the
    contact; at least two) are fitted with a line and taken back to the contact time: it must land within
    ORIGIN_SHARE thresholds (plus CURVE_SHARE of the distance covered before the first of them) of the contact
    point. Returns (ok or None when it cannot be told, distance, tolerance)."""
    first = [p for p in points if seconds < p[0] <= seconds + early]
    if len(first) < 2:
        return None, None, None
    ts = [p[0] for p in first]
    (ax, bx), (ay, by) = _line(ts, [p[1] for p in first]), _line(ts, [p[2] for p in first])
    x, y = ax + bx * seconds, ay + by * seconds
    lead = float(np.hypot(bx, by)) * (ts[0] - seconds)
    distance = float(np.hypot(x - point[0], y - point[1]))
    tolerance = ORIGIN_SHARE * threshold + CURVE_SHARE * lead
    return distance <= tolerance, round(distance, 1), round(tolerance, 1)


def direction(track, seconds, end, timing, cuts_seconds=(), homography=None, previous=None, following=None):
    """The ball's motion just before and after a contact at `seconds` by a hitter at `end` (see module docstring).
    previous / following: the neighbouring listed contacts (any player); each side's window stops one frame short
    of them, so it holds only this contact's incoming and outgoing flights."""
    cuts = sorted(float(c) for c in cuts_seconds or ())
    window = float(timing['window_seconds'])
    frame = 1.0 / float(track['fps'])
    seconds = float(seconds)
    lo, hi = _segment(seconds, cuts, window)
    if previous is not None and previous < seconds:
        lo = max(lo, float(previous) + frame)
    if following is not None and following > seconds:
        hi = min(hi, float(following) - frame)
    threshold = travel_threshold(homography, end, track.get('frame_height'))
    sign = toward_sign(end)
    points = _samples(track, lo, hi)
    before = side_motion([p for p in points if p[0] < seconds], sign, threshold, (seconds - lo) / 2)
    after = side_motion([p for p in points if p[0] > seconds], sign, threshold, (hi - seconds) / 2)
    origin = None
    if after['direction'] == 'toward opponent':
        point, source = contact_point(track, seconds, before)
        ok = distance = tolerance = None
        if point is not None:
            ok, distance, tolerance = starts_at_contact([p for p in points if p[0] > seconds], point, seconds,
                                                        threshold, (hi - seconds) / 2)
        origin = dict(contact_xy=point and [round(v, 1) for v in point], source=source, distance_px=distance,
                      tolerance_px=tolerance, starts_at_contact=ok)
        if not ok:   # an outgoing flight not shown to start at this contact is not measured as this hitter's
            after = dict(after, direction='insufficient',
                         why='the outgoing track is not shown to start at the contact' if ok is None else
                             'the outgoing track does not start at the contact')
    for side in (before, after):
        side.pop('line', None)
    return dict(status=classify(before, after), before=before, after=after, threshold_px=threshold,
                window_seconds=[round(lo, 3), round(hi, 3)], hitter_end=end,
                **({'origin': origin} if origin else {}),
                note='travel_px > 0: the ball moves toward the hitter\'s opponent in the image; < 0: toward the hitter.')


def there_and_back(track, t1, t2, end, cuts_seconds=(), homography=None):
    """Did the ball, between two contacts by the same player at `end`, go toward the opponent by the threshold and
    come back toward the player by it (two direction changes)? Returns {changed_twice, ...}."""
    cuts = sorted(float(c) for c in cuts_seconds or ())
    if any(t1 < c <= t2 for c in cuts):
        return dict(changed_twice=False, reason='a scene cut lies between them')
    threshold = travel_threshold(homography, end, track.get('frame_height'))
    sign = toward_sign(end)
    points = _samples(track, t1, t2)
    if len(points) < 2 * MIN_SAMPLES - 1:
        return dict(changed_twice=False, samples=len(points), threshold_px=threshold,
                    reason='too few ball detections between them')
    s = [sign * p[2] for p in points]
    k = int(np.argmax(s))
    out_px, back_px = s[k] - s[0], s[k] - s[-1]
    ok = k + 1 >= 2 and len(s) - k >= 2 and out_px >= threshold and back_px >= threshold
    return dict(changed_twice=bool(ok), samples=len(points), out_px=round(out_px, 1), back_px=round(back_px, 1),
                threshold_px=threshold)


def feet_position(homography, feet_xy, end, fit_px=None, box_height=None):
    """{metres_in_front_of_baseline (negative = behind it), tolerance_metres} for a hitter's feet at `end`."""
    import court as C
    cx, cy = C.to_court(homography, feet_xy)
    inside = cy if end == 'far' else C.LENGTH - cy
    up = C.to_court(homography, (feet_xy[0], feet_xy[1] + 1.0))
    per_pixel = float(np.hypot(up[0] - cx, up[1] - cy))
    pixels = float(fit_px or 0.0) + FEET_BOX_SHARE * float(box_height or 0.0)
    return dict(metres_in_front_of_baseline=round(inside, 2), tolerance_metres=round(max(per_pixel, per_pixel * pixels), 2),
                metres_per_pixel=round(per_pixel, 3), court_xy=[round(cx, 2), round(cy, 2)])
