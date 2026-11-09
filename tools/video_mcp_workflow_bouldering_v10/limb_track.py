"""Limb placements measured with a pose model (bouldering_v9; bouldering_v10 adds distances to every registered
object per candidate, the de-duplication of registrations that follow one physical object, and each limb's
geometric check at the first frame).

For each limb end (left/right wrist, left/right ankle) the pose model's keypoint is followed through the whole
video, carried into a common frame through the camera's motion (the wall is planar: the chained frame-to-frame
homographies of holds.py), and scaled by the climber's own size in that frame (torso length: shoulder centre to
hip centre). A PLACEMENT CANDIDATE is a stretch where the limb end stays nearly still on the wall within reach of
an object being counted, including stretches that start at the first frame (the limb's starting position).

Every bound is derived from the video's own measurements or from body proportions, not fitted to a clip:
  keypoint noise sigma   per limb, from the second differences of its wall-relative track (constant-velocity
                         motion cancels; for white position noise of sigma per coordinate the second difference
                         has standard deviation sigma*sqrt(6)), with a robust scale (1.4826 x median absolute
                         deviation); floor half a source pixel (position quantisation).
  still radius           r = sigma * sqrt(-2 ln 0.05): 95% of a still keypoint's samples lie within r of its true
                         position (Rayleigh); a window counts as still when at least 80% of its samples lie within
                         r (inflated for the noise of the window's own median) of the window median.
  minimum stay           the time the limb, at its own median moving speed (median speed over the steps that are
                         larger than still-keypoint jitter), needs to cross the still disc (2r / speed), and at
                         least MIN_WINDOW frames: a shorter pause cannot be told apart from the limb passing
                         through or turning (a reach that touches and leaves - a miss - is not a placement).
  reach                  the limb end's segment length (hand length for a wrist, foot length for an ankle) as a
                         fraction of the torso length, from standard body-segment proportions of standing height
                         (Winter, Biomechanics and Motor Control of Human Movement: hand 0.108 H, foot 0.152 H,
                         shoulder height 0.818 H, hip height 0.530 H), plus the still radius, plus the object's
                         own radius (its bright blob at its first anchor, holds.outline).
  same object (v10)     two registrations follow one physical object when one's followed position lies inside
                         the other's bright blob (holds.outline) at the anchors nearest in time, or when their
                         followed positions stay within one object radius of each other (median over the frames
                         where both are in view; half a hand length when no blob was measured).
  geometric contact      (v10) a limb end is ON an object when its distance to the object's followed position,
                         less the object's radius, is within the limb's reach above. This does not look at the
                         object's light: a hand or shoe on a lit object covers its light, fully or partly.
Everything is a measurement shown to the agent; nothing here decides a touch.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

LIMB_POINTS = {'left hand': 9, 'right hand': 10, 'left foot': 15, 'right foot': 16}  # COCO-17 wrists and ankles
MARKS = {'left hand': 'LH', 'right hand': 'RH', 'left foot': 'LF', 'right foot': 'RF'}
MIN_SCORE = 0.3          # keypoint confidence below which a point is not used (mmpose's default kpt_thr)
_HEIGHT = dict(hand=0.108, foot=0.152, shoulder=0.818, hip=0.530)   # fractions of standing height (Winter)
END_REACH = {kind: _HEIGHT[kind] / (_HEIGHT['shoulder'] - _HEIGHT['hip']) for kind in ('hand', 'foot')}
NOISE_LEVEL = 0.95       # share of a still keypoint's samples inside the still radius
STILL_SHARE = 0.8        # share of a window's samples inside the radius for the window to count as still
MIN_WINDOW = 3           # frames: fewer samples cannot show a pause
TORSO_SMOOTH = 1.0       # seconds: running-median window of the torso length (zoom and posture change slowly)
VERSION = 1


def _kind(limb):
    return limb.split()[1]


# -- pose ----------------------------------------------------------------------------------------
def _sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def cache_key(video):
    from pose_side import MODEL_ROOT
    adapter = MODEL_ROOT / 'adapter.py'
    parts = [_sha(video['path']), _sha(adapter) if adapter.is_file() else 'no-adapter', 'x2', str(VERSION)]
    return hashlib.sha256(':'.join(parts).encode()).hexdigest()[:32]


def cache_dir(workspace):
    return Path(os.environ.get('VR_LIMB_TRACK_CACHE') or Path(workspace) / 'workflow' / 'pose_cache')


def keypoints(workspace, video, timeout=1800):
    """Per frame: None or {"k": 17 [x, y] source pixels, "s": 17 scores, "box": [x0, y0, x1, y1]} for the largest
    person, from RTMPose on 2x upscaled frames; cached by the video's content hash (and the model adapter's)."""
    path = cache_dir(workspace) / f'{cache_key(video)}.json'
    if path.is_file():
        rows = json.loads(path.read_text())
        if len(rows) == len(video['elapsed']):
            return rows
    import cv2
    from PIL import Image
    from holds import _frames
    from pose_side import _run_pose
    frames = [Image.fromarray(cv2.cvtColor(cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                                           cv2.COLOR_BGR2RGB)) for f in _frames(video)]
    records = _run_pose(frames, timeout)
    if len(records) != len(frames):
        raise RuntimeError(f'pose model returned {len(records)} records for {len(frames)} frames')
    rows = []
    for record in records:
        persons = (record.get('data') or {}).get('persons', [])
        if not persons:
            rows.append(None)
            continue
        p = max(persons, key=lambda q: (q['bbox_xyxy'][2] - q['bbox_xyxy'][0]) * (q['bbox_xyxy'][3] - q['bbox_xyxy'][1]))
        k = np.asarray(p['keypoints'], float) / 2
        s = np.asarray(p.get('keypoint_scores', [1.0] * len(k)), float)
        rows.append(dict(k=[[round(float(x), 2), round(float(y), 2)] for x, y in k],
                         s=[round(float(v), 3) for v in s], box=[round(float(v) / 2, 1) for v in p['bbox_xyxy']]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(rows))
    tmp.replace(path)
    return rows


# -- geometry ------------------------------------------------------------------------------------
def torso_lengths(rows, elapsed):
    """Torso length (shoulder centre to hip centre, px) per frame: a running median over TORSO_SMOOTH seconds of
    the frames where all four points are confident; the video's median where none is near."""
    n = len(rows)
    raw = np.full(n, np.nan)
    for k, row in enumerate(rows):
        if row and min(row['s'][i] for i in (5, 6, 11, 12)) >= MIN_SCORE:
            p = np.asarray(row['k'], float)
            raw[k] = np.hypot(*(p[[5, 6]].mean(0) - p[[11, 12]].mean(0)))
    valid = raw[np.isfinite(raw) & (raw > 0)]
    if not len(valid):
        raise ValueError('the pose model found no torso (shoulders and hips) in any frame')
    overall = float(np.median(valid))
    half = TORSO_SMOOTH / 2
    t = np.asarray(elapsed, float)
    out = np.empty(n)
    for k in range(n):
        near = raw[(np.abs(t - t[k]) <= half) & np.isfinite(raw) & (raw > 0)]
        out[k] = float(np.median(near)) if len(near) else overall
    return out


class Carrier:
    """Carries points between frames through hs (hs[k] maps frame k to k+1; None = a still camera)."""

    def __init__(self, hs, n):
        self.n = n
        self.fwd = [np.asarray(h, float) for h in hs] if hs is not None else None
        self.inv = [np.linalg.inv(h) for h in self.fwd] if hs is not None else None

    def to(self, k, js):
        """{j: 3x3 mapping frame j into frame k} for the frames js (all on one side or both sides of k)."""
        out = {k: np.eye(3)}
        if self.fwd is None:
            return {j: np.eye(3) for j in js}
        lo, hi = min(js + [k]), max(js + [k])
        m = np.eye(3)
        for j in range(k - 1, lo - 1, -1):           # j -> k = H[k-1] ... H[j]
            m = m @ self.fwd[j]
            out[j] = m.copy()
        m = np.eye(3)
        for j in range(k + 1, hi + 1):               # j -> k = inv(H[k]) ... inv(H[j-1])
            m = m @ self.inv[j - 1]
            out[j] = m.copy()
        return out


def _apply(m, p):
    v = m @ np.array([p[0], p[1], 1.0])
    return v[:2] / v[2]


def placements(elapsed, rows, holds_xy, counted, hs=None, hold_radius=None, every_xy=None):
    """Placement candidates per limb from per-frame keypoints.

    elapsed: seconds per frame; rows: keypoints() rows; holds_xy: {hold: [[x, y] or None per frame]} (followed
    positions); counted: hold ids the question counts (e.g. lit holds); hs: frame-to-frame homographies or None;
    hold_radius: {hold: radius in torso lengths}; every_xy: followed positions of every registered object
    (counted or not; default holds_xy) - each candidate lists its still position's distance (less the object's
    radius, torso lengths, median over its still frames) to each object within twice its reach, as
    hold_distances_torso. Returns {"candidates": [...], "bounds": {limb: {...}},
    "series": {limb: {"distance": [...], "speed": [...], "measured": [...]}}, "not_measured": {limb: [[a, b]]}}."""
    n = len(elapsed)
    t = np.asarray(elapsed, float)
    dt = float(np.median(np.diff(t))) if n > 1 else 1 / 30
    fps = 1 / dt
    torso = torso_lengths(rows, elapsed)
    carrier = Carrier(hs, n)
    radius = {h: float((hold_radius or {}).get(h) or 0.0) for h in holds_xy}
    counted = [h for h in holds_xy if h in set(counted)]
    every_xy = holds_xy if every_xy is None else every_xy
    radius.update({h: float((hold_radius or {}).get(h) or 0.0) for h in every_xy if h not in radius})
    out = dict(candidates=[], bounds={}, series={}, not_measured={})
    for limb, idx in LIMB_POINTS.items():
        P = np.full((n, 2), np.nan)
        for k, row in enumerate(rows):
            if row and row['s'][idx] >= MIN_SCORE:
                P[k] = row['k'][idx]
        ok = np.isfinite(P[:, 0])
        # 1. noise from wall-relative second differences
        d2 = []
        for k in range(1, n - 1):
            if ok[k - 1] and ok[k] and ok[k + 1]:
                m = carrier.to(k, [k - 1, k + 1])
                a, c = _apply(m[k - 1], P[k - 1]), _apply(m[k + 1], P[k + 1])
                d2.append((a + c - 2 * P[k]) / torso[k])
        floor = 0.5 / float(np.median(torso))
        if len(d2) >= 10:
            d2 = np.asarray(d2)
            mad = np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0) * 1.4826 / math.sqrt(6)
            sigma = max(floor, float(np.sqrt(np.mean(mad ** 2))))
        else:
            sigma = floor
        r_still = sigma * math.sqrt(-2 * math.log(1 - NOISE_LEVEL))
        # 2. step speeds; the limb's own moving speed
        speed = np.full(n, np.nan)
        for k in range(1, n):
            if ok[k - 1] and ok[k]:
                a = _apply(carrier.to(k, [k - 1])[k - 1], P[k - 1])
                speed[k] = np.hypot(*(a - P[k])) / torso[k] / (t[k] - t[k - 1])
        steps = speed[np.isfinite(speed)] * dt
        moving = steps[steps > math.sqrt(2) * r_still]
        v_move = float(np.median(moving)) / dt if len(moving) else None
        min_stay = max((MIN_WINDOW - 1) / fps, 2 * r_still / v_move if v_move else 0.0)
        h = max(1, math.ceil(min_stay * fps / 2))
        reach_end = END_REACH[_kind(limb)] + r_still
        # 3. still windows and the counted object within reach
        nearest = [None] * n
        around = [None] * n
        distance = np.full(n, np.nan)
        for k in range(n):
            if ok[k] and counted:
                best = min(((np.hypot(*(P[k] - holds_xy[hd][k])) / torso[k] - radius[hd], hd) for hd in counted
                            if holds_xy[hd][k] is not None), default=None)
                if best is not None:
                    distance[k] = best[0]
            js = [j for j in range(max(0, k - h), min(n, k + h + 1)) if ok[j]]
            if len(js) < max(MIN_WINDOW, math.ceil(0.5 * (min(n, k + h + 1) - max(0, k - h)))) or not ok[k]:
                continue
            maps = carrier.to(k, js)
            Q = np.array([_apply(maps[j], P[j]) for j in js]) / torso[k]
            centre = np.median(Q, axis=0)
            allowed = r_still * math.sqrt(1 + math.pi / (2 * len(js)))
            if np.mean(np.hypot(*(Q - centre).T) <= allowed) < STILL_SHARE:
                continue
            spot = centre * torso[k]
            near = sorted((np.hypot(*(spot - holds_xy[hd][k])) / torso[k] - radius[hd], hd) for hd in counted
                          if holds_xy[hd][k] is not None)
            near = [(d, hd) for d, hd in near if d <= reach_end]
            if near:
                nearest[k] = (near[0][1], tuple(sorted(hd for _, hd in near)), near[0][0])
                around[k] = {hd: np.hypot(*(spot - every_xy[hd][k])) / torso[k] - radius[hd] for hd in every_xy
                             if every_xy[hd][k] is not None}
        # 4. group consecutive still frames at the same nearest object (gaps under one window are bridged)
        groups = []
        for k in range(n):
            if nearest[k] is None:
                continue
            if groups and groups[-1]['hold'] == nearest[k][0] and k - groups[-1]['frames'][-1] <= 2 * h + 1:
                groups[-1]['frames'].append(k)
                groups[-1]['near'] |= set(nearest[k][1])
                groups[-1]['d'].append(nearest[k][2])
            else:
                groups.append(dict(hold=nearest[k][0], frames=[k], near=set(nearest[k][1]), d=[nearest[k][2]]))
        found = []
        for g in groups:
            a, b = max(0, g['frames'][0] - h), min(n - 1, g['frames'][-1] + h)
            if t[b] - t[a] + dt < min_stay:
                continue
            spread = {}
            for k in g['frames']:
                for hd, d in (around[k] or {}).items():
                    spread.setdefault(hd, []).append(d)
            distances = {hd: round(float(np.median(v)), 3) for hd, v in sorted(spread.items())
                         if float(np.median(v)) <= 2 * reach_end}
            found.append(dict(limb=limb, hold=g['hold'], near_holds=sorted(g['near']),
                              start_seconds=round(float(t[a]), 3), end_seconds=round(float(t[b]), 3),
                              closest_seconds=round(float(t[g['frames'][len(g['frames']) // 2]]), 3),
                              distance_torso=round(float(np.median(g['d'])), 2),
                              starting_position=bool(a == 0),
                              geometric_contact=True, reach_torso=round(reach_end, 3),
                              hold_distances_torso=distances))
        for m, c in enumerate(found):
            c['candidate'] = f'{MARKS[limb]}{m + 1:02d}'
        out['candidates'] += found
        # stretches the pose model could not measure (longer than the minimum stay)
        gaps, start = [], None
        for k in range(n + 1):
            if k < n and not ok[k]:
                start = k if start is None else start
            elif start is not None:
                if t[k - 1] - t[start] + dt >= min_stay:
                    gaps.append([round(float(t[start]), 3), round(float(t[k - 1]), 3)])
                start = None
        out['not_measured'][limb] = gaps
        out['bounds'][limb] = dict(
            noise_sigma_torso=round(sigma, 4), still_radius_torso=round(r_still, 4),
            moving_speed_torso_per_s=None if v_move is None else round(v_move, 3),
            min_stay_seconds=round(min_stay, 3), window_frames=2 * h + 1, reach_torso=round(reach_end, 3),
            measured_share=round(float(ok.mean()), 3) if n else 0.0, torso_px_median=round(float(np.median(torso)), 1))
        out['series'][limb] = dict(distance=[None if not np.isfinite(v) else round(float(v), 3) for v in distance],
                                   speed=[None if not np.isfinite(v) else round(float(v), 3) for v in speed],
                                   measured=[bool(v) for v in ok])
    out['candidates'].sort(key=lambda c: (c['start_seconds'], c['limb']))
    return out


def hold_radii(frames, anchors, torso):
    """{hold: radius in torso lengths} of each object's bright blob at its first anchor (0 when none is found).
    The blob is sought within one foot length (body proportions) of the anchor."""
    from holds import _blob_area
    radii = {}
    for hold, marks in anchors.items():
        mark = min(marks, key=lambda a: a['frame'])
        size = float(torso[mark['frame']])
        try:
            area = _blob_area(frames[mark['frame']], mark['xy'], max(4, int(round(END_REACH['foot'] * size))))
        except Exception:  # noqa: BLE001 - a measurement aid only
            area = None
        radii[hold] = round(math.sqrt(area / math.pi) / size, 3) if area else 0.0
    return radii


# -- one id per physical object (bouldering_v10) ---------------------------------------------------
SAME_FALLBACK = END_REACH['hand'] / 2   # object radius (torso lengths) when no blob was measured: half a hand
BLOB_SLACK = 1.5                        # px: a point this close outside a blob's contour is on its edge


def blob_contour(frame, xy, torso_px):
    """The bright blob (holds.outline) holding the point xy, as a contour in frame pixels; None when there is no
    blob at the point itself (the anchor is not on a bright object). Sought within one foot length of xy."""
    import cv2
    from holds import outline
    r = max(4, int(round(END_REACH['foot'] * float(torso_px))))
    x, y = (int(round(v)) for v in xy)
    h, w = frame.shape[:2]
    x0, y0 = max(0, x - r), max(0, y - r)
    crop = frame[y0:min(h, y + r), x0:min(w, x + r)]
    if crop.size == 0:
        return None
    contour = outline(crop, x - x0, y - y0)
    if contour is None:
        return None
    contour = contour + np.array([x0, y0], dtype=contour.dtype)
    if cv2.pointPolygonTest(contour, (float(xy[0]), float(xy[1])), True) < -BLOB_SLACK:
        return None
    return contour


def same_objects(frames, anchors, positions, radius, torso, order=None, counted=None):
    """Registrations that follow one physical object. anchors {hold: [{frame, xy}]}, positions {hold: [[x, y] or
    None per frame]} (holds.follow), radius {hold: torso lengths}, torso: px per frame; order: registration order;
    counted: ids of counted objects. Two registrations are the same object when (a) at the anchors of the two
    nearest in time, one's followed position lies inside the other's blob, or (b) the median distance between
    their followed positions over the frames where both are in view is within the larger object radius
    (SAME_FALLBACK when neither has a measured blob). Groups are closed transitively; the id kept is the first
    counted one in order (else the first). Returns (merged {alias: kept}, evidence [{holds, kept, test,
    distance_torso, frames_compared}])."""
    import cv2
    order = list(order or anchors)
    counted = set(counted or [])
    ids = [h for h in order if h in positions]
    parent = {h: h for h in ids}

    def root(h):
        while parent[h] != h:
            parent[h] = parent[parent[h]]
            h = parent[h]
        return h
    contours = {}

    def contour(h, mark):
        key = (h, mark['frame'])
        if key not in contours:
            contours[key] = blob_contour(frames[mark['frame']], mark['xy'], torso[mark['frame']]) if frames else None
        return contours[key]
    evidence = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            pa, pb = positions[a], positions[b]
            both = [k for k in range(len(pa)) if pa[k] is not None and pb[k] is not None]
            if not both:
                continue
            d = [math.hypot(pa[k][0] - pb[k][0], pa[k][1] - pb[k][1]) / float(torso[k]) for k in both]
            median = float(np.median(d))
            limit = max(float(radius.get(a) or 0.0), float(radius.get(b) or 0.0)) or SAME_FALLBACK
            test = None
            if median <= limit:
                test = 'followed positions coincide'
            else:
                ma, mb = min(((x, y) for x in anchors[a] for y in anchors[b]), key=lambda m: abs(m[0]['frame'] - m[1]['frame']))
                for (h, mark), other in (((a, ma), pb), ((b, mb), pa)):
                    c = contour(h, mark)
                    p = other[mark['frame']]
                    if c is not None and p is not None and \
                            cv2.pointPolygonTest(c, (float(p[0]), float(p[1])), True) >= -BLOB_SLACK:
                        test = 'one lies inside the other\'s blob'
                        break
            if test:
                ra, rb = root(a), root(b)
                if ra != rb:
                    parent[max(ra, rb, key=ids.index)] = min(ra, rb, key=ids.index)
                evidence.append(dict(holds=[a, b], test=test, distance_torso=round(median, 3),
                                     radius_torso=round(limit, 3), frames_compared=len(both)))
    groups = {}
    for h in ids:
        groups.setdefault(root(h), []).append(h)
    merged = {}
    for members in groups.values():
        kept = next((h for h in members if h in counted), members[0])
        for h in members:
            if h != kept:
                merged[h] = kept
    for e in evidence:
        e['kept'] = merged.get(e['holds'][0], e['holds'][0])
    return merged, evidence


def start_checks(elapsed, rows, holds_xy, counted, radius, bounds, torso, window=0.5):
    """Each limb at the first frame (or the first frame within window seconds where the pose model measures it):
    its nearest counted object and the geometric verdict - "on" when its distance to the object's followed
    position, less the object's radius, is within the limb's reach (bounds[limb]["reach_torso"]), else "off";
    "not measured" when the limb end is not measured in that window. Also the nearest registered object of any
    kind. Light is not used: a limb on a lit object covers its light."""
    t = np.asarray(elapsed, float)
    counted = set(counted)
    out = {}
    for limb, idx in LIMB_POINTS.items():
        check = dict(check=f'{MARKS[limb]}00', limb=limb, verdict='not measured', hold=None)
        frames = [k for k in range(len(t)) if t[k] - t[0] <= window + 1e-9]
        k = next((j for j in frames if rows[j] and rows[j]['s'][idx] >= MIN_SCORE), None)
        if k is not None:
            p = np.asarray(rows[k]['k'][idx], float)
            dist = sorted((round(float(np.hypot(*(p - np.asarray(xy[k], float))) / torso[k]
                                       - float(radius.get(h) or 0.0)), 3), h)
                          for h, xy in holds_xy.items() if xy[k] is not None)
            lit = [(d, h) for d, h in dist if h in counted]
            reach = float(bounds[limb]['reach_torso'])
            check.update(frame_index=k, seconds=round(float(t[k]), 3), point_xy=[round(float(v), 1) for v in p],
                         reach_torso=round(reach, 3),
                         nearest_registered=dict(hold=dist[0][1], distance_torso=dist[0][0]) if dist else None)
            if lit:
                check.update(hold=lit[0][1], distance_torso=lit[0][0], verdict='on' if lit[0][0] <= reach else 'off')
            else:
                check.update(verdict='off')
        out[limb] = check
    return out


# -- sheet ---------------------------------------------------------------------------------------
TILES_PER_PAGE = 12
TILE = 200


def sheet(video, frames, rows, result, limb, page, holds_xy, counted):
    """One limb: a time plot (distance to the nearest counted object and wall-relative speed, in torso lengths;
    candidate stretches shaded; unmeasured frames grey) above magnified tiles of the limb at each candidate's
    middle frame (and, on page 0, at the first frame). Returns (jpeg, mapping, pages)."""
    import io
    import cv2
    from PIL import Image
    elapsed = video['elapsed']
    duration = max(float(elapsed[-1]), 1e-6)
    mine = [c for c in result['candidates'] if c['limb'] == limb]
    items = ([dict(candidate='start', closest_seconds=float(elapsed[0]), hold=None)] + mine)
    pages = max(1, math.ceil(len(items) / TILES_PER_PAGE))
    if type(page) is not int or not 0 <= page < pages:
        raise ValueError(f'page must be 0..{pages - 1}')
    chosen = items[page * TILES_PER_PAGE:(page + 1) * TILES_PER_PAGE]
    width = 6 * TILE
    # plot
    plot_h = 240
    plot = np.full((plot_h, width, 3), 24, np.uint8)
    series, bounds = result['series'][limb], result['bounds'][limb]
    x_of = lambda s: int(40 + (width - 60) * s / duration)
    top, bottom = 20, plot_h - 30
    cap = 3.0
    y_of = lambda v: int(bottom - (bottom - top) * min(v, cap) / cap)
    for c in mine:
        cv2.rectangle(plot, (x_of(c['start_seconds']), top), (max(x_of(c['end_seconds']), x_of(c['start_seconds']) + 2), bottom),
                      (40, 110, 40), -1)
        cv2.putText(plot, c['candidate'][2:], (x_of(c['start_seconds']), top + 12), 0, 0.35, (200, 255, 200), 1)
    for k, m in enumerate(series['measured']):
        if not m:
            cv2.line(plot, (x_of(elapsed[k]), bottom + 4), (x_of(elapsed[k]), bottom + 10), (128, 128, 128), 1)
    cv2.line(plot, (40, y_of(bounds['reach_torso'])), (width - 20, y_of(bounds['reach_torso'])), (0, 200, 255), 1)
    speed_cap = max(1e-6, 4 * (bounds['moving_speed_torso_per_s'] or 1.0))
    for key, colour, scale in (('distance', (255, 220, 0), 1.0), ('speed', (0, 140, 255), cap / speed_cap)):
        pts = [(x_of(elapsed[k]), y_of(v * scale)) for k, v in enumerate(series[key]) if v is not None]
        for a, b in zip(pts, pts[1:]):
            if b[0] - a[0] <= 3:
                cv2.line(plot, a, b, colour, 1)
    for s in range(0, int(duration) + 1, max(1, int(duration // 20) or 1)):
        cv2.putText(plot, f'{s}', (x_of(s) - 4, plot_h - 6), 0, 0.35, (220, 220, 220), 1)
    cv2.putText(plot, f'{limb}: distance to nearest counted object (cyan, torso lengths, top={cap:g}), reach line '
                f'(yellow), speed (orange, top={speed_cap:.2f}/s), candidates green, grey ticks = not measured',
                (4, 12), 0, 0.38, (255, 255, 255), 1)
    # tiles
    idx = LIMB_POINTS[limb]
    torso = torso_lengths(rows, elapsed)
    tiles, mapping = [], []
    for n_tile, item in enumerate(chosen):
        k = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - item['closest_seconds']))
        frame = frames[k]
        row = rows[k]
        size = float(torso[k])
        if row and row['s'][idx] >= MIN_SCORE:
            cx, cy = row['k'][idx]
        elif row:
            cx, cy = np.mean([p for p, s in zip(row['k'], row['s']) if s >= MIN_SCORE] or row['k'], axis=0)
        else:
            cx, cy = video['width'] / 2, video['height'] / 2
        r = max(12, int(round(1.5 * size)))
        x0, y0 = int(cx) - r, int(cy) - r
        pad = cv2.copyMakeBorder(frame, r, r, r, r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        crop = pad[y0 + r:y0 + 3 * r, x0 + r:x0 + 3 * r].copy()
        z = TILE / crop.shape[0]
        tile = cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
        for hd, path in holds_xy.items():
            if path[k] is None:
                continue
            px, py = int((path[k][0] - x0) * z), int((path[k][1] - y0) * z)
            if 0 <= px < TILE and 0 <= py < TILE:
                colour = (255, 0, 255) if hd == item.get('hold') else ((0, 255, 255) if hd in counted else (160, 160, 160))
                cv2.circle(tile, (px, py), max(4, int(0.15 * size * z)), colour, 1)
                cv2.putText(tile, hd, (px + 5, py - 3), 0, 0.35, colour, 1)
        if row and row['s'][idx] >= MIN_SCORE:
            cv2.drawMarker(tile, (int((cx - x0) * z), int((cy - y0) * z)), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
        label = item['candidate'] if item['candidate'] == 'start' else \
            f"{item['candidate']} {item['start_seconds']:.2f}-{item['end_seconds']:.2f}s"
        cv2.putText(tile, label, (3, 12), 0, 0.38, (255, 255, 255), 1)
        cv2.putText(tile, f'f{k} {elapsed[k]:.2f}s', (3, TILE - 5), 0, 0.38, (255, 255, 255), 1)
        tiles.append(tile)
        mapping.append(dict(frame_index=k, seconds=elapsed[k], event=item['candidate'],
                            sheet_image_box=[(n_tile % 6) * TILE, plot_h + (n_tile // 6) * TILE,
                                             (n_tile % 6 + 1) * TILE, plot_h + (n_tile // 6 + 1) * TILE]))
    grid = []
    for start in range(0, len(tiles), 6):
        part = tiles[start:start + 6]
        grid.append(np.hstack(part + [np.zeros_like(tiles[0])] * (6 - len(part))))
    image = np.vstack([plot] + grid)
    buffer = io.BytesIO()
    Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(buffer, format='JPEG', quality=88)
    return buffer.getvalue(), mapping, pages
