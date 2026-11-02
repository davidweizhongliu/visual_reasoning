"""Fixed objects followed through a moving camera, and the limbs that come within reach of them.

Made for touches on climbing holds (bouldering_v1; v2 widens the reach, joins rows of one limb across short
breaks and draws every limb end and a magnified view of the object; v3 sets beside that view the same area
from a clear moment, warped into the current frame, so a limb covering part of the object shows as a change; v4
outlines the object as it looks at that clear moment on both views, and rejects clear moments whose object
looks much larger than usual, i.e. something the pose model missed is on it; v5 gives each candidate row the
limb's median speed relative to the object, as a measurement only; v6 measures how much of the object's outline
is covered over each row and marks a row resting_contact when the limb rests on a covered object; v7 marks a
row handover_from when another limb of the same kind leaves the object as this one stays on it; v8 marks a row
inside_grip when it is not resting contact and lies within another limb's resting-contact row on the object), usable for any object fixed to a flat surface:
  follow      the wall is planar, so consecutive frames are related by a homography (estimated from tracked
              features with RANSAC, which ignores the moving climber). Chaining them carries a point marked
              on a hold in one frame to every other frame; each frame uses the hold's nearest anchor in time,
              so a hold re-marked later is followed from there.
  limbs       RTMPose (open-mmlab/mmpose, Apache-2.0) on 2x upscaled frames: both wrists, and both toes
              extrapolated from the ankle along the shin (a foot stands on a hold with its toe, a shoe-length
              beyond the ankle keypoint).
  candidates  intervals where a wrist or toe is within REACH shin-lengths of a followed hold. They over-propose
              on purpose; the agent confirms each touch on drawn native frames.
Everything is a measurement shown to the agent; nothing here decides a touch.
"""
import json
from pathlib import Path

import numpy as np

LIMBS = {'left hand': (9, 7), 'right hand': (10, 8), 'left foot': (15, 13), 'right foot': (16, 14)}  # (end, joint before)
TOE_EXTENSION = 0.5   # toe = ankle + this x (ankle - knee)
REACH = 0.8           # a limb end within this many shin lengths of a hold is a candidate (the toe point can sit
                      # beside the hold when the shoe is on it)
MIN_SCORE = 0.3       # keypoint confidence below which a limb end is not used
JOIN_GAP = 0.5        # seconds: candidate frames closer than this form one interval (a limb staying on a hold
                      # drifts in and out of reach; one grip should be one row)
MIN_LENGTH = 0.1      # seconds: shorter intervals are dropped


def _frames(video):
    import cv2
    cap = cv2.VideoCapture(video['decode_path'])
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    if len(frames) != len(video['elapsed']):
        raise ValueError('Decoder returned an unexpected frame count')
    return frames


def homographies(workspace, video):
    """H[k] maps frame k to frame k+1 (3x3 lists), cached in the workspace."""
    import cv2
    cache = Path(workspace) / 'workflow' / 'homographies.json'
    if cache.is_file():
        return [np.asarray(h) for h in json.loads(cache.read_text())]
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in _frames(video)]
    out = []
    for a, b in zip(grey, grey[1:]):
        p0 = cv2.goodFeaturesToTrack(a, 400, 0.01, 4)
        h = None
        if p0 is not None and len(p0) >= 8:
            p1, status, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(15, 15), maxLevel=3)
            good = status[:, 0] == 1
            if good.sum() >= 8:
                h, _ = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 2.0)
        out.append(np.eye(3) if h is None else h)
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps([h.tolist() for h in out]))
    return out


def follow(workspace, video, anchors):
    """Positions of each hold in every frame: {hold_id: [[x, y] or None per frame]}. anchors:
    {hold_id: [{"frame": int, "xy": [x, y]}, ...]}; a frame uses the hold's nearest anchor in time."""
    import cv2
    hs = homographies(workspace, video)
    n, width, height = len(video['elapsed']), video['width'], video['height']
    result = {}
    for hold, marks in anchors.items():
        paths = []
        for mark in marks:
            path = [None] * n
            path[mark['frame']] = np.asarray(mark['xy'], float)
            point = np.array([[mark['xy']]], np.float32)
            for k in range(mark['frame'], n - 1):
                point = cv2.perspectiveTransform(point, hs[k]); path[k + 1] = point[0, 0].astype(float)
            point = np.array([[mark['xy']]], np.float32)
            for k in range(mark['frame'], 0, -1):
                point = cv2.perspectiveTransform(point, np.linalg.inv(hs[k - 1])); path[k - 1] = point[0, 0].astype(float)
            paths.append((mark['frame'], path))
        positions = []
        for k in range(n):
            frame, path = min(paths, key=lambda p: abs(p[0] - k))
            x, y = path[k]
            positions.append([round(float(x), 1), round(float(y), 1)] if 0 <= x < width and 0 <= y < height else None)
        result[hold] = positions
    return result


def limbs(workspace, video, timeout=1800):
    """Per frame: {limb: [x, y, score]} for the largest person, and the shin length (px); cached."""
    import cv2
    from PIL import Image
    from pose_side import _run_pose
    cache = Path(workspace) / 'workflow' / 'limbs.json'
    if cache.is_file():
        return json.loads(cache.read_text())
    frames = [Image.fromarray(cv2.cvtColor(cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                                           cv2.COLOR_BGR2RGB)) for f in _frames(video)]
    records = _run_pose(frames, timeout)
    out = []
    for record in records:
        persons = (record.get('data') or {}).get('persons', [])
        if not persons:
            out.append(None)
            continue
        p = max(persons, key=lambda q: (q['bbox_xyxy'][2] - q['bbox_xyxy'][0]) * (q['bbox_xyxy'][3] - q['bbox_xyxy'][1]))
        k = np.asarray(p['keypoints'], float) / 2
        s = np.asarray(p.get('keypoint_scores', [1.0] * len(k)), float)
        shins = [np.hypot(*(k[a] - k[b])) for a, b in ((15, 13), (16, 14)) if min(s[a], s[b]) >= MIN_SCORE]
        row = dict(shin=round(float(np.median(shins)), 1) if shins else None)
        for name, (end, before) in LIMBS.items():
            point = k[end] + (TOE_EXTENSION * (k[end] - k[before]) if 'foot' in name else 0)
            row[name] = [round(float(point[0]), 1), round(float(point[1]), 1), round(float(min(s[end], s[before])), 2)]
        out.append(row)
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def candidates(video, positions, limb_rows):
    """Intervals where a limb end is within REACH shin lengths of a hold:
    [{hold, limb, start_seconds, end_seconds, closest_seconds, closest_shin_lengths, median_speed}], median_speed
    being the limb end's median speed relative to the hold over the interval, in shin lengths per second (None
    when fewer than two consecutive frames are measured)."""
    elapsed = video['elapsed']
    shins = [r['shin'] for r in limb_rows if r and r.get('shin')]
    default_shin = float(np.median(shins)) if shins else 0.1 * video['height']
    found = []
    for hold, path in positions.items():
        for limb in LIMBS:
            near = []
            for k, (pos, row) in enumerate(zip(path, limb_rows)):
                if pos is None or not row or row[limb][2] < MIN_SCORE:
                    continue
                d = np.hypot(row[limb][0] - pos[0], row[limb][1] - pos[1]) / (row.get('shin') or default_shin)
                if d <= REACH:
                    near.append((k, float(d)))
            groups = []
            for k, d in near:
                if groups and elapsed[k] - elapsed[groups[-1][-1][0]] <= JOIN_GAP:
                    groups[-1].append((k, d))
                else:
                    groups.append([(k, d)])
            for g in groups:
                if elapsed[g[-1][0]] - elapsed[g[0][0]] < MIN_LENGTH:
                    continue
                best = min(g, key=lambda x: x[1])
                found.append(dict(hold=hold, limb=limb, start_seconds=round(elapsed[g[0][0]], 3),
                                  end_seconds=round(elapsed[g[-1][0]], 3), closest_seconds=round(elapsed[best[0]], 3),
                                  closest_shin_lengths=round(best[1], 2),
                                  median_speed=_relative_speed(path, limb_rows, limb, elapsed, g[0][0], g[-1][0],
                                                               default_shin)))
    return sorted(found, key=lambda c: (c['start_seconds'], c['hold'], c['limb']))


LIMB_MARKS = {'left hand': 'LH', 'right hand': 'RH', 'left foot': 'LF', 'right foot': 'RF'}
INSET = 6             # magnification of the inset around the focus object
INSET_RADIUS = 0.6    # inset half-width in shin lengths
CLEAR = 1.2           # a reference moment has every confident limb end farther than this (shin lengths) from the object
OUTLINE_V = 90        # HSV value above which a pixel belongs to a (light-coloured or lit) hold rather than the dark wall
BLOB_RATIO = 1.8      # a clear moment whose object blob is this many times its typical area has something on it
# resting_contact (bouldering_v6, fitted on the training clip): a row whose object outline is at least COVER_MIN
# covered (median over the row), whose limb moves at most SPEED_MAX shin lengths/s relative to it, for at least
# CONTACT_LENGTH seconds.
COVER_MIN = 0.2
SPEED_MAX = 1.5
CONTACT_LENGTH = 1.0
COVER_DIFF = 50      # per-channel change from the clear view above which an outline pixel counts as covered
COVER_RADIUS = 12    # half-size (source px) of the area searched for the outline
# handover (bouldering_v7): row B (another hand, or the other foot) starts no later than HANDOVER_GAP s after row A
# on the same object ends, and in the HANDOVER_WINDOW s after A ends A's limb is out of reach while B's is within
# reach in at least HANDOVER_SHARE of the measured frames, and B lasts at least HANDOVER_WINDOW s beyond A's end.
HANDOVER_GAP = 0.5
HANDOVER_WINDOW = 1.0
HANDOVER_SHARE = 0.6


def _relative_speed(path, limb_rows, limb, elapsed, first, last, default_shin):
    """Median speed of a limb end relative to a hold between consecutive measured frames, shin lengths per second."""
    speeds = []
    for k in range(first + 1, last + 1):
        a, b = limb_rows[k - 1], limb_rows[k]
        if not a or not b or path[k - 1] is None or path[k] is None or min(a[limb][2], b[limb][2]) < MIN_SCORE:
            continue
        before = np.subtract(a[limb][:2], path[k - 1])
        after = np.subtract(b[limb][:2], path[k])
        speeds.append(np.hypot(*(after - before)) / (b.get('shin') or default_shin) / (elapsed[k] - elapsed[k - 1]))
    return round(float(np.median(speeds)), 2) if speeds else None


def draw(video, indices, positions, limb_rows=None, focus=None, scale=2.5, labels=True, reference=None):
    """Frames with every followed hold circled and labelled. With focus (hold, limb): that hold drawn thicker,
    that limb's end point marked with a red cross, the other limb ends with small labelled points, and a
    magnified unmarked inset of the area around the hold in a corner. reference: (frame, homographies) - the inset
    then pairs the same area at that frame, warped into the current frame (left, 'clear'), with the current view
    (right, 'now'). Returns (jpeg bytes, mapping)."""
    import io
    import cv2
    from PIL import Image
    frames = _frames(video)
    tiles, mapping = [], []
    for k in indices:
        img = cv2.resize(frames[k], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for hold, path in positions.items():
            if path[k] is None:
                continue
            x, y = (int(v * scale) for v in path[k])
            bold = focus is not None and focus[0] == hold
            cv2.circle(img, (x, y), int(7 * scale), (255, 0, 255) if bold else (0, 255, 255), 3 if bold else 1)
            if labels:
                cv2.putText(img, hold, (x + int(8 * scale), y), 0, 0.45, (255, 255, 255), 1)
        if focus is not None and limb_rows and limb_rows[k]:
            for limb, mark in LIMB_MARKS.items():
                lx, ly, ls = limb_rows[k][limb]
                if ls < MIN_SCORE:
                    continue
                if limb == focus[1]:
                    cv2.drawMarker(img, (int(lx * scale), int(ly * scale)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
                else:
                    cv2.circle(img, (int(lx * scale), int(ly * scale)), 3, (0, 165, 255), -1)
                    cv2.putText(img, mark, (int(lx * scale) + 4, int(ly * scale) - 4), 0, 0.4, (0, 165, 255), 1)
        if focus is not None and positions.get(focus[0]) and positions[focus[0]][k] is not None:
            ref = None
            if reference is not None:  # (frame, homographies)
                ref = cv2.warpPerspective(frames[reference[0]], chain(reference[1], reference[0], k),
                                          (video['width'], video['height']))
            _inset(img, frames[k], positions[focus[0]][k], limb_rows[k] if limb_rows else None, video, ref,
                   video['elapsed'][reference[0]] if reference is not None else None)
        cv2.putText(img, f'f{k} {video["elapsed"][k]:.2f}s', (4, 16), 0, 0.5, (255, 255, 255), 2)
        tiles.append(img)
    columns = min(6, len(tiles))
    rows = [np.hstack(tiles[r:r + columns] + [np.zeros_like(tiles[0])] * (columns - len(tiles[r:r + columns])))
            for r in range(0, len(tiles), columns)]
    sheet = np.vstack(rows)
    h, w = tiles[0].shape[:2]
    for n, k in enumerate(indices):
        mapping.append(dict(frame_index=k, seconds=video['elapsed'][k],
                            sheet_image_box=[(n % columns) * w, (n // columns) * h, (n % columns + 1) * w, (n // columns + 1) * h]))
    buffer = io.BytesIO()
    Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).save(buffer, format='JPEG', quality=88)
    return buffer.getvalue(), mapping


def _inset(img, frame, centre, limb_row, video, reference=None, reference_seconds=None):
    """Paste a magnified, unmarked view of the native frame around centre into the tile corner farthest from it;
    with a reference frame (already warped into this one), the same area of it on the left."""
    import cv2
    shin = (limb_row or {}).get('shin') or 0.1 * video['height']
    r = max(8, int(round(INSET_RADIUS * shin)))
    x, y = (int(round(v)) for v in centre)
    h, w = frame.shape[:2]
    box = (slice(max(0, y - r), min(h, y + r)), slice(max(0, x - r), min(w, x + r)))
    crops = [frame[box]] if reference is None else [reference[box], frame[box]]
    if crops[-1].size == 0:
        return
    th, tw = img.shape[:2]
    side = min(th, tw) // 2 if reference is None else min(th // 3, tw // 2)
    zoom = min(INSET, side / max(crops[-1].shape[:2]))
    patches = [cv2.resize(c, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC) for c in crops]
    if reference is not None:
        contour = outline(crops[0], x - box[1].start, y - box[0].start)
        if contour is not None:
            for patch in patches:
                cv2.drawContours(patch, [(contour * zoom + zoom / 2).astype(np.int32)], -1, (255, 0, 255), 2)
    ph, pw = patches[0].shape[:2]
    oy = th - ph if y / h < 0.5 else 0
    ox = (0 if x / w > 0.5 else tw - pw) if reference is None else 0
    for n, patch in enumerate(patches):
        left = ox + n * pw
        img[oy:oy + ph, left:left + pw] = patch
        cv2.rectangle(img, (left, oy), (left + pw - 1, oy + ph - 1), (255, 0, 255), 2)
    if reference is not None:
        cv2.putText(img, f'clear {reference_seconds:.1f}s', (ox + 4, oy + 14), 0, 0.45, (255, 255, 255), 2)
        cv2.putText(img, 'now', (ox + pw + 4, oy + 14), 0, 0.45, (255, 255, 255), 2)


def chain(hs, a, b):
    """Homography mapping frame a to frame b (hs[k] maps k to k+1)."""
    m = np.eye(3)
    if a < b:
        for k in range(a, b):
            m = hs[k] @ m
    else:
        for k in range(a, b, -1):
            m = np.linalg.inv(hs[k - 1]) @ m
    return m


def outline(crop, cx, cy):
    """The object's outline in a crop (crop coordinates): the bright blob holding, or nearest to, (cx, cy)."""
    import cv2
    mask = (cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 2] > OUTLINE_V).astype(np.uint8)
    count, labels = cv2.connectedComponents(mask)
    if count < 2:
        return None
    ys, xs = np.nonzero(labels)
    nearest = ((xs - cx) ** 2 + (ys - cy) ** 2).argmin()
    contours, _ = cv2.findContours((labels == labels[ys[nearest], xs[nearest]]).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea) if contours else None


def _blob_area(frame, centre, radius):
    import cv2
    x, y = (int(round(v)) for v in centre)
    h, w = frame.shape[:2]
    crop = frame[max(0, y - radius):min(h, y + radius), max(0, x - radius):min(w, x + radius)]
    if crop.size == 0:
        return None
    contour = outline(crop, x - max(0, x - radius), y - max(0, y - radius))
    return None if contour is None else cv2.contourArea(contour)


def clear_reference(anchor_frames, path, limb_rows, k, frames=None):
    """The frame nearest to k in which the object is in view, every limb end (whatever its pose confidence: a
    missed foot is usually a low-confidence one) is beyond CLEAR shin lengths of it and, given frames, its blob
    is not much larger than its typical area (a hand the pose model missed); the nearest anchor (the agent marked
    those where the object is clear) if there is none."""
    def clear(j):
        row, pos = limb_rows[j], path[j]
        if not row or pos is None or not row.get('shin'):
            return False
        return all(np.hypot(row[l][0] - pos[0], row[l][1] - pos[1]) / row['shin'] > CLEAR for l in LIMBS)
    usable = sorted((j for j in range(len(path)) if clear(j)), key=lambda j: abs(j - k))
    if frames is not None and usable:
        radius = max(8, int(round(INSET_RADIUS * float(np.median([limb_rows[j]['shin'] for j in usable])))))
        sample = usable[::max(1, len(usable) // 30)]
        areas = [a for a in (_blob_area(frames[j], path[j], radius) for j in sample) if a]
        typical = float(np.median(areas)) if areas else None
        for j in usable:
            area = _blob_area(frames[j], path[j], radius)
            if typical is None or (area and area <= BLOB_RATIO * typical):
                return j
    return usable[0] if usable else min(anchor_frames, key=lambda j: abs(j - k))

def _covered(frames, hs, path, reference, k):
    """Fraction of the object's outline (as it is at the reference frame, warped into frame k) that has changed."""
    import cv2
    if path[k] is None:
        return None
    x, y = (int(round(v)) for v in path[k])
    h, w = frames[k].shape[:2]
    r = COVER_RADIUS
    if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
        return None
    warped = cv2.warpPerspective(frames[reference], chain(hs, reference, k), (w, h))
    clear, now = warped[y - r:y + r, x - r:x + r], frames[k][y - r:y + r, x - r:x + r]
    contour = outline(clear, r, r)
    if contour is None:
        return None
    mask = np.zeros(clear.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, -1)
    if mask.sum() < 6:
        return None
    change = np.abs(now.astype(float) - clear.astype(float)).max(axis=2)
    return float((change[mask > 0] > COVER_DIFF).mean())


def mark_contact(rows, video, positions, limb_rows, anchor_frames, hs):
    """Add covered (median fraction of the object's outline covered over the row) and resting_contact to each row."""
    frames = _frames(video)
    elapsed = video['elapsed']
    for row in rows:
        path = positions[row['hold']]
        a = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - row['start_seconds']))
        b = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - row['end_seconds']))
        reference = clear_reference(anchor_frames[row['hold']], path, limb_rows, (a + b) // 2, frames)
        values = [c for c in (_covered(frames, hs, path, reference, k) for k in range(a, b + 1, 2)) if c is not None]
        row['covered'] = round(float(np.median(values)), 2) if values else None
        row['resting_contact'] = bool(row['covered'] is not None and row['covered'] >= COVER_MIN
                                      and row.get('median_speed') is not None and row['median_speed'] <= SPEED_MAX
                                      and row['end_seconds'] - row['start_seconds'] >= CONTACT_LENGTH)
    return rows


def mark_handover(rows, video, positions, limb_rows):
    """Add handover_from (the event of row A) to each row B taking over the same object from another limb of the
    same kind: A's limb leaves reach while B's stays, in the second after A ends."""
    elapsed = video['elapsed']
    for b in rows:
        for a in rows:
            if a is b or a['hold'] != b['hold'] or a['limb'] == b['limb'] or a['limb'].split()[1] != b['limb'].split()[1]:
                continue
            if not (a['start_seconds'] <= b['start_seconds'] <= a['end_seconds'] + HANDOVER_GAP) \
                    or b['end_seconds'] < a['end_seconds'] + HANDOVER_WINDOW:
                continue
            frames = [k for k, t in enumerate(elapsed) if a['end_seconds'] < t <= a['end_seconds'] + HANDOVER_WINDOW]
            votes = []
            for k in frames:
                row, pos = limb_rows[k], positions[b['hold']][k]
                if not row or pos is None or not row.get('shin') or min(row[a['limb']][2], row[b['limb']][2]) < MIN_SCORE:
                    continue
                gone = np.hypot(row[a['limb']][0] - pos[0], row[a['limb']][1] - pos[1]) / row['shin'] > REACH
                stays = np.hypot(row[b['limb']][0] - pos[0], row[b['limb']][1] - pos[1]) / row['shin'] <= REACH
                votes.append(gone and stays)
            if votes and np.mean(votes) >= HANDOVER_SHARE:
                b['handover_from'] = a['event']
    return rows


def mark_inside_grip(rows):
    """Add inside_grip (the event of row A) to each row B that is not resting_contact and lies within the interval
    of a resting_contact row A of another limb of the same kind on the same object: a pose point passing a limb
    that already rests there, not a second placement."""
    for b in rows:
        if b.get('resting_contact'):
            continue
        for a in rows:
            if (a is not b and a.get('resting_contact') and a['hold'] == b['hold'] and a['limb'] != b['limb']
                    and a['limb'].split()[1] == b['limb'].split()[1]
                    and a['start_seconds'] <= b['start_seconds'] and b['end_seconds'] <= a['end_seconds']):
                b['inside_grip'] = a['event']
                break
    return rows
