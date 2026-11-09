"""Person tracks from a SAM3 result, and who can reach the ball (volleyball_contact_v4, contact_ledger).

The registry of players is linked to SAM3 person tracks so that "the player who made this contact" is a measured
body in the frame, not an appearance guess: shirt numbers are often unreadable at broadcast resolution, and two
players of one team can jump at the ball together (one striking it, one a decoy).

Reading: manifest.json, frames/NNNNNN.json (objects with track_id, prompt, box_xywh_normalized, mask_area_pixels)
and masks/NNNNNN.npz (masks, track_ids). SAM3 frames are matched to video frames by their timestamps. Boxes are
kept in source pixels per video frame: {frame: {track_id: [x0, y0, x1, y1]}}.

REACH (where a player can meet the ball in the image), measured relative to that player's own size in the image so
that it holds for any camera distance and resolution. The ball and the player meeting it are at about the same
depth, so image proportions follow body proportions:
  size s       the player's stature in the image: the larger side of the box in that frame, or of the boxes of the
               same track within REACH_WINDOW_S seconds (90th percentile), whichever is larger - a crouching,
               diving or lying player keeps the size measured while standing or jumping nearby.
  sideways     half the arm span from the body's vertical centre line; arm span is about equal to stature
               (anthropometric ratio ~1.0), so REACH_SIDE = 0.5 s (or half the box width if the box is wider, e.g.
               an arm already out).
  upward       standing reach is about 1.33 x stature, so REACH_UP = 0.33 s above the top of the box (generous when
               the arms are already raised and inside the box).
  downward     the box bottom is the feet; a ball meets the body at the latest there.
  ball         the ball's own radius is added on every side: a ball is about 0.21 m wide against an adult player of
               about 1.9 m, BALL_SIZE = 0.11 s (radius 0.055 s).
  time         the box of the frame before, at and after the contact frame (the contact can fall between frames and
               the body moves); the ball is in reach when it is inside the envelope in any of them.
The envelope over-includes on purpose: every other player inside it must be ruled out from the frames.
Nothing here knows any answer.
"""
import json
from pathlib import Path

import numpy as np

REACH_SIDE = 0.5        # half the arm span / stature (arm span ~ stature)
REACH_UP = 0.33         # standing overhead reach ~ 1.33 x stature
BALL_SIZE = 0.11        # ball diameter / stature (0.21 m / ~1.9 m)
REACH_WINDOW_S = 1.0    # seconds either side over which the player's standing size is taken
SIZE_PERCENTILE = 90
FRAME_SLACK = 1         # frames either side of a contact frame


def load(root, video, prompt='person'):
    """(boxes, info): boxes {video frame: {track_id: [x0, y0, x1, y1]}} for objects of `prompt` with a non-empty
    mask; info: prompts, frame count, mapping notes."""
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('status') != 'complete':
        raise ValueError('That SAM3 result is not complete; wait with sam3_status')
    prompts = manifest.get('prompts') or [manifest.get('prompt')]
    if prompt not in prompts:
        raise ValueError(f'That SAM3 result has prompts {prompts}; run sam3_submit with prompts ["{prompt}"] '
                         '(or pass the prompt that names the players)')
    W, H = video['width'], video['height']
    elapsed = np.asarray(video['elapsed'], float)
    boxes = {}
    for i in range(int(manifest['frame_count'])):
        path = root / 'frames' / f'{i:06d}.json'
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        f = int(np.argmin(np.abs(elapsed - float(record['seconds']))))
        for obj in record.get('objects', []):
            if obj.get('prompt') != prompt or not obj.get('mask_area_pixels'):
                continue
            x, y, w, h = obj['box_xywh_normalized']
            if w <= 0 or h <= 0:
                continue
            boxes.setdefault(f, {})[str(obj['track_id'])] = [round(x * W, 1), round(y * H, 1),
                                                             round((x + w) * W, 1), round((y + h) * H, 1)]
    return boxes, dict(prompts=prompts, sam3_frames=int(manifest['frame_count']), prompt=prompt,
                       sam3_size=[manifest.get('width'), manifest.get('height')])


def masks_at(root, video, frame, prompt='person'):
    """{track_id: bool mask in source pixels} at a video frame (the SAM3 frame with the nearest timestamp)."""
    import cv2
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    stamps = manifest.get('timestamps_seconds')
    t = video['elapsed'][frame]
    i = int(np.argmin(np.abs(np.asarray(stamps, float) - t))) if stamps else frame
    path = root / 'masks' / f'{i:06d}.npz'
    out = {}
    if not path.is_file():
        return out
    with np.load(path, allow_pickle=False) as data:
        if 'masks' not in data.files:
            return out
        ids = [str(k) for k in data['track_ids']]
        for k, tid in enumerate(ids):
            if not tid.startswith(prompt + ':'):
                continue
            m = data['masks'][k].astype(np.uint8)
            if m.shape != (video['height'], video['width']):
                m = cv2.resize(m, (video['width'], video['height']), interpolation=cv2.INTER_NEAREST)
            out[tid] = m > 0
    return out


def summary(boxes, elapsed, limit=8):
    """Per track: frames present, presence ranges in seconds (first `limit`), median box height and centre."""
    per = {}
    for f in sorted(boxes):
        for tid, b in boxes[f].items():
            per.setdefault(tid, []).append((f, b))
    out = []
    for tid, rows in sorted(per.items(), key=lambda kv: kv[1][0][0]):
        ranges = []
        for f, _ in rows:
            if ranges and f == ranges[-1][1] + 1:
                ranges[-1][1] = f
            else:
                ranges.append([f, f])
        hs = [b[3] - b[1] for _, b in rows]
        cs = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for _, b in rows])
        out.append(dict(track_id=tid, frames=len(rows),
                        seconds=[[round(elapsed[a], 2), round(elapsed[b], 2)] for a, b in ranges[:limit]],
                        ranges_truncated=len(ranges) > limit, median_height_px=round(float(np.median(hs)), 1),
                        median_centre_xy=[round(float(v), 1) for v in np.median(cs, 0)]))
    return out


def present(boxes, track_id, frames):
    return [f for f in frames if track_id in boxes.get(f, {})]


def size(boxes, track_id, frame, fps):
    """The player's stature in the image near `frame` (see the module note)."""
    k = max(1, int(round(REACH_WINDOW_S * fps)))
    sides = [max(b[2] - b[0], b[3] - b[1]) for g in range(frame - k, frame + k + 1)
             for b in [boxes.get(g, {}).get(track_id)] if b]
    own = boxes.get(frame, {}).get(track_id)
    base = max(own[2] - own[0], own[3] - own[1]) if own else 0.0
    return max(base, float(np.percentile(sides, SIZE_PERCENTILE)) if sides else 0.0)


def envelope(box, s):
    """[x0, y0, x1, y1] where this body can meet a ball (centre of the ball inside it)."""
    x0, y0, x1, y1 = box
    r = BALL_SIZE * s / 2
    cx = (x0 + x1) / 2
    half = max((x1 - x0) / 2, REACH_SIDE * s) + r
    return [cx - half, y0 - REACH_UP * s - r, cx + half, y1 + r]


def reach(boxes, track_id, frame, ball, fps):
    """Is the ball within reach of the track at frame-1..frame+1? ball: {frame: (x, y, how)} (a fixed (x, y)
    is used for every frame when ball is a tuple). Returns dict(in_reach, frames_checked, best) where best has the
    frame, the ball point, the envelope and how far outside it the ball is, in units of the player's size."""
    best = None
    checked = []
    for g in range(frame - FRAME_SLACK, frame + FRAME_SLACK + 1):
        b = boxes.get(g, {}).get(track_id)
        p = ball if isinstance(ball, tuple) else ball.get(g) if ball else None
        if not b or not p:
            continue
        s = size(boxes, track_id, g, fps)
        if s <= 0:
            continue
        e = envelope(b, s)
        dx = max(e[0] - p[0], 0.0, p[0] - e[2])
        dy = max(e[1] - p[1], 0.0, p[1] - e[3])
        outside = float(np.hypot(dx, dy)) / s
        checked.append(g)
        row = dict(frame=g, ball_xy=[round(p[0], 1), round(p[1], 1)], box=b, size_px=round(s, 1),
                   envelope=[round(v, 1) for v in e], outside_by_sizes=round(outside, 3))
        if best is None or outside < best['outside_by_sizes']:
            best = row
    return dict(in_reach=bool(best) and best['outside_by_sizes'] == 0.0, frames_checked=checked, best=best)


def in_reach(boxes, frame, ball, fps):
    """Every track with the ball inside its reach envelope at frame-1..frame+1: {track_id: reach result}."""
    tracks = {t for g in range(frame - FRAME_SLACK, frame + FRAME_SLACK + 1) for t in boxes.get(g, {})}
    out = {}
    for t in sorted(tracks):
        r = reach(boxes, t, frame, ball, fps)
        if r['in_reach']:
            out[t] = r
    return out


def label(track_id):
    """The short label drawn on sheets: the number after the prompt (person:7 -> 7)."""
    return track_id.split(':', 1)[1] if ':' in track_id else track_id


def colour(track_id):
    text = label(track_id)
    h = int(text) * 47 if text.isdigit() else sum(ord(c) * 31 ** k for k, c in enumerate(text))
    import colorsys
    r, g, b = colorsys.hsv_to_rgb((h % 360) / 360.0, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


# -- volleyball_contact_v3: people near the ball WITHOUT a track at the contact ------------------------------
# A player's track can break exactly at a contact (two bodies merge at the net, a dive, a fast jump), and some
# players have no track at all. Comparing only the tracks present at the contact frame then credits a tracked
# neighbour. Two checks find such people:
#   fragments  a track absent at frame-1..frame+1 but present within NEAR_WINDOW_S seconds: its box at the contact
#              is predicted from its own boxes - interpolated between the last box before and the first after (a
#              broken track), or held from the nearest box (a track that ends or starts there), the reach envelope
#              then widened by the distance the track's own centre moved per frame (median over its nearest
#              MOTION_FRAMES frames) times the frames to the contact. Listed when the ball is inside that
#              envelope. The widening is measured from the track itself, not tuned.
#   untracked  an image check (OpenCV's HOG people detector, Dalal-Triggs, shipped with OpenCV; CPU) on the region
#              where any body that could reach the ball must stand, upscaled so a player of the measured size
#              fills the detector's window. A detection is kept when its body height lies within the range of the
#              statures of the tracks in that frame (measured), the ball is within ITS reach envelope, and most of
#              its central strip lies outside every track's box. HOG misses players in unusual poses (jumping,
#              diving, overlapping at the net) and can fire on other upright shapes, so it is a hint, not a census:
#              the touch view always shows the reach region around the ball with every track's box drawn, so an
#              uncovered body can be seen there even when no detector fires.
NEAR_WINDOW_S = 0.5     # seconds either side searched for a broken track
MOTION_FRAMES = 3       # frames of a track's own motion used to widen its predicted envelope
HOG_BODY = 96 / 128     # the default HOG window is 64 x 128 px with the body about 96 px tall in it
HOG_UNCOVERED = 0.5     # a detection whose central strip is covered by masks for less than half is untracked


def _centre(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def _shot(frame, breaks):
    """(first, last) frames of the shot holding `frame` (breaks: frames that start a new shot); a box in another
    shot says nothing about where a body is in this one."""
    first = max([0] + [b for b in breaks if b <= frame])
    later = [b for b in breaks if b > frame]
    return first, (min(later) - 1 if later else 10 ** 9)


def predicted_box(boxes, track_id, frame, fps, breaks=()):
    """(box, spread_px, how, frames_away) for a track absent at `frame` but present within NEAR_WINDOW_S in the same
    shot; None otherwise."""
    k = max(1, int(round(NEAR_WINDOW_S * fps)))
    lo, hi = _shot(frame, breaks)
    before = [g for g in range(frame - 1, max(frame - k, lo) - 1, -1) if track_id in boxes.get(g, {})]
    after = [g for g in range(frame + 1, min(frame + k, hi) + 1) if track_id in boxes.get(g, {})]
    if not before and not after:
        return None

    def speed(frames):
        """px per frame of the track's centre over its MOTION_FRAMES + 1 boxes nearest the gap."""
        near = sorted(frames[:MOTION_FRAMES + 1])
        if len(near) < 2:
            return 0.0
        cs = [_centre(boxes[g][track_id]) for g in near]
        path = sum(float(np.hypot(*(b - a))) for a, b in zip(cs, cs[1:]))
        return path / (near[-1] - near[0])
    if before and after:
        a, b = before[0], after[0]
        w = (frame - a) / (b - a)
        ba, bb = np.asarray(boxes[a][track_id], float), np.asarray(boxes[b][track_id], float)
        box = [float(v) for v in (1 - w) * ba + w * bb]
        away = min(frame - a, b - frame)
        spread = max(speed(before), speed(after)) * away
        return box, spread, 'between its boxes at frames %d and %d (track broken)' % (a, b), away
    g = (before or after)[0]
    box = [float(v) for v in boxes[g][track_id]]
    away = abs(frame - g)
    spread = speed(before or after) * away
    return box, spread, ('held from frame %d (track ends there)' % g if before else
                         'held from frame %d (track starts there)' % g), away


def near_absent(boxes, frame, ball, fps, breaks=()):
    """Tracks absent at frame-1..frame+1 whose predicted reach envelope (widened by their own motion) holds the
    ball: {track_id: dict(box, envelope, spread_px, how, frames_away, outside_by_sizes)}. ball: a fixed (x, y, how)
    or {frame: (x, y, how)} (the contact frame's point is used, else the nearest given)."""
    slack = range(frame - FRAME_SLACK, frame + FRAME_SLACK + 1)
    if isinstance(ball, tuple):
        p = ball
    else:
        near = sorted((abs(g - frame), g) for g in (ball or {}) if ball.get(g))
        p = ball[near[0][1]] if near else None
    if not p:
        return {}
    k = max(1, int(round(NEAR_WINDOW_S * fps)))
    lo, hi = _shot(frame, breaks)
    window = range(max(frame - k, lo), min(frame + k, hi) + 1)
    present_now = {t for g in slack for t in boxes.get(g, {})}
    nearby = {t for g in window for t in boxes.get(g, {})} - present_now
    out = {}
    for t in sorted(nearby):
        pred = predicted_box(boxes, t, frame, fps, breaks)
        if pred is None:
            continue
        box, spread, how, away = pred
        known = [g for g in window if t in boxes.get(g, {})]
        s = max(size(boxes, t, g, fps) for g in known)
        e = envelope(box, s)
        e = [e[0] - spread, e[1] - spread, e[2] + spread, e[3] + spread]
        dx = max(e[0] - p[0], 0.0, p[0] - e[2])
        dy = max(e[1] - p[1], 0.0, p[1] - e[3])
        outside = float(np.hypot(dx, dy)) / max(s, 1e-6)
        if outside == 0.0:
            out[t] = dict(box=[round(v, 1) for v in box], envelope=[round(v, 1) for v in e],
                          spread_px=round(spread, 1), how=how, frames_away=away, size_px=round(s, 1))
    return out


def reach_region(boxes, frame, p, fps, frame_size):
    """The image region where a body that can meet a ball at p stands, for players of the size measured near the
    ball (the largest size among tracks whose box centre lies within 1.5 of their own sizes of the ball - beyond
    that their reach cannot hold it - else the median size of the frame's tracks): [x0, y0, x1, y1] clipped to the
    frame, and that size."""
    sizes = {t: size(boxes, t, frame, fps) for t in boxes.get(frame, {})}
    near = [s_ for t, s_ in sizes.items() if s_ > 0 and
            float(np.hypot(*(_centre(boxes[frame][t]) - np.asarray(p[:2], float)))) <= 1.5 * s_]
    s = max(near) if near else (float(np.median(list(sizes.values()))) if sizes else None)
    if not s:
        return None, None
    side = (REACH_SIDE + BALL_SIZE / 2) * s
    x0, x1 = p[0] - side - 0.5 * s, p[0] + side + 0.5 * s
    y0 = p[1] - 1.0 * s - BALL_SIZE * s           # the ball at the feet: the head is a stature above
    y1 = p[1] + (1 + REACH_UP + BALL_SIZE) * s    # the ball at full reach: the feet are 1.33 statures below
    W, H = frame_size
    return [max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)], s


def detect_people(image, region, s):
    """HOG people detections inside region (source pixels) for bodies about s px tall: [[x0, y0, x1, y1, weight]]
    of the BODY (the window's margin removed). Replaced in tests."""
    import cv2
    x0, y0, x1, y1 = [int(round(v)) for v in region]
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []
    crop = image[y0:y1, x0:x1]
    scale = max(1.0, 128 * HOG_BODY / max(s, 1.0))
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if big.shape[0] < 128 or big.shape[1] < 64:
        pad_y, pad_x = max(0, 128 - big.shape[0]), max(0, 64 - big.shape[1])
        big = cv2.copyMakeBorder(big, 0, pad_y, 0, pad_x, cv2.BORDER_REPLICATE)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, weights = hog.detectMultiScale(big, winStride=(8, 8), padding=(8, 8), scale=1.05)
    out = []
    for (x, y, w, h), wt in zip(rects, np.ravel(weights) if len(rects) else []):
        body_h = h * HOG_BODY
        top = y + (h - body_h) / 2
        out.append([x0 + x / scale, y0 + top / scale, x0 + (x + w) / scale, y0 + (top + body_h) / scale, float(wt)])
    return out


def untracked_people(image, boxes, frame, p, fps):
    """Detections of people at frame with the ball p within their reach and no track on them:
    [dict(box, size_px, covered, weight)] (see the module note). Covered = the fraction of the detection's central
    strip inside any track's box at frame-1..frame+1 (boxes, not masks: a mask of a thin body leaves most of a strip
    uncovered although the body is tracked)."""
    if image is None or not p:
        return []
    H, W = image.shape[:2]
    region, s = reach_region(boxes, frame, p, fps, (W, H))
    if region is None:
        return []
    sizes = [size(boxes, t, frame, fps) for t in boxes.get(frame, {})]
    lo, hi = min(sizes), max(sizes)   # a detection must have the size of some tracked body in this frame
    union = np.zeros((H, W), bool)
    for g in range(frame - FRAME_SLACK, frame + FRAME_SLACK + 1):
        for b in boxes.get(g, {}).values():
            union[int(max(0, b[1])):int(min(H, b[3] + 1)), int(max(0, b[0])):int(min(W, b[2] + 1))] = True
    out = []
    for x0, y0, x1, y1, wt in detect_people(image, region, s):
        h = y1 - y0
        if not lo <= h <= hi:
            continue
        e = envelope([x0, y0, x1, y1], h)
        if not (e[0] <= p[0] <= e[2] and e[1] <= p[1] <= e[3]):
            continue
        cx0, cx1 = int(max(0, (3 * x0 + x1) / 4)), int(min(W, (x0 + 3 * x1) / 4 + 1))
        cy0, cy1 = int(max(0, y0)), int(min(H, y1 + 1))
        strip = union[cy0:cy1, cx0:cx1]
        covered = float(strip.mean()) if strip.size else 1.0
        if covered < HOG_UNCOVERED:
            out.append(dict(box=[round(v, 1) for v in (x0, y0, x1, y1)], size_px=round(h, 1),
                            covered=round(covered, 2), weight=round(wt, 2)))
    out.sort(key=lambda d: d['box'][0])
    return out
