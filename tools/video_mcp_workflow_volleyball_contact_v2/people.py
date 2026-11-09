"""Person tracks from a SAM3 result, and who can reach the ball (volleyball_contact_v2, contact_ledger).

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
