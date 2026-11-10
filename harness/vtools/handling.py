"""vt handling: when people's hands are on a thing, over a whole window - so the moments someone works on, holds,
turns or places it are listed even when the question only names a later moment.

On each sampled frame SAM3 outlines the thing and the people; ViTPose (usyd-community/vitpose-base-simple) gives each
person's wrists, extended toward the fingers along the forearm (as in vt body). A hand counts as on the thing when the
hand centre is inside its outline or within half a hand length of it (a hand is about 1/10 of a person's height:
standard body proportions, not tuned to a clip). Consecutive sampled frames with a hand on the thing form a segment;
each segment gets close-ups of the hands at its start, middle and end.
Raw evidence: it says where hands are, not what they do - open the close-ups and look densely (vt body, vt frames
--fps 10) at the segments.
"""
import numpy as np
from PIL import Image

from . import media
from .body import _part_centres, _pose_all, MIN_SCORE
from .spatial import _masks

MAX_FRAMES = 1200
HAND = 0.1             # hand length as a fraction of standing height (body proportions)


def _closeups(video, info, a, b, who, threshold, name):
    """Every frame at 15 a second over [a, b]: a crop that follows the hands (pose wrists extended to the fingers),
    wide enough to show what they hold. When no hand is found on a frame the previous crop is kept."""
    fps = min(15.0, 70.0 / max(b - a, 0.1))
    tiles, labels, box, found = [], [], None, 0
    for t, arr in media.frames_at_rate(video, a, b, fps, info=info):
        img = Image.fromarray(arr)
        hands, tol = [], 0.0
        for _, pb in _masks(img, who, threshold, top=4):
            try:
                c = _part_centres(_pose_all(img, pb), pb)
            except Exception:
                continue
            hs = [c[k] for k in ('left hand', 'right hand') if c.get(k) is not None]
            if hs:
                hands, tol = hs, HAND * max(8.0, pb[3] - pb[1])
                break
        if hands:
            found += 1
            xs, ys = [h[0] for h in hands], [h[1] for h in hands]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 2.0 * tol     # the hands plus two hand lengths around
            box = (max(0, cx - half), max(0, cy - half), min(img.width, cx + half), min(img.height, cy + half))
        if box is None:
            continue
        crop = img.crop(tuple(int(v) for v in box))
        sc = 240 / max(crop.width, crop.height, 1)
        tiles.append(crop.resize((max(1, int(crop.width * sc)), max(1, int(crop.height * sc))), Image.LANCZOS))
        labels.append(f'{t:.2f}s' + ('' if hands else ' (prev crop)'))
    if not tiles:
        return None, 0
    return media.save(media.sheet(tiles, labels, 10, f'hands close up, every frame {a:.1f}-{b:.1f}s ({fps:.0f}/s)', None),
                      name), found


def handling(video, thing, start, end, fps=2.0, who='person', threshold=0.4, closeups=False):
    from scipy import ndimage
    info = media.probe(video)
    start, end = max(0.0, start), min(end, info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    if (end - start) * fps > MAX_FRAMES:
        raise SystemExit(f'{int((end - start) * fps)} frames; at most {MAX_FRAMES} (narrow the window or lower --fps)')
    rows, frames = [], []
    for t, arr in media.frames_at_rate(video, start, end, fps, info=info):
        img = Image.fromarray(arr)
        things = _masks(img, thing, threshold, top=6)
        hands_on = []
        if things:
            union = np.zeros(things[0][0].shape, bool)
            for m, _ in things:
                union |= m
            dist = ndimage.distance_transform_edt(~union)       # pixels to the nearest part of the thing
            for _, pb in _masks(img, who, threshold, top=6):
                try:
                    c = _part_centres(_pose_all(img, pb), pb)
                except Exception:
                    continue
                tol = 0.5 * HAND * max(8.0, pb[3] - pb[1])
                for side in ('left hand', 'right hand'):
                    h = c.get(side)
                    if h is None:
                        continue
                    x, y = int(min(max(h[0], 0), union.shape[1] - 1)), int(min(max(h[1], 0), union.shape[0] - 1))
                    if dist[y, x] <= tol:
                        hands_on.append((side, h, tol))
        rows.append((round(t, 2), len(things), hands_on))
        frames.append(arr)
    if not rows:
        raise SystemExit('No frames in the window')
    # segments of frames with a hand on the thing (one missed sample inside a segment is bridged)
    on = [bool(r[2]) for r in rows]
    segs, i = [], 0
    while i < len(rows):
        if not on[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(rows) and (on[j + 1] or (j + 2 < len(rows) and on[j + 2])):
            j += 1
        segs.append((i, j))
        i = j + 1
    tiles, labels, lines = [], [], []
    for a, b in segs:
        n_hands = max(len(rows[k][2]) for k in range(a, b + 1) if rows[k][2])
        dur = rows[b][0] - rows[a][0] + 1.0 / fps
        lines.append(f'{rows[a][0]}-{rows[b][0]}s ({dur:.1f} s): hands on "{thing}" '
                     f'({"both hands" if n_hands >= 2 else "one hand"} at most, on {sum(on[a:b + 1])} of {b - a + 1} samples)')
        if len(tiles) >= 36:
            continue
        for k in sorted({a, (a + b) // 2, b}):
            if not rows[k][2]:
                continue
            xs = [h[1][0] for h in rows[k][2]]
            ys = [h[1][1] for h in rows[k][2]]
            r = 2.5 * max(h[2] for h in rows[k][2])
            img = Image.fromarray(frames[k])
            crop = img.crop((int(max(0, min(xs) - r)), int(max(0, min(ys) - r)), int(min(img.width, max(xs) + r)),
                             int(min(img.height, max(ys) + r))))
            s = 200 / max(crop.width, crop.height, 1)
            tiles.append(crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS))
            labels.append(f'{rows[k][0]}s')
    images = []
    if tiles:
        images.append(media.save(media.sheet(tiles, labels, 6, f'hands on "{thing}": start / middle / end of each '
                                             'segment', None), f'handling_{start:.0f}_{end:.0f}.jpg'))
    close = []
    if closeups and segs:
        # each hands-on segment again at 15 frames a second, from 1.5 s before to 1.5 s after (what the hands do -
        # turning, gripping, placing - shows only at full rate and close up); overlapping windows are merged
        wins = []
        for a, b in segs:
            w0, w1 = max(start, rows[a][0] - 1.5), min(end, rows[b][0] + 1.5)
            if wins and w0 <= wins[-1][1]:
                wins[-1][1] = max(wins[-1][1], w1)
            else:
                wins.append([w0, w1])
        for w0, w1 in wins[:12]:
            for c0 in np.arange(w0, w1, 4.5):
                c1 = min(w1, c0 + 4.5)
                path, nf = _closeups(video, info, float(c0), float(c1), who, threshold, f'handsclose_{c0:.0f}_{c1:.0f}.jpg')
                if path:
                    close.append(f'{c0:.1f}-{c1:.1f}s: {path}')
    seen = sum(1 for r in rows if r[1])
    return dict(command='handling', thing=thing, window=[round(start, 2), round(end, 2)], sampled_fps=fps,
                images=images,
                note='Hand on the thing = the hand (wrist extended toward the fingers) inside its outline or within '
                     'half a hand length. It says where hands are, not what they do: look at each segment densely '
                     '(vt body "<who>" --start --end, vt frames --fps 10) - working on, turning, holding, placing. '
                     f'"{thing}" was found on {seen} of {len(rows)} sampled frames.',
                hands_on_segments_in_time_order=lines or ['none found'],
                **({'hands_close_up_every_frame': close} if close else {}))
