"""vt motion: HOW one followed thing moves over a few seconds, stated as measurements - because a strip of frames shows
poses, and a pose is not a motion (a crouch in every frame can be a crawl or a series of leaps).

The thing is outlined on every sampled frame (SAM3, up to 15 a second, the instance nearest the previous one; --who-at
picks the first). Camera motion between frames is removed (whole-frame shift). From the outline:
  travel   - how far it moves per frame, in its own body lengths; whether it advances in separate bursts with rests
             between or continuously (a burst = frames moving well above that thing's own typical step: 3x the robust
             spread of its step sizes, so there is no fixed speed threshold);
  shape    - its long axis (length and tilt) on each frame against its own median: stretching out, folding up;
  height   - its centre going up and coming back down against the scene (a jump or a drop).
Raw evidence: it describes the movement, it does not say what the movement means. Crops of each burst (before, at the
peak, after) are saved to check.
"""
import sys

import numpy as np
from PIL import Image

from . import media
from .spatial import _masks
from .timeline import _change

MAX_FRAMES = 72


def _axis(mask):
    """Long-axis length (px), short-axis length (px) and tilt (degrees, 0 = horizontal) of a mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    c = np.cov(np.vstack([xs, ys]))
    w, v = np.linalg.eigh(c)
    long_v = v[:, 1]
    tilt = float(np.degrees(np.arctan2(-long_v[1], long_v[0])))
    tilt = (tilt + 90) % 180 - 90
    return 4 * float(np.sqrt(max(w[1], 1e-6))), 4 * float(np.sqrt(max(w[0], 1e-6))), tilt


def _runs(flag, bridge=1):
    """Index ranges where flag is true; gaps of up to `bridge` false samples inside a run are bridged."""
    out, i, n = [], 0, len(flag)
    while i < n:
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (flag[j + 1] or (bridge and j + 2 < n and flag[j + 2])):
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def motion(video, who, start, end, fps=None, who_at=None, threshold=0.4):
    info = media.probe(video)
    start, end = max(0.0, start), min(end, info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    fps = min(fps or 15.0, info.get('fps') or 15.0, MAX_FRAMES / (end - start))
    W, H = info['width'], info['height']
    width = min(1280, W)
    scale = W / width
    pt = tuple(float(v) / scale for v in who_at.split(',')[:2]) if who_at else None
    rows, crops, prev, prev_grey, cam = [], [], None, None, np.zeros(2)
    missing = 0
    for t, arr in media.frames_at_rate(video, start, end, fps, width=width, info=info):
        img = Image.fromarray(arr)
        grey = np.asarray(img.convert('L').resize((192, max(2, round(192 * H / W)))), np.float32)
        if prev_grey is not None:
            _, (dy, dx) = _change(prev_grey, grey)
            cam = cam + np.array([dx, dy]) * (img.width / 192)        # accumulated camera shift (px)
        prev_grey = grey
        found = _masks(img, who, threshold, top=6)
        if not found:
            missing += 1
            continue
        ref = pt or prev
        if ref is not None:
            m, b = min(found, key=lambda f: abs((f[1][0] + f[1][2]) / 2 - ref[0]) + abs((f[1][1] + f[1][3]) / 2 - ref[1]))
        else:
            m, b = found[0]
        pt = None
        ax = _axis(m)
        if ax is None:
            missing += 1
            continue
        ys, xs = np.nonzero(m)
        cx, cy = float(xs.mean()), float(ys.mean())
        prev = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        # position in the scene: image position minus the camera's accumulated shift
        rows.append(dict(t=round(t, 2), x=cx - cam[0], y=cy - cam[1], long=ax[0], short=ax[1], tilt=ax[2], box=b))
        pad = 0.5 * max(b[2] - b[0], b[3] - b[1])
        c = img.crop((int(max(0, b[0] - pad)), int(max(0, b[1] - pad)), int(min(img.width, b[2] + pad)),
                      int(min(img.height, b[3] + pad))))
        s = 200 / max(c.width, c.height, 1)
        crops.append(c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.LANCZOS))
    if len(rows) < 6:
        raise SystemExit(f'"{who}" found on only {len(rows)} frames of the window; describe it by appearance, use '
                         '--who-at x,y, or widen the window')
    t = np.array([r['t'] for r in rows])
    x, y = np.array([r['x'] for r in rows]), np.array([r['y'] for r in rows])
    long_ = np.array([r['long'] for r in rows])
    body = float(np.median(long_))                                   # its own typical length: the unit for everything
    dt = np.maximum(np.diff(t), 1e-3)
    step = np.hypot(np.diff(x), np.diff(y)) / body                   # body lengths per sample
    med = float(np.median(step))
    sigma = 1.4826 * float(np.median(np.abs(step - med)))
    # a step also has to be resolvable: one pixel of outline jitter on each of the two frames
    floor = 2.0 / body
    fast = step > max(med + 3 * sigma, floor)
    bursts = _runs(fast)
    lines, tiles, labels = [], [], []
    net = float(np.hypot(x[-1] - x[0], y[-1] - y[0]) / body)
    path = float(step.sum())
    ddx, ddy = x[-1] - x[0], y[-1] - y[0]
    direction = ('right' if ddx > 0 else 'left') if abs(ddx) >= abs(ddy) else ('down' if ddy > 0 else 'up')
    lines.append(f'"{who}" followed on {len(rows)} frames, {t[0]}-{t[-1]}s ({fps:.0f} a second'
                 + (f'; not found on {missing}' if missing else '') + f'); its typical length {body * scale:.0f} px is '
                 'the unit below ("body length")')
    lines.append(f'travel: {net:.1f} body lengths net toward the {direction} of the picture (camera motion removed), '
                 f'{path:.1f} along its path')
    # the largest moves, in body lengths; a move of more than a body length between two frames can also be the
    # outline switching to another instance or the camera estimate slipping, so it is listed, not interpreted
    big = [(float(step[a:b + 1].sum()), a, b) for a, b in bursts]
    big = sorted((m for m in big if m[0] >= 0.5), key=lambda m: m[1])
    if path < 1.0:
        lines.append('it stays in place: less than one body length of movement in the whole window')
    elif big:
        lines.append(f'{len(big)} sudden move{"s" if len(big) != 1 else ""} of half a body length or more, the rest of '
                     f'the time it moves {med:.2f} body lengths per frame or less: '
                     + '; '.join(f'{t[a]}-{t[b + 1]}s ({d:.1f} body lengths)' for d, a, b in big[:8])
                     + ' (a jump of position between two frames can also be the outline switching to someone else: '
                       'check the crops)')
    else:
        lines.append(f'it moves at a fairly steady pace (typical step {med:.2f} body lengths per frame, largest '
                     f'{float(step.max()):.2f}): no sudden moves')
    # shape: stretch against its own median length; tilt of the long axis
    ratio = long_ / body
    r_sigma = 1.4826 * float(np.median(np.abs(ratio - 1.0)))
    r_floor = max(3 * r_sigma, 2.0 / body)
    stretch = _runs(ratio > 1 + r_floor)
    if stretch:
        peaks = [a + int(np.argmax(ratio[a:b + 1])) for a, b in stretch]
        sd = [f'{t[k]}s to {ratio[k]:.1f}x (long axis {rows[k]["tilt"]:+.0f} deg from horizontal)' for k in peaks[:8]]
        gaps = np.diff([t[k] for k in peaks])
        compact = float(np.median([r['short'] / r['long'] for i, r in enumerate(rows) if ratio[i] <= 1 + r_floor]))
        lines.append(f'shape: its body stretches out {len(stretch)} '
                     f'time{"s" if len(stretch) != 1 else ""} and folds back each time: ' + '; '.join(sd)
                     + (f'; {gaps.min():.1f}-{gaps.max():.1f} s apart' if len(gaps) else '')
                     + f'. Between stretches it is compact (width-to-length {compact:.2f}; changes under {r_floor:.2f}x '
                       'are noise)')
    else:
        lines.append(f'shape: its length stays within {r_floor:.2f}x of typical (no stretching out or folding up '
                     'beyond noise)')
    tilts = np.array([r['tilt'] for r in rows])
    lines.append(f'posture: long axis {np.median(tilts):+.0f} deg from horizontal (median; 0 = lying along the ground, '
                 f'+-90 = upright), range {tilts.min():+.0f} to {tilts.max():+.0f}; width-to-length '
                 f'{float(np.median([r["short"] / r["long"] for r in rows])):.2f}')
    # height: the centre rising above the line between the start and end of each burst (a jump) - image up = smaller y
    hops = []
    for d, a, b in big:
        seg = y[a:b + 2]
        base = np.linspace(seg[0], seg[-1], len(seg))
        rise = float(np.max(base - seg) / body)
        if rise > floor:
            hops.append(f'{t[a]}-{t[b + 1]}s: centre rises {rise:.2f} body lengths and comes back down')
    if hops:
        lines.append('height: ' + '; '.join(hops[:8]))
    from . import observe
    overlay = observe.OVERLAY                     # overlay observation format: the same frames, labelled by time only
    for a, b in stretch[:6]:
        k = a + int(np.argmax(ratio[a:b + 1]))
        for idx, tag in ((max(0, a - 2), 'before'), (k, 'stretched'), (min(len(rows) - 1, b + 2), 'after')):
            tiles.append(crops[idx])
            labels.append(f'{rows[idx]["t"]}s' if overlay else f'{rows[idx]["t"]}s {tag}')
    if not tiles:
        for d, a, b in big[:6]:
            for idx, tag in ((max(0, a - 1), 'before'), (min(len(rows) - 1, b + 1), 'after')):
                tiles.append(crops[idx])
                labels.append(f'{rows[idx]["t"]}s' if overlay else f'{rows[idx]["t"]}s {tag} a sudden move')
    if not tiles:
        sel = list(range(0, len(crops), max(1, len(crops) // 12)))[:12]
        tiles, labels = [crops[i] for i in sel], [f'{rows[i]["t"]}s' for i in sel]
    img = media.save(media.sheet(tiles, labels, 6, f'"{who}" {t[0]}-{t[-1]}s: how it moves', None),
                     f'motion_{start:.0f}_{end:.0f}.jpg')
    images = [img]
    if overlay:
        try:
            images.append(observe.motion_path(rows, video, start, width))
        except Exception as e:                    # an overlay is a help; never break the command
            print(f'vt overlay: motion path: {type(e).__name__}: {e}', file=sys.stderr)
    return dict(command='motion', who=who, window=[round(start, 2), round(end, 2)], fps=round(fps, 1), images=images,
                note='Measured from the outline on every sampled frame, camera shift removed; distances are in the '
                     'thing\'s own typical length. It describes the movement, not what it means: a body that stays '
                     'compact and suddenly stretches to full length, again and again, is springing or lunging; a '
                     'steady pace with a constant shape is walking, crawling or rolling. Check the crops.',
                movement=lines)
