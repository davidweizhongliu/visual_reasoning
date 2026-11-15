"""vt support: what touches a thing and WHERE ALONG IT, over a window - wheels, legs, stands, chains, ropes, hooks,
hands, people - so questions about what holds something up (would it tip, fall, stay) rest on a measurement instead
of on what one frame seems to show.

On each sampled frame SAM3 outlines the thing (the instance nearest the previous one; --thing-at picks the first) and
each kind of possible support. A support counts as touching when its outline meets the thing's outline (within 2 px,
the uncertainty of two outlines) or lies in the band just under its lower edge. Its position is given along the
thing's long axis (0% = the end toward the left of the picture, 100% = the other end) and across it (top / middle /
bottom). The share of the thing's lower edge hidden by nearer things is reported too (MoGe-3 depth): where the base is
hidden, what stands under it is not seen on that frame.
Raw evidence: it lists what touches the thing and where; what bears its weight is for you to judge from that.
"""
import numpy as np
from PIL import Image, ImageDraw

from . import media, metric
from .objects import _paint
from .spatial import _masks

MAX_FRAMES = 40
PARTS = ('wheel', 'leg', 'stand', 'chain', 'rope', 'hook', 'hand', 'person')


def _grow(m, n):
    g = m.copy()
    for _ in range(n):
        g = g | np.roll(g, 1, 0) | np.roll(g, -1, 0) | np.roll(g, 1, 1) | np.roll(g, -1, 1)
    return g


def _clusters(vals, gap=20.0):
    """Sorted positions (percent) grouped where neighbours are closer than `gap`; returns [(lo, hi, n)]."""
    out = []
    for v in sorted(vals):
        if out and v - out[-1][1] <= gap:
            out[-1] = (out[-1][0], v, out[-1][2] + 1)
        else:
            out.append((v, v, 1))
    return out


def support(video, thing, start, end, fps=None, thing_at=None, parts=PARTS, threshold=0.4):
    info = media.probe(video)
    start, end = max(0.0, start), min(end, info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    fps = min(fps or 4.0, MAX_FRAMES / (end - start))
    width = min(1280, info['width'])
    scale = info['width'] / width
    pt = tuple(float(v) / scale for v in thing_at.split(',')[:2]) if thing_at else None
    prev, rows, best = None, [], None
    for t, arr in media.frames_at_rate(video, start, end, fps, width=width, info=info):
        img = Image.fromarray(arr)
        found = _masks(img, thing, threshold, top=6)
        if not found:
            continue
        ref = pt or prev
        m, b = (min(found, key=lambda f: abs((f[1][0] + f[1][2]) / 2 - ref[0]) + abs((f[1][1] + f[1][3]) / 2 - ref[1]))
                if ref is not None else found[0])
        pt = None
        prev = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        ys, xs = np.nonzero(m)
        if len(xs) < 30:
            continue
        # long axis of the thing, oriented so that 0% is its end toward the left of the picture
        c = np.array([xs.mean(), ys.mean()])
        w, v = np.linalg.eigh(np.cov(np.vstack([xs, ys])))
        ax = v[:, 1] if v[0, 1] >= 0 else -v[:, 1]
        proj = (np.vstack([xs, ys]).T - c) @ ax
        lo, hi = float(proj.min()), float(proj.max())
        size = max(b[2] - b[0], b[3] - b[1])
        near = _grow(m, 2)
        under = np.zeros_like(m)                           # the band just under the lower edge (5% of its size)
        band = max(3, int(0.05 * size))
        cols = np.nonzero(m.any(axis=0))[0]
        bottoms = m.shape[0] - 1 - np.argmax(m[::-1, :], axis=0)
        for cx in cols:
            under[bottoms[cx] + 1:bottoms[cx] + 1 + band, cx] = True
        touch = {}
        for word in parts:
            for pm, pb in _masks(img, word, 0.35, top=8):
                if float((pm & m).sum()) > 0.8 * float(pm.sum()) and word != 'wheel':
                    continue                               # the thing itself answering to this word
                meets, below = bool((pm & near).any()) and not bool((pm & m).sum() > 0.5 * pm.sum()), bool((pm & under).any())
                if word == 'wheel':
                    meets = bool((pm & near).any())
                if not (meets or below):
                    continue
                py, px = np.nonzero(pm & (near | under)) if (pm & (near | under)).any() else np.nonzero(pm)
                along = float(((np.array([px.mean(), py.mean()]) - c) @ ax - lo) / max(hi - lo, 1e-6) * 100)
                across = (py.mean() - b[1]) / max(b[3] - b[1], 1e-6)
                touch.setdefault(word, []).append((min(100.0, max(0.0, along)),
                                                   'top' if across < 0.33 else 'bottom' if across > 0.67 else 'middle', pb))
        hid = None
        pmap = metric.point_map(img)
        if pmap is not None:
            hid = metric.base_hidden(pmap[0], pmap[1], m)
        rows.append(dict(t=round(t, 2), touch=touch, hidden=hid, box=b))
        n_found = sum(len(v) for v in touch.values())
        if best is None or n_found > best[0]:
            best = (n_found, t, img, m, b, touch)
    if not rows:
        raise SystemExit(f'"{thing}" not found in the window; try other words or --thing-at x,y')
    n = len(rows)
    lines = [f'"{thing}" followed on {n} sampled frames, {rows[0]["t"]}-{rows[-1]["t"]}s. Positions are along its long '
             'axis: 0% = its end toward the left of the picture, 100% = the other end']
    for word in parts:
        fr = [r for r in rows if word in r['touch']]
        if not fr:
            continue
        pos = [a for r in fr for a, _, _ in r['touch'][word]]
        where = [w for r in fr for _, w, _ in r['touch'][word]]
        cl = [c for c in _clusters(pos) if c[2] >= max(1, 0.15 * len(pos))]
        most = max(set(where), key=where.count)
        lines.append(f'{word}: touching or just under it on {len(fr)} of {n} frames (up to '
                     f'{max(len(r["touch"][word]) for r in fr)} at once), at '
                     + ', '.join(f'{lo:.0f}-{hi:.0f}%' if hi - lo >= 5 else f'{(lo + hi) / 2:.0f}%' for lo, hi, _ in cl)
                     + f' of its length, mostly at its {most}')
    missing = [w for w in parts if not any(w in r['touch'] for r in rows)]
    if missing:
        lines.append('not found touching it on any frame: ' + ', '.join(missing))
    hid = [r['hidden'] for r in rows if r['hidden'] is not None]
    if hid:
        k = sum(h > 0.5 for h in hid)
        lines.append(f'its lower edge: more than half hidden by nearer things or the frame edge on {k} of {len(hid)} '
                     f'frames (median {int(100 * float(np.median(hid)))}% hidden) - what stands under it is not seen on '
                     'those frames' + ('; look at the frames where it is not hidden: '
                                       + ', '.join(f"{r['t']}s" for r in rows if r['hidden'] is not None and r['hidden'] <= 0.5)[:120]
                                       if 0 < k < len(hid) else ''))
    images = []
    if best is not None:
        _, t, img, m, b, touch = best
        draw_img = _paint(img, [m], [1], [b])
        d = ImageDraw.Draw(draw_img)
        for word, items in touch.items():
            for along, where, pb in items:
                d.rectangle(pb, outline=(255, 220, 0), width=3)
                from . import observe             # overlay observation format: no measured value in the image
                d.text((pb[0] + 3, pb[1] + 2), word if observe.OVERLAY else f'{word} {along:.0f}%', fill=(255, 220, 0))
        images.append(media.save(draw_img, f'support_{start:.0f}_{end:.0f}.jpg'))
    return dict(command='support', thing=thing, window=[round(start, 2), round(end, 2)], fps=round(fps, 2), images=images,
                note='What touches the thing and where along it (outlines meeting, or in the band just under its lower '
                     'edge). It does not say what bears the weight: supports under both ends keep a thing level; one '
                     'support near the middle leaves the ends free; something only resting on top holds nothing up. '
                     'Small supports can be missed or mis-outlined: check the image and the frames.',
                touching=lines)
