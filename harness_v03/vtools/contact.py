"""vt contact: when two things touch, over time (a hand on a log, a foot on a ball, a box on a shelf).

On each sampled frame SAM3 outlines A and B (following the same instances by position; --a-at / --b-at pick them).
"Outlines meet" = the outlines are within two pixels of each other (each outline is uncertain by about a pixel). Meeting in the picture is not touching in 3D (a hand
can be in front of a log), so at the meeting pixels the output also gives the 3D gap between A's and B's surfaces
(MoGe-3 metric depth) as a number. The result is a timeline of segments with crops of the contact region.
Raw evidence: the model can mis-outline small things (hands, fingers); check the crops.
"""
import numpy as np
from PIL import Image

from . import media, metric
from .spatial import _masks

MAX_FRAMES = 90


def _grow(m, n=1):
    g = m.copy()
    for _ in range(n):
        g = g | np.roll(g, 1, 0) | np.roll(g, -1, 0) | np.roll(g, 1, 1) | np.roll(g, -1, 1)
    return g


def _pick(found, prev_c, point):
    if not found:
        return None
    if point is not None:
        x, y = point
        return min(found, key=lambda f: 0 if f[0][int(min(max(y, 0), f[0].shape[0] - 1)),
                                                 int(min(max(x, 0), f[0].shape[1] - 1))]
                   else float(np.hypot((f[1][0] + f[1][2]) / 2 - x, (f[1][1] + f[1][3]) / 2 - y)))
    if prev_c is not None:
        return min(found, key=lambda f: np.hypot((f[1][0] + f[1][2]) / 2 - prev_c[0], (f[1][1] + f[1][3]) / 2 - prev_c[1]))
    return found[0]


def contact(video, a, b, start, end, fps=None, a_at=None, b_at=None, threshold=0.35, width=1280):
    info = media.probe(video)
    start, end = max(0.0, start), min(end, info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    fps = fps or min(6.0, max(1.0, 60 / (end - start)))
    if (end - start) * fps > MAX_FRAMES:
        raise SystemExit(f'{int((end - start) * fps)} frames; at most {MAX_FRAMES} (narrow the window or lower --fps)')
    scale = info['width'] / min(width, info['width'])
    pa = tuple(float(v) / scale for v in a_at.split(',')[:2]) if a_at else None
    pb = tuple(float(v) / scale for v in b_at.split(',')[:2]) if b_at else None
    rows, crops, ca, cb = [], [], None, None
    for t, arr in media.frames_at_rate(video, start, end, fps, width=min(width, info['width']), info=info):
        img = Image.fromarray(arr)
        fa, fb = _pick(_masks(img, a, threshold), ca, pa), _pick(_masks(img, b, threshold), cb, pb)
        pa = pb = None                                   # the point picks the first frame; then follow by position
        if fa is None or fb is None:
            rows.append(dict(t=round(t, 2), state='not found: ' + ' and '.join(
                d for d, f in ((a, fa), (b, fb)) if f is None)))
            continue
        ma, mb = fa[0], fb[0]
        ca = ((fa[1][0] + fa[1][2]) / 2, (fa[1][1] + fa[1][3]) / 2)
        cb = ((fb[1][0] + fb[1][2]) / 2, (fb[1][1] + fb[1][3]) / 2)
        meet = _grow(ma, 2) & mb      # each outline is uncertain by about a pixel: 1 + 1 px of tolerance
        row = dict(t=round(t, 2))
        if meet.any():
            gap3d = None
            pm = metric.point_map(img)
            if pm is not None:
                pts, valid = pm
                ring_a = _grow(meet, 3) & ma & valid
                ring_b = _grow(meet, 3) & mb & valid
                if ring_a.any() and ring_b.any():
                    gap3d = float(abs(np.median(np.linalg.norm(pts[ring_a], axis=1))
                                      - np.median(np.linalg.norm(pts[ring_b], axis=1))))
            row.update(state='outlines meet', meet_px=int(meet.sum()),
                       gap_3d_m=round(gap3d, 2) if gap3d is not None else None)
            ys, xs = np.nonzero(meet)
            cx, cy = float(xs.mean()), float(ys.mean())
        else:
            # pixel gap between the outlines (distance transform-free: grow A until it meets B, capped)
            g, n = ma.copy(), 0
            while not (g & mb).any() and n < 60:
                g, n = _grow(g, 2), n + 2
            row.update(state='apart', gap_px=round(n * scale) if n < 60 else f'>{round(60 * scale)}')
            cx, cy = (ca[0] + cb[0]) / 2, (ca[1] + cb[1]) / 2
        rows.append(row)
        half = max(40, int(0.12 * img.width))
        c = img.crop((int(max(0, cx - half)), int(max(0, cy - half)), int(min(img.width, cx + half)),
                      int(min(img.height, cy + half))))
        crops.append((round(t, 2), c.resize((240, max(1, int(240 * c.height / max(1, c.width)))))))
    # segments: consecutive frames with the same state
    segs = []
    for r in rows:
        st = r['state']
        if segs and segs[-1]['state'] == st:
            segs[-1]['end'] = r['t']
            segs[-1]['n'] += 1
            for k in ('gap_3d_m', 'gap_px'):
                if r.get(k) is not None:
                    segs[-1].setdefault(k, []).append(r[k])
        else:
            segs.append(dict(state=st, start=r['t'], end=r['t'], n=1,
                             **{k: [r[k]] for k in ('gap_3d_m', 'gap_px') if r.get(k) is not None}))
    lines = []
    for s in segs:
        line = f"{s['start']}-{s['end']}s ({s['n']} frames): {s['state']}"
        g3 = [v for v in s.get('gap_3d_m', []) if isinstance(v, (int, float))]
        if g3:
            line += f"; surfaces {np.median(g3):.2f} m apart in depth at the meeting point (median)"
        gp = s.get('gap_px', [])
        if gp:
            line += f"; gap in the picture {gp[0]}" + (f"-{gp[-1]}" if len(gp) > 1 else '') + ' px'
        lines.append(line)
    sel = crops[::max(1, len(crops) // 18)][:18]
    img = media.save(media.sheet([c for _, c in sel], [f'{t}s' for t, _ in sel], 6,
                                 f'contact region: "{a}" and "{b}"', None), f'contact_{start:.0f}_{end:.0f}.jpg')
    touching = sum(1 for r in rows if r['state'] == 'outlines meet')
    return dict(command='contact', a=a, b=b, window=[round(start, 2), round(end, 2)], fps=round(fps, 2), images=[img],
                note='"outlines meet" is contact in the picture; the depth gap says whether the surfaces are also at '
                     'the same distance (a thing in front of another also meets it in the picture). Small things '
                     '(hands) can be mis-outlined: check the crops. Brief contacts need a dense window (--fps 10).',
                summary=f'outlines meet in {touching} of {len(rows)} sampled frames',
                timeline=lines[:40])
