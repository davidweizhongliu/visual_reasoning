"""vt origins / vt passes: every instance of a described thing followed over a long stretch (SAM3 detection on sampled
frames, linked frame to frame by position; camera pans are removed before linking).

  origins: where each instance first appears - already there at the start, entering from an edge of the frame, or
           appearing inside the frame (e.g. carried in, uncovered) - and what it was touching then (--with "person").
  passes:  who/what enters a region (a door, a line, a zone) and when, and which instances are heading toward it at
           the end of the window.
Raw evidence: times, positions, crops at first appearance. Links can break when things cross or leave view.
"""
import numpy as np
from PIL import Image

from . import media
from .read import _merge, _sam_boxes
from .timeline import _change

MAX_FRAMES = 160


def _frames(video, start, end, fps, info):
    return list(media.frames_at_rate(video, start, end, fps, info=info))


FIXED_FPS = 2.0         # one rate for every clip: evidence equally dense whatever the length (longer clips take longer)


def follow(video, text, start, end, fps=None, threshold=0.4, cap=True):
    """Tracks: [{'id', 'obs': [(t, box, frame_index)]}], plus the sampled frames and their times."""
    info = media.probe(video)
    start, end = max(0.0, start), min(end, info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    fps = fps or FIXED_FPS
    if cap and (end - start) * fps > MAX_FRAMES:
        raise SystemExit(f'{int((end - start) * fps)} frames at {fps} fps; at most {MAX_FRAMES} per call (narrow the window '
                         'or lower --fps)')
    frames = _frames(video, start, end, fps, info)
    W, H = info['width'], info['height']
    tracks, prev_grey, shift = [], None, np.zeros(2)
    for fi, (t, arr) in enumerate(frames):
        img = Image.fromarray(arr)
        grey = np.asarray(img.convert('L').resize((192, max(2, round(192 * H / W)))), np.float32)
        if prev_grey is not None:
            _, (dy, dx) = _change(prev_grey, grey)
            shift = np.array([dx, dy]) * (W / 192)          # content shift this step (source px)
        prev_grey = grey
        boxes = _merge(_sam_boxes(img, text, threshold))
        used = set()
        for b in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            size = max(b[2] - b[0], b[3] - b[1])
            best, bd = None, None
            for tr in tracks:
                if tr['id'] in used or fi - tr['obs'][-1][2] > max(3, int(fps * 1.5)):
                    continue
                pb = tr['obs'][-1][1]
                px, py = (pb[0] + pb[2]) / 2 + shift[0], (pb[1] + pb[3]) / 2 + shift[1]
                d = abs(px - cx) + abs(py - cy)
                if d < 1.0 * size + 0.05 * W and (bd is None or d < bd):
                    best, bd = tr, d
            if best is None:
                best = dict(id=len(tracks) + 1, obs=[])
                tracks.append(best)
            best['obs'].append((round(t, 2), [round(v) for v in b], fi))
            used.add(best['id'])
    return tracks, frames, info


def _where(box, W, H, margin=0.04):
    x0, y0, x1, y1 = box
    edges = [n for n, hit in (('left', x0 <= margin * W), ('right', x1 >= (1 - margin) * W),
                              ('top', y0 <= margin * H), ('bottom', y1 >= (1 - margin) * H)) if hit]
    return edges


def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / max(1.0, (a[2] - a[0]) * (a[3] - a[1]))


def _crop(arr, box, size=200, pad=0.6):
    img = Image.fromarray(arr)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    c = img.crop((int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h)), int(min(img.width, x1 + pad * w)),
                  int(min(img.height, y1 + pad * h))))
    s = size / max(c.width, c.height, 1)
    return c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.LANCZOS)


def origins(video, text, start, end, fps=None, with_text=None, threshold=0.4, cap=True):
    tracks, frames, info = follow(video, text, start, end, fps, threshold, cap)
    W, H = info['width'], info['height']
    tracks = [tr for tr in tracks if len(tr['obs']) >= 2] or tracks
    rows, tiles, labels, again = [], [], [], {}
    ordered = sorted(tracks, key=lambda tr: tr['obs'][0][0])
    held = {}
    if with_text:
        cache = {}
        for tr in ordered:
            t0, b0, fi0 = tr['obs'][0]
            if fi0 not in cache:
                cache[fi0] = _merge(_sam_boxes(Image.fromarray(frames[fi0][1]), with_text, threshold))
            held[tr['id']] = sum(_overlap(b0, o) > 0.3 for o in cache[fi0])
    for tr in ordered:
        t0, b0, fi0 = tr['obs'][0]
        if fi0 > 0 and not held.get(tr['id']):   # reappearing right where another was just seen: probably the same
            c0 = ((b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2)
            size = max(b0[2] - b0[0], b0[3] - b0[1], 8)
            prior = [o for o in ordered if o is not tr and o['obs'][0][0] < t0 and any(
                abs((b[0] + b[2]) / 2 - c0[0]) + abs((b[1] + b[3]) / 2 - c0[1]) < 2 * size + 6 and 0 < t0 - t <= 1.0
                for t, b, _ in o['obs'])]
            if prior:
                again.setdefault(f'#{prior[0]["id"]}', []).append(f'#{tr["id"]}@{t0}s')
                continue
        if fi0 == 0:
            how = 'already in view at the start of the window'
        else:
            edges = _where(b0, W, H)
            how = (f'first seen at the {"/".join(edges)} edge of the frame (entering view)' if edges
                   else 'first seen inside the frame (it appeared there: carried in, uncovered, or missed before)')
        t1, b1, fi1 = tr['obs'][-1]
        if fi1 == len(frames) - 1:
            gone = 'still in view at the end of the window'
        else:
            e1 = _where(b1, W, H)
            gone = (f'last seen at {t1}s at the {"/".join(e1)} edge (leaving view)' if e1 else
                    f'last seen at {t1}s inside the frame at {b1} (went behind something, through a door or '
                    'opening, or was missed)')
        row = dict(id=f'#{tr["id"]}', first_seen_s=t0, first_box=b0, how=how, last_seen_s=t1, last_box=b1, gone=gone,
                   frames_seen=len(tr['obs']))
        if with_text:
            n = held.get(tr['id'], 0)
            row['touching_' + with_text.replace(' ', '_')] = (f'yes: inside or overlapping {n} "{with_text}" box(es) '
                                                              'when first seen' if n else 'no')
        rows.append(row)
        if len(rows) > 12:
            continue
        tiles.append(_crop(frames[fi0][1], b0))
        labels.append(f'#{tr["id"]} first {t0}s')
        if fi0 > 0:
            tiles.append(_crop(frames[fi0 - 1][1], b0))
            labels.append(f'#{tr["id"]} same place {frames[fi0 - 1][0]:.2f}s')
    img = media.save(media.sheet(tiles, labels, 6, f'"{text}": each instance at its first appearance (and the same '
                                 'place one sample earlier)', None), f'origins_{start:.0f}_{end:.0f}.jpg')
    exits = sorted((r for r in rows if not r['gone'].startswith('still')), key=lambda r: r['last_seen_s'])
    return dict(command='origins', text=text, window=[round(start, 2), round(end, 2)],
                instances_leaving_view_in_time_order=[f"{r['id']}: {r['gone']}" for r in exits][:15] or ['none'],
                sampled_fps=round(len(frames) / max(end - start, 1e-6), 2), images=[img],
                note='Instances are linked by position between sampled frames: one thing can appear as two if it is '
                     'hidden for a while or moves fast. Check the crops.',
                reappeared_where_another_was_seen=[f'near {k}: {", ".join(v[:8])}' + (' ...' if len(v) > 8 else '')
                                                   for k, v in again.items()][:10] or ['none'],
                new_instances_by_first_appearance=sorted(rows, key=lambda r: (r['how'].startswith('already'),
                                                                                not any(str(v).startswith('yes') for v in r.values()),
                                                                                r['first_seen_s']))[:15])


def passes(video, text, region, start, end, fps=None, threshold=0.4):
    tracks, frames, info = follow(video, text, start, end, fps, threshold)
    rx0, ry0, rx1, ry1, label = media.parse_box(region, info)
    rc = np.array([(rx0 + rx1) / 2, (ry0 + ry1) / 2])
    inside = lambda b: rx0 <= (b[0] + b[2]) / 2 <= rx1 and ry0 <= b[3] <= ry1 + 0.1 * (ry1 - ry0)
    events, approaching = [], []
    for tr in tracks:
        ins = [(t, inside(b)) for t, b, _ in tr['obs']]
        for (ta, a), (tb, b) in zip(ins, ins[1:]):
            if b and not a:
                events.append((tb, f'#{tr["id"]} enters the region at {tb}s'))
            if a and not b:
                events.append((tb, f'#{tr["id"]} leaves the region at {tb}s'))
        if ins and ins[0][1]:
            events.append((ins[0][0], f'#{tr["id"]} is in the region when first seen ({ins[0][0]}s)'))
        if len(tr['obs']) >= 3 and not ins[-1][1] and tr['obs'][-1][0] >= end - 2.0:
            d = [float(np.hypot(*(np.array([(b[0] + b[2]) / 2, b[3]]) - rc))) for _, b, _ in tr['obs'][-6:]]
            if d[-1] < d[0] * 0.85:
                approaching.append(f'#{tr["id"]}: {d[0]:.0f} px -> {d[-1]:.0f} px from the region over the last '
                                   f'{tr["obs"][-1][0] - tr["obs"][-6:][0][0]:.1f}s (heading toward it)')
    fi = len(frames) - 1
    last = Image.fromarray(frames[fi][1])
    from PIL import ImageDraw
    d = ImageDraw.Draw(last)
    d.rectangle([rx0, ry0, rx1, ry1], outline=(255, 220, 0), width=4)
    for tr in tracks:
        if tr['obs'][-1][2] == fi:
            b = tr['obs'][-1][1]
            d.rectangle(b, outline=(80, 200, 255), width=3)
            d.text((b[0] + 3, b[1] + 3), f'#{tr["id"]}', fill=(80, 200, 255))
    img = media.save(last, f'passes_{start:.0f}_{end:.0f}.jpg')
    return dict(command='passes', text=text, region=[round(v) for v in (rx0, ry0, rx1, ry1)], images=[img],
                window=[round(start, 2), round(end, 2)],
                note='Inside = the bottom-centre of the box (feet, base) is within the region. Links between sampled '
                     'frames can break when things cross or leave view; the last-frame image shows the numbers.',
                region_events_in_time_order=[e for _, e in sorted(events)][:40],
                heading_toward_the_region_at_the_end=approaching or ['none measured'])
