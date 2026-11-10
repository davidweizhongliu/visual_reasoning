"""Looking commands: frames from a window, a paged sweep of the whole clip, and an enlarged fixed box over a span."""
import math

from PIL import Image

from . import media

PAGE = 24          # frames per sheet


def _pages(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def frames(video, start, end, fps=None, n=None, roi=None, tile=None, cols=6):
    info = media.probe(video)
    end = min(end if end is not None else info['duration'], info['duration'])
    start = max(0.0, start)
    if end <= start:
        raise SystemExit('end must be after start')
    span = end - start
    if fps is None:
        fps = (n or PAGE) / span if span > 0 else 1.0
    fps = min(fps, info['fps'] or fps)
    total = int(span * fps) + 1
    if total > 120:
        raise SystemExit(f'{total} frames requested; at most 120 per call (lower --fps or narrow the window)')
    box = media.parse_box(roi, info) if roi else None
    tiles, labels = [], []
    for t, arr in media.frames_at_rate(video, start, end, fps, info=info):
        img = Image.fromarray(arr)
        if box:
            img = img.crop(tuple(int(v) for v in box[:4]))
        tiles.append(img)
        labels.append(f'{t:.2f}s')
    tw = tile or (min(480, max(160, int(2400 / cols))) if not box else min(480, max(200, int(2400 / cols))))
    paths = []
    for k, page in enumerate(_pages(list(zip(tiles, labels)), PAGE)):
        title = (f'{start:.2f}-{end:.2f}s at {fps:.2f} fps' + (f', crop {[int(v) for v in box[:4]]}' if box else '')
                 + (f' (page {k + 1})' if len(tiles) > PAGE else ''))
        paths.append(media.save(media.sheet([p[0] for p in page], [p[1] for p in page], cols, title, tw),
                                f'frames_{start:.0f}_{end:.0f}.jpg'))
    return dict(command='frames', window=[round(start, 2), round(end, 2)], fps=round(fps, 3), frames=len(tiles),
                crop=[int(v) for v in box[:4]] if box else None, images=paths,
                source=dict(width=info['width'], height=info['height'], fps=info['fps']))


def sweep(video, every=None, tile=360, cols=6):
    """The whole clip at legible size, in time order, one tile every `every` seconds (default: ~96 tiles total)."""
    info = media.probe(video)
    dur = info['duration']
    every = every or max(0.5, dur / 96)
    fps = 1.0 / every
    tiles, labels = [], []
    for t, arr in media.frames_at_rate(video, 0.0, dur, fps, width=max(tile * 2, 640), info=info):
        tiles.append(Image.fromarray(arr))
        labels.append(f'{t:.1f}s')
    if len(tiles) > 400:
        raise SystemExit(f'{len(tiles)} tiles; use a larger --every (at most 400 tiles)')
    paths = []
    pages = _pages(list(zip(tiles, labels)), PAGE)
    for k, page in enumerate(pages):
        title = f'sweep: one frame every {every:.1f}s, page {k + 1}/{len(pages)}'
        paths.append(media.save(media.sheet([p[0] for p in page], [p[1] for p in page], cols, title, tile),
                                f'sweep_p{k + 1:02d}.jpg'))
    return dict(command='sweep', duration=round(dur, 2), every_s=round(every, 2), tiles=len(tiles), images=paths,
                note='Overview only: events shorter than the spacing can fall between tiles; use vt frames or '
                     'vt timeline on a window to look closely.')


def zoom(video, box, start, end, fps=4.0, tile=360, cols=6):
    """The same image box over a span, enlarged (no tracking: widen the box if the thing moves out of it)."""
    info = media.probe(video)
    x0, y0, x1, y1, label = media.parse_box(box, info)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise SystemExit('Box must be at least 8x8 px')
    end = min(end, info['duration'])
    total = int((end - start) * fps) + 1
    if total > 72:
        raise SystemExit(f'{total} frames; at most 72 per call (lower --fps or narrow the window)')
    tiles, labels = [], []
    for t, arr in media.frames_at_rate(video, start, end, fps, info=info):
        crop = Image.fromarray(arr).crop((int(x0), int(y0), int(x1), int(y1)))
        s = tile / max(crop.width, crop.height)
        tiles.append(crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS))
        labels.append(f'{t:.2f}s x{s:.1f}')
    paths = [media.save(media.sheet([p[0] for p in page], [p[1] for p in page], cols,
                                    f'zoom {label or ""} box {[int(x0), int(y0), int(x1), int(y1)]} {start:.2f}-{end:.2f}s',
                                    None), f'zoom_{start:.0f}_{end:.0f}.jpg')
             for page in _pages(list(zip(tiles, labels)), PAGE)]
    return dict(command='zoom', box=[int(x0), int(y0), int(x1), int(y1)], window=[round(start, 2), round(end, 2)],
                frames=len(tiles), images=paths)


def zoom_follow(video, thing, start, end, fps=4.0, tile=480, cols=5, margin=0.25, threshold=0.4):
    """Enlarged crops that FOLLOW a thing: SAM3 finds it on every frame (the instance nearest the previous one) and
    the crop is centred on it, with margin x its size on each side so what it touches (a rim, a board, a ball) is in
    view. When it is not found on a frame the previous crop is kept and the frame is marked."""
    from .spatial import _masks
    info = media.probe(video)
    end = min(end, info['duration'])
    total = int((end - start) * fps) + 1
    if total > 72:
        raise SystemExit(f'{total} frames; at most 72 per call (lower --fps or narrow the window)')
    tiles, labels, prev, crop_box, missing = [], [], None, None, 0
    for t, arr in media.frames_at_rate(video, start, end, fps, info=info):
        img = Image.fromarray(arr)
        found = _masks(img, thing, threshold, top=6)
        if found:
            if prev is None:
                b = found[0][1]
            else:
                b = min((f[1] for f in found), key=lambda q: abs((q[0] + q[2]) / 2 - prev[0]) + abs((q[1] + q[3]) / 2 - prev[1]))
            prev = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            side = max(b[2] - b[0], b[3] - b[1]) * (1 + 2 * margin)
            crop_box = (max(0, prev[0] - side / 2), max(0, prev[1] - side / 2),
                        min(img.width, prev[0] + side / 2), min(img.height, prev[1] + side / 2))
            tag = ''
        else:
            missing += 1
            tag = ' (not found: previous crop)'
        if crop_box is None:
            continue
        crop = img.crop(tuple(int(v) for v in crop_box))
        sc = tile / max(crop.width, crop.height, 1)
        tiles.append(crop.resize((max(1, int(crop.width * sc)), max(1, int(crop.height * sc))), Image.LANCZOS))
        labels.append(f'{t:.2f}s x{sc:.1f}{tag}')
    if not tiles:
        raise SystemExit(f'"{thing}" not found in the window; describe it by appearance or use --box')
    paths = [media.save(media.sheet([p[0] for p in page], [p[1] for p in page], cols,
                                    f'zoom following "{thing}" {start:.2f}-{end:.2f}s', None),
                        f'zoomf_{start:.0f}_{end:.0f}.jpg') for page in _pages(list(zip(tiles, labels)), PAGE)]
    return dict(command='zoom', follow=thing, window=[round(start, 2), round(end, 2)], frames=len(tiles),
                not_found_on=missing, images=paths,
                note='The crop moves with the thing (camera pans and its own motion), so it stays in view.')
