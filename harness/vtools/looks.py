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
