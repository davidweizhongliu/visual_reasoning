"""Whole-interval scan as numbered contact sheets: 24 consecutive samples per page.

At 10-12 fps one page covers about two seconds, so a quick action, or a run of them, appears
whole with its build-up and return inside one image, and every frame of the interval falls
on some page. Frame numbers and times are printed on each tile."""
import bisect
import io
import math
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw

TILES = 24
COLUMNS = 6


def dense_scan(inspector, video_path, start_seconds=0, end_seconds=None, fps=12, roi=None, page=0, tile_width=320):
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    end = elapsed[-1] if end_seconds is None else end_seconds
    if not (math.isfinite(start_seconds) and math.isfinite(end) and 0 <= start_seconds < end <= video['duration_seconds']):
        raise ValueError('Expected 0 <= start_seconds < end_seconds <= duration')
    if not 4 <= fps <= 30 or not 160 <= tile_width <= 400 or type(page) is not int or page < 0:
        raise ValueError('fps must be 4..30, tile_width 160..400, page >= 0')
    w, h = video['width'], video['height']
    x0, y0, x1, y1 = roi or [0, 0, w, h]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('roi must be [left, top, right, bottom] inside the encoded frame')
    indices, t = [], start_seconds
    while t <= end + 1e-9:
        k = bisect.bisect_left(elapsed, t)
        i = min((j for j in (k - 1, k) if 0 <= j < len(elapsed)), key=lambda j: abs(elapsed[j] - t))
        if not indices or i != indices[-1]:
            indices.append(i)
        t += 1 / fps
    pages = max(1, math.ceil(len(indices) / TILES))
    if page >= pages:
        raise ValueError(f'page must be < {pages}')
    chosen = indices[page * TILES:(page + 1) * TILES]
    cw, ch = x1 - x0, y1 - y0
    tw = tile_width
    th = max(1, round(ch * tw / cw))
    select = '+'.join(f'eq(n\\,{i})' for i in chosen)
    with tempfile.TemporaryDirectory(prefix='dense-scan-') as tmp:
        inspector._run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-protocol_whitelist', 'file,pipe',
                        '-noautorotate', '-i', video['decode_path'], '-map', '0:v:0',
                        '-vf', f'select={select},crop={cw}:{ch}:{x0}:{y0}:exact=1,scale={tw}:{th}',
                        '-vsync', '0', '-frames:v', str(len(chosen)), '-threads', '1', str(Path(tmp) / '%03d.png')])
        files = sorted(Path(tmp).glob('*.png'))
        if len(files) != len(chosen):
            raise ValueError('Decoder returned an unexpected frame count')
        sheet = Image.new('RGB', (COLUMNS * (tw + 4), math.ceil(len(chosen) / COLUMNS) * (th + 18)), '#161616')
        draw = ImageDraw.Draw(sheet)
        mapping = []
        for n, (index, file) in enumerate(zip(chosen, files)):
            x, y = (n % COLUMNS) * (tw + 4), (n // COLUMNS) * (th + 18)
            with Image.open(file) as image:
                sheet.paste(image.convert('RGB'), (x, y + 16))
            draw.text((x + 2, y + 2), f'f{index}  {elapsed[index]:.2f}s', fill='#ff0')
            mapping.append(dict(frame_index=index, seconds=elapsed[index], roi=[x0, y0, x1, y1],
                                sheet_image_box=[x, y + 16, x + tw, y + 16 + th]))
    buffer = io.BytesIO()
    sheet.save(buffer, format='JPEG', quality=88)
    first, last = chosen[0], chosen[-1]
    summary = dict(page=page, pages=pages, fps=fps, tiles=len(chosen), roi=[x0, y0, x1, y1],
                   covers_seconds=[round(elapsed[first], 3), round(elapsed[last], 3)],
                   frames=[first, last],
                   note=('Tiles read left to right, top to bottom, in time order; each is labelled with its frame '
                         'and time. One page spans about 24/fps seconds, so an action appears with its build-up and '
                         'return. Go through every page of the interval, list each candidate action with its frames, '
                         'then zoom into candidates (roi, or video_frames sequence mode) before deciding.'))
    return summary, dict(video_path=video['path'], frames=mapping), buffer.getvalue()
