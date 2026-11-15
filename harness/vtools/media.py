"""Video I/O shared by the vtools commands: probing, decoding frames at chosen times or rates, and image sheets.

Everything goes through ffmpeg/ffprobe on PATH. Frames are returned as PIL images in source pixels (or scaled when a
width is given) with their timestamps in seconds.
"""
import json
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.environ.get('VT_OUT', 'vt_out')
_MODELS = {}


def cached_model(key, loader):
    """Load a model once per process (the vt server keeps them on the GPU between calls)."""
    if key not in _MODELS:
        _MODELS[key] = loader()
    return _MODELS[key]


def probe(path):
    if not os.path.isfile(path):
        raise SystemExit(f'No such video: {path}')
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                          'stream=index,codec_type,width,height,avg_frame_rate,nb_frames:format=duration',
                          '-of', 'json', path], capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    v = next((s for s in d.get('streams', []) if s.get('codec_type') == 'video'), None)
    if v is None:
        raise SystemExit(f'No video stream in {path}')
    num, _, den = (v.get('avg_frame_rate') or '0/1').partition('/')
    fps = float(num) / float(den) if float(den or 1) else 0.0
    return dict(width=int(v['width']), height=int(v['height']), fps=round(fps, 3),
                duration=float(d.get('format', {}).get('duration') or 0.0),
                has_audio=any(s.get('codec_type') == 'audio' for s in d.get('streams', [])))


def _scaled(info, width):
    if not width or width >= info['width']:
        return info['width'], info['height']
    return width // 2 * 2, max(2, round(info['height'] * width / info['width'] / 2) * 2)


def frames_at_rate(path, start, end, fps, width=None, gray=False, info=None):
    """Yield (seconds, image) for frames sampled at `fps` between start and end, decoded in one ffmpeg pass."""
    info = info or probe(path)
    w, h = _scaled(info, width)
    fmt, ch = ('gray', 1) if gray else ('rgb24', 3)
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-ss', f'{max(0.0, start):.3f}', '-to', f'{end:.3f}',
           '-i', path, '-an', '-vf', f'fps={fps},scale={w}:{h}', '-pix_fmt', fmt, '-f', 'rawvideo', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n, k = w * h * ch, 0
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            arr = np.frombuffer(buf, np.uint8).reshape(h, w) if gray else np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            yield start + k / fps, arr
            k += 1
    finally:
        proc.stdout.close()
        proc.wait()


def frame_at(path, t, width=None, info=None):
    """One frame (PIL image) at time t."""
    info = info or probe(path)
    w, h = _scaled(info, width)
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-ss', f'{max(0.0, t):.3f}', '-i', path, '-an',
           '-frames:v', '1', '-vf', f'scale={w}:{h}', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
    buf = subprocess.run(cmd, capture_output=True, check=True).stdout
    if len(buf) < w * h * 3:
        raise SystemExit(f'Could not decode a frame at {t:.2f}s')
    return Image.fromarray(np.frombuffer(buf[:w * h * 3], np.uint8).reshape(h, w, 3))


def _font(size):
    for p in ('/usr/share/fonts/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def sheet(tiles, labels, cols, title=None, tile_w=None):
    """Grid of PIL tiles with a label above each (timestamps), optional title row."""
    if not tiles:
        raise SystemExit('No frames in the requested window')
    if tile_w:
        tiles = [t.resize((tile_w, max(1, round(t.height * tile_w / t.width)))) for t in tiles]
    tw, th = max(t.width for t in tiles), max(t.height for t in tiles)
    cols = max(1, min(cols, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    lab, top = 22, (26 if title else 0)
    img = Image.new('RGB', (cols * tw, top + rows * (th + lab)), (16, 16, 16))
    d = ImageDraw.Draw(img)
    f = _font(16)
    if title:
        d.text((6, 4), title, fill=(255, 220, 0), font=f)
    for k, (t, s) in enumerate(zip(tiles, labels)):
        x, y = (k % cols) * tw, top + (k // cols) * (th + lab)
        d.text((x + 4, y + 2), s, fill=(255, 255, 0), font=f)
        img.paste(t, (x, y + lab))
    return img


def save(img, name, max_width=2400):
    os.makedirs(OUT_DIR, exist_ok=True)
    if img.width > max_width:
        img = img.resize((max_width, round(img.height * max_width / img.width)))
    path = os.path.join(OUT_DIR, name)
    base, ext = os.path.splitext(path)
    k = 1
    while os.path.exists(path):
        path = f'{base}_{k}{ext}'
        k += 1
    img.save(path, quality=88)
    return path


def save_json(obj, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    base, ext = os.path.splitext(path)
    k = 1
    while os.path.exists(path):
        path = f'{base}_{k}{ext}'
        k += 1
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    return path


def parse_box(text, info=None, line=False):
    """'x0,y0,x1,y1[,label]' -> (x0, y0, x1, y1, label), clipped to the frame when info is given. Boxes are put in
    corner order; lines keep their endpoints (sorting x and y separately would flip a diagonal)."""
    parts = [p.strip() for p in text.split(',')]
    if len(parts) < 4:
        raise SystemExit(f'Box/line must be x0,y0,x1,y1[,label]: {text}')
    x0, y0, x1, y1 = (float(p) for p in parts[:4])
    label = ','.join(parts[4:]) or None
    if info:
        cx = lambda v: max(0.0, min(float(info['width'] - 1), v))
        cy = lambda v: max(0.0, min(float(info['height'] - 1), v))
        x0, x1, y0, y1 = cx(x0), cx(x1), cy(y0), cy(y1)
    if not line:
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
    return x0, y0, x1, y1, label


CONTEXT = {}            # set by cli.main: the command and video, for the overlay observation format


def emit(obj):
    from . import observe
    if observe.CONVERT and not os.environ.get('VT_SERVER_PROCESS'):  # the GPU server always returns JSON; the agent's
        obj = observe.to_overlay(obj, CONTEXT)                      # own vt process converts it (cli._forward)
    print(json.dumps(obj, indent=1, ensure_ascii=False))
