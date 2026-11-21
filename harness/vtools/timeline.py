"""vt timeline: where in a window something happens, from EVERY frame (ported from inspect2's activity timeline).

Streams every frame of the window (optionally one region) at low resolution, removes whole-image camera shift by phase
correlation, measures frame-to-frame change, and returns the change curve with ranked spikes, cuts (picture stays
changed) and per-second activity. For each spike it writes a strip of every frame around it, cropped, so the agent
looks at the instant itself. It locates moments of change; it never says what happened.
"""
import math
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from . import media

WIDTH = 192
MAX_SECONDS = 600
STRIP = 12


def _shift(a, b):
    fa, fb = np.fft.rfft2(a), np.fft.rfft2(b)
    r = fa * np.conj(fb)
    r /= np.maximum(np.abs(r), 1e-6)
    c = np.fft.irfft2(r, s=a.shape)
    dy, dx = np.unravel_index(int(np.argmax(c)), c.shape)
    if dy > a.shape[0] // 2:
        dy -= a.shape[0]
    if dx > a.shape[1] // 2:
        dx -= a.shape[1]
    return int(dy), int(dx)


def _change(prev, cur):
    dy, dx = _shift(prev, cur)
    h, w = prev.shape
    if abs(dy) >= h // 3 or abs(dx) >= w // 3:
        dy = dx = 0
    p = prev[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    q = cur[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    if p.size == 0:
        return float(np.mean(np.abs(cur - prev))), (dy, dx)
    return float(np.mean(np.abs(q - p))), (dy, dx)


def _stream(path, start, dur, box):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    ow = min(WIDTH, w) // 2 * 2
    oh = max(2, round(h * ow / w / 2) * 2)
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-ss', f'{start:.3f}', '-t', f'{dur:.3f}', '-i', path, '-an',
           '-vf', f'crop={w}:{h}:{x0}:{y0},scale={ow}:{oh},format=gray', '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size, prev, vals, shifts, thumbs = ow * oh, None, [], [], []
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            raw = np.frombuffer(buf, np.uint8).reshape(oh, ow)
            thumbs.append(raw[::4, ::4].copy())
            cur = raw.astype(np.float32)
            if prev is None:
                vals.append(0.0)
                shifts.append((0, 0))
            else:
                v, s = _change(prev, cur)
                vals.append(v)
                shifts.append(s)
            prev = cur
    finally:
        proc.stdout.close()
        proc.wait()
    return np.array(vals, np.float32), shifts, thumbs


def _spikes(signal, fps, top, thumbs):
    if len(signal) < 3:
        return [], [], 0.0, 0.0
    smooth = np.convolve(signal, np.ones(3) / 3, mode='same')
    base = float(np.median(smooth[1:]))
    mad = float(np.median(np.abs(smooth[1:] - base))) + 1e-3
    cuts = []
    for i in (i for i in range(1, len(signal)) if signal[i] > max(25.0, 8 * base)):
        k = min(len(signal) - 1, i + max(2, int(0.4 * fps)))
        if k > i and float(np.mean(np.abs(thumbs[k].astype(np.float32) - thumbs[i - 1].astype(np.float32)))) < \
                max(6.0, 0.35 * signal[i]):
            continue                                    # returns to the earlier picture: a flash, not a cut
        cuts.append(i)
    thresh, gap, peaks = base + 5 * mad, max(1, int(0.5 * fps)), []
    for i in np.argsort(-smooth):
        if smooth[i] < thresh or len(peaks) >= top:
            break
        if any(abs(int(i) - p) < gap for p in peaks) or any(abs(int(i) - c) <= 1 for c in cuts):
            continue
        peaks.append(int(i))
    return sorted(peaks), cuts, base, mad


def _plot(times, signal, peaks, cuts, base, mad):
    W, H, pad = 1200, 260, 30
    img = Image.new('RGB', (W, H), (18, 18, 18))
    d = ImageDraw.Draw(img)
    hi = max(float(np.percentile(signal, 99.5)) if len(signal) else 1.0, base + 6 * mad, 1e-3)
    t0, t1 = times[0], max(times[-1], times[0] + 1e-3)
    X = lambda t: pad + (t - t0) / (t1 - t0) * (W - 2 * pad)
    Y = lambda v: H - pad - min(v, hi) / hi * (H - 2 * pad)
    step = max(1, int((t1 - t0) / 12))
    for k in range(int(math.floor(t0)), int(math.ceil(t1)) + 1):
        if k % step == 0 and t0 <= k <= t1:
            d.line([X(k), H - pad, X(k), H - pad + 4], fill=(150, 150, 150))
            d.text((X(k) - 8, H - pad + 6), f'{k}s', fill=(180, 180, 180))
    d.line([X(t0), Y(base + 5 * mad), X(t1), Y(base + 5 * mad)], fill=(90, 90, 40))
    pts = [(X(t), Y(v)) for t, v in zip(times, signal)]
    if len(pts) > 1:
        d.line(pts, fill=(80, 200, 255), width=1)
    for c in cuts:
        d.line([X(times[c]), pad, X(times[c]), H - pad], fill=(200, 80, 80))
    for n, p in enumerate(peaks, 1):
        d.ellipse([X(times[p]) - 5, Y(signal[p]) - 5, X(times[p]) + 5, Y(signal[p]) + 5], outline=(255, 220, 0), width=2)
        from . import observe                     # overlay observation format: identifier only, time read off the axis
        d.text((X(times[p]) + 6, Y(signal[p]) - 14), f'S{n}' if observe.OVERLAY else f'S{n} {times[p]:.2f}s',
               fill=(255, 220, 0))
    d.text((pad, 6), 'frame-to-frame change (camera shift removed); yellow = spikes, red = cuts, olive = threshold',
           fill=(220, 220, 220))
    return img


def timeline(video, start, end, roi=None, top=4):
    info = media.probe(video)
    W, H = info['width'], info['height']
    start, end = max(0.0, start), min(end, info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    if end - start > MAX_SECONDS:
        raise SystemExit(f'At most {MAX_SECONDS} s per call; split the window')
    x0, y0, x1, y1, _ = media.parse_box(roi, info) if roi else (0, 0, W, H, None)
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise SystemExit('roi must be at least 16 px each way')
    signal, shifts, thumbs = _stream(video, start, end - start, (x0, y0, x1, y1))
    fps = info['fps'] or 25.0
    times = [start + k / fps for k in range(len(signal))]
    peaks, cuts, base, mad = _spikes(signal, fps, max(1, min(int(top), 6)), thumbs)
    images = [media.save(_plot(times, signal, peaks, cuts, base, mad), f'timeline_{start:.0f}_{end:.0f}.jpg')]
    spikes = []
    for n, p in enumerate(peaks, 1):
        lo = max(0, p - STRIP // 2)
        t_lo, t_hi = times[lo], times[min(len(times) - 1, lo + STRIP - 1)] + 0.5 / fps
        tiles, labels = [], []
        for t, arr in media.frames_at_rate(video, t_lo, t_hi, fps, info=info):
            tiles.append(Image.fromarray(arr).crop((x0, y0, x1, y1)))
            labels.append(f'{t:.2f}s')
        tw = min(320, max(160, int(1920 / 6)))
        images.append(media.save(media.sheet(tiles[:STRIP], labels[:STRIP], 6,
                                             f'S{n}: every frame around {times[p]:.2f}s', tw), f'spike_S{n}.jpg'))
        spikes.append(dict(spike=f'S{n}', seconds=round(times[p], 3), strength=round(float(signal[p] / max(base, 1e-3)), 2)))
    per_second = {}
    for t, v in zip(times[1:], signal[1:]):
        per_second.setdefault(int(t), []).append(float(v))
    busiest = sorted(((s, round(float(np.mean(v)), 2)) for s, v in per_second.items()), key=lambda x: -x[1])[:8]
    return dict(command='timeline', window=[round(start, 2), round(end, 2)], roi=[x0, y0, x1, y1],
                frames_analysed=int(len(signal)), fps=round(fps, 2), baseline_change=round(base, 2), spikes=spikes,
                cuts_seconds=[round(times[c], 2) for c in cuts],
                busiest_seconds=[dict(second=s, mean_change=v) for s, v in busiest],
                camera_moves_seconds=[round(times[k], 2) for k, s in enumerate(shifts) if max(map(abs, s)) >= 8][:20],
                images=images,
                note='Locates change, not meaning: a spike can be a person passing, a flicker or compression, and a '
                     'quiet curve does not prove nothing happened (narrow --roi for small or slow changes). Look at '
                     'each spike strip before deciding.')
