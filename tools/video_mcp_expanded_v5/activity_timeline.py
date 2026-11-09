"""video_activity_timeline: where in a window something happens, from EVERY frame, not spaced samples.

Built for the HSS failure where brief or repetitive events fell between the agent's samples (a spark, a page turned,
rods screwed in, a gust, a replayed head knock): the agent sampled at 0.5-2 fps and concluded from what it caught.
This streams every frame of a window (optionally one region) at low resolution, removes whole-image camera shift by
phase correlation, measures frame-to-frame change, and returns the change curve with ranked spikes and cuts. For the
strongest spikes it shows a full-rate strip (every frame around the spike, cropped), so the agent looks at the
instant itself. CPU only; about real time or faster on 320-1080p video.

It reports where change happens; it never says what happened. A spike can be a person passing, a light flicker or
compression; a quiet curve does not prove nothing happened (a slow or tiny change in a large region barely moves it:
narrow the region)."""
import io
import math
import subprocess

import numpy as np
from PIL import Image, ImageDraw

WIDTH = 192            # analysis width in pixels
MAX_SECONDS = 600
STRIP_FRAMES = 12
TILE = 220
LIMITATION = ('Change per frame within the region after removing whole-image camera shift. It locates moments of '
              'change; it does not say what changed. Spikes include people passing, light flicker and compression; '
              'a quiet curve does not prove nothing happened (narrow the region for small or slow changes).')


def _jpeg(image):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=85)
    return buffer.getvalue()


def _shift(a, b):
    """Integer translation of b relative to a by phase correlation (numpy only)."""
    fa, fb = np.fft.rfft2(a), np.fft.rfft2(b)
    r = fa * np.conj(fb)
    r /= np.maximum(np.abs(r), 1e-6)
    c = np.fft.irfft2(r, s=a.shape)
    dy, dx = np.unravel_index(int(np.argmax(c)), c.shape)
    if dy > a.shape[0] // 2: dy -= a.shape[0]
    if dx > a.shape[1] // 2: dx -= a.shape[1]
    return int(dy), int(dx)


def _change(prev, cur):
    dy, dx = _shift(prev, cur)
    h, w = prev.shape
    if abs(dy) >= h // 3 or abs(dx) >= w // 3:          # implausible shift: compare unshifted
        dy = dx = 0
    p = prev[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    q = cur[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    if p.size == 0:
        return float(np.mean(np.abs(cur - prev))), (dy, dx)
    return float(np.mean(np.abs(q - p))), (dy, dx)


def stream_change(path, start, duration, roi, src_w, src_h):
    x0, y0, x1, y1 = roi
    w, h = x1 - x0, y1 - y0
    out_w = min(WIDTH, w) // 2 * 2
    out_h = max(2, round(h * out_w / w / 2) * 2)
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-ss', f'{start:.3f}', '-t', f'{duration:.3f}', '-i', path,
           '-vf', f'crop={w}:{h}:{x0}:{y0},scale={out_w}:{out_h},format=gray', '-f', 'rawvideo', '-pix_fmt', 'gray',
           '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size, prev, values, shifts = out_w * out_h, None, [], []
    thumbs = []                                    # tiny copies, to tell a cut (stays changed) from a flash
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            raw = np.frombuffer(buf, np.uint8).reshape(out_h, out_w)
            thumbs.append(raw[::4, ::4].copy())
            cur = raw.astype(np.float32)
            if prev is None:
                values.append(0.0); shifts.append((0, 0))
            else:
                v, s = _change(prev, cur)
                values.append(v); shifts.append(s)
            prev = cur
    finally:
        proc.stdout.close(); proc.wait(timeout=60)
    return np.array(values, np.float32), shifts, thumbs


def _spikes(signal, fps, top, thumbs=None):
    if len(signal) < 3:
        return [], [], 0.0, 0.0
    smooth = np.convolve(signal, np.ones(3) / 3, mode='same')
    base = float(np.median(smooth[1:]))
    mad = float(np.median(np.abs(smooth[1:] - base))) + 1e-3
    big = [i for i in range(1, len(signal)) if signal[i] > max(25.0, 8 * base)]
    cuts = []
    for i in big:
        # A cut stays changed; a flash, spark or brief occlusion returns to the earlier picture within ~0.4 s.
        k = min(len(signal) - 1, i + max(2, int(0.4 * fps)))
        if thumbs is not None and k > i:
            before = thumbs[i - 1].astype(np.float32)
            after = thumbs[k].astype(np.float32)
            if float(np.mean(np.abs(after - before))) < max(6.0, 0.35 * signal[i]):
                continue                           # transient: keep it as a spike candidate
        cuts.append(i)
    thresh = base + 5 * mad
    gap = max(1, int(0.5 * fps))
    order = np.argsort(-smooth)
    peaks = []
    for i in order:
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
    hi = float(np.percentile(signal, 99.5)) if len(signal) else 1.0
    hi = max(hi, base + 6 * mad, 1e-3)
    t0, t1 = times[0], max(times[-1], times[0] + 1e-3)
    X = lambda t: pad + (t - t0) / (t1 - t0) * (W - 2 * pad)
    Y = lambda v: H - pad - min(v, hi) / hi * (H - 2 * pad)
    for k in range(int(math.floor(t0)), int(math.ceil(t1)) + 1):
        if k % max(1, int((t1 - t0) / 12) or 1) == 0 and t0 <= k <= t1:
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
        d.text((X(times[p]) + 6, Y(signal[p]) - 14), f'S{n} {times[p]:.2f}s', fill=(255, 220, 0))
    d.text((pad, 6), 'frame-to-frame change (camera shift removed); yellow = spikes, red = cuts, olive = threshold',
           fill=(220, 220, 220))
    return img


def activity_timeline(inspector, evidence, decode, video_path, start_seconds, end_seconds, roi=None, top=4):
    source = inspector._load(video_path)
    W, H, elapsed = source['width'], source['height'], source['elapsed']
    start = max(0.0, float(start_seconds))
    end = min(float(end_seconds), elapsed[-1] + 1.0)
    if end - start > MAX_SECONDS:
        raise ValueError(f'At most {MAX_SECONDS} s per call; split the window')
    if end <= start:
        raise ValueError('end_seconds must be after start_seconds')
    x0, y0, x1, y1 = [int(v) for v in (roi or [0, 0, W, H])]
    if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H) or x1 - x0 < 16 or y1 - y0 < 16:
        raise ValueError(f'roi must be [x0, y0, x1, y1] inside the {W}x{H} frame, at least 16 px each way')
    signal, shifts, thumbs = stream_change(source['path'], start, end - start, (x0, y0, x1, y1), W, H)
    first = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - start))
    idx = [min(first + k, len(elapsed) - 1) for k in range(len(signal))]
    times = [elapsed[i] for i in idx] if idx else [start]
    fps = (len(signal) - 1) / max(times[-1] - times[0], 1e-6) if len(signal) > 1 else 1.0
    peaks, cuts, base, mad = _spikes(signal, fps, max(1, min(int(top), 6)), thumbs)

    images = [_plot(times, signal, peaks, cuts, base, mad)]
    spikes = []
    for n, p in enumerate(peaks, 1):
        lo = max(0, p - STRIP_FRAMES // 2)
        pick = [idx[k] for k in range(lo, min(len(idx), lo + STRIP_FRAMES))]
        frames = decode(source, sorted(set(pick)))
        cols = 6
        rows = math.ceil(len(pick) / cols)
        cw, ch = x1 - x0, y1 - y0
        scale = min(TILE / cw, TILE / ch)
        tw, th = max(1, int(cw * scale)), max(1, int(ch * scale))
        sheet = Image.new('RGB', (cols * tw, rows * (th + 16) + 18), (20, 20, 20))
        d = ImageDraw.Draw(sheet)
        d.text((4, 2), f'S{n}: every frame around {times[p]:.2f}s (change {signal[p]:.1f}, baseline {base:.1f})',
               fill=(255, 220, 0))
        for k, i in enumerate(pick):
            tile = frames[i].crop((x0, y0, x1, y1)).resize((tw, th))
            sheet.paste(tile, ((k % cols) * tw, 18 + (k // cols) * (th + 16) + 16))
            d.text(((k % cols) * tw + 3, 18 + (k // cols) * (th + 16)), f'{elapsed[i]:.2f}s', fill=(255, 255, 0))
        images.append(sheet)
        spikes.append(dict(spike=f'S{n}', seconds=round(times[p], 3), frame_index=idx[p],
                           strength=round(float(signal[p] / max(base, 1e-3)), 2)))
    # per-second activity, so quiet and busy stretches are visible in numbers too
    per_second = {}
    for t, v in zip(times[1:], signal[1:]):
        per_second.setdefault(int(t), []).append(v)
    busiest = sorted(((s, round(float(np.mean(v)), 2)) for s, v in per_second.items()), key=lambda x: -x[1])[:8]
    big_shift = [round(times[k], 2) for k, s in enumerate(shifts) if max(abs(s[0]), abs(s[1])) >= 8]
    summary = dict(window=[round(start, 3), round(end, 3)], roi=[x0, y0, x1, y1], frames_analysed=int(len(signal)),
                   fps=round(fps, 2), baseline_change=round(base, 2), spikes=spikes,
                   cuts_seconds=[round(times[c], 2) for c in cuts],
                   busiest_seconds=[dict(second=s, mean_change=v) for s, v in busiest],
                   camera_moves_seconds=big_shift[:20], limitation=LIMITATION,
                   next_step='Look at each spike strip; for a candidate event, inspect its window at full rate with '
                             'video_frames or video_referent_view (box) before deciding anything happened or not.')
    metas = [evidence.register(video_path, 'video_activity_timeline',
                               dict(frames=[dict(frame_index=idx[p], seconds=times[p]) for p in peaks] or
                                    [dict(frame_index=idx[0], seconds=times[0])]), _jpeg(images[0]))]
    summary['inspection_ids'] = [m['inspection_id'] for m in metas]
    return summary, [_jpeg(i) for i in images]
