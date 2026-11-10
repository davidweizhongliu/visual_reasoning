"""vt find / vt frames --guided: text-to-frame search over the whole clip (SigLIP 2, Apache-2.0).

Every video is embedded once (2 frames/s, fewer for long videos) and cached by file hash. A text query is scored against
every embedded frame; the output is the score over time, the best-matching moments as thumbnails, and the windows around
them. Scores are image-text similarity, not detections: they say where to look, and the frames decide what is there.

Guided frames (BOLT-style inverse-transform sampling): spend a frame budget in proportion to the query score while
keeping a fixed share spread evenly over the window, so a weak or wrong query still covers the whole span.
"""
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from . import media
from .index import file_key

MODEL = os.environ.get('VT_SEARCH_MODEL', 'google/siglip2-so400m-patch14-384')
CACHE = os.environ.get('VT_EMBED_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'vtools', 'embed'))
MAX_FRAMES = 6000        # long videos: the embedding rate drops so a 2.5 h film stays under this many frames
BATCH = 32


def _rate(duration):
    return max(0.5, min(2.0, MAX_FRAMES / max(duration, 1.0)))


def _load():
    return media.cached_model(('siglip', MODEL), _load_uncached)


def _load_uncached():
    import torch
    from transformers import AutoModel, AutoProcessor
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if dev == 'cuda' else torch.float32
    model = AutoModel.from_pretrained(MODEL, dtype=dtype).to(dev).eval()
    return model, AutoProcessor.from_pretrained(MODEL), dev, dtype


def _features(out):
    return getattr(out, 'pooler_output', out)


def embeddings(video, info=None, model=None):
    """(times, unit-norm image embeddings) for the whole video, built once and cached."""
    info = info or media.probe(video)
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f'{file_key(video)}_{MODEL.replace("/", "_")}.npz')
    if os.path.exists(path):
        d = np.load(path)
        return d['times'], d['emb'], dict(cached=True, rate_fps=float(d['rate']))
    import torch
    model, proc, dev, dtype = model or _load()
    rate = _rate(info['duration'])
    times, chunks, batch = [], [], []
    started = time.time()

    def flush():
        with torch.no_grad():
            px = proc(images=batch, return_tensors='pt')['pixel_values'].to(dev, dtype)
            f = _features(model.get_image_features(pixel_values=px)).float()
            chunks.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy().astype(np.float16))
        batch.clear()

    for t, arr in media.frames_at_rate(video, 0.0, info['duration'], rate, width=512, info=info):
        times.append(t)
        batch.append(Image.fromarray(arr))
        if len(batch) == BATCH:
            flush()
    if batch:
        flush()
    if not times:
        raise SystemExit('No frames decoded')
    times, emb = np.array(times, np.float32), np.concatenate(chunks)
    tmp = path + f'.{os.getpid()}.tmp.npz'
    np.savez(tmp, times=times, emb=emb, rate=rate)
    os.replace(tmp, path)
    return times, emb, dict(cached=False, rate_fps=rate, build_seconds=round(time.time() - started, 1))


def scores(video, queries, info=None):
    """Per-query match scores (0..1, SigLIP's sigmoid probability) for every embedded frame."""
    import torch
    loaded = _load()
    times, emb, meta = embeddings(video, info, loaded)
    model, proc, dev, _ = loaded
    with torch.no_grad():
        tok = proc(text=list(queries), padding='max_length', max_length=64, truncation=True, return_tensors='pt')
        tf = _features(model.get_text_features(**{k: v.to(dev) for k, v in tok.items()})).float()
        tf = torch.nn.functional.normalize(tf, dim=-1).cpu().numpy()
        scale, bias = float(model.logit_scale.exp()), float(model.logit_bias)
    sim = emb.astype(np.float32) @ tf.T                                   # frames x queries
    prob = 1.0 / (1.0 + np.exp(-(sim * scale + bias)))
    return times, prob.T, meta


def _smooth(x, k):
    if k <= 1 or len(x) < 3:
        return x
    w = np.ones(k) / k
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode='edge'), w, mode='valid')


def peaks(times, s, top, min_gap):
    """Top-scoring moments at least min_gap seconds apart (greedy non-maximum suppression)."""
    order, picked = np.argsort(-s), []
    for i in order:
        if all(abs(times[i] - times[j]) >= min_gap for j in picked):
            picked.append(i)
        if len(picked) == top:
            break
    return sorted(picked, key=lambda i: times[i])


def _plot(times, curves, labels, marks, start, end, width=1600, height=300):
    img = Image.new('RGB', (width, height), (16, 16, 16))
    d = ImageDraw.Draw(img)
    f = media._font(14)
    left, right, top, bottom = 50, 10, 24, 30
    span = max(end - start, 1e-6)
    hi = max(0.05, max(float(c.max()) for c in curves))
    X = lambda t: left + (t - start) / span * (width - left - right)
    Y = lambda v: top + (1 - v / hi) * (height - top - bottom)
    for k in range(5):
        v = hi * k / 4
        d.line([left, Y(v), width - right, Y(v)], fill=(50, 50, 50))
        d.text((4, Y(v) - 8), f'{v:.2f}', fill=(160, 160, 160), font=f)
    for k in range(9):
        t = start + span * k / 8
        d.text((X(t) - 20, height - bottom + 6), f'{t:.0f}s', fill=(160, 160, 160), font=f)
    colours = [(255, 220, 0), (80, 200, 255), (255, 120, 255), (120, 255, 120)]
    for q, (c, lab) in enumerate(zip(curves, labels)):
        col = colours[q % len(colours)]
        pts = [(X(t), Y(v)) for t, v in zip(times, c)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
        d.text((left + 8 + q * 360, 4), f'"{lab[:40]}"', fill=col, font=f)
        for t in marks[q]:
            d.line([X(t), top, X(t), height - bottom], fill=tuple(v // 2 for v in col), width=1)
    return img


def find(video, queries, start=None, end=None, top=8, gap=None, tile=320):
    if not queries or len(queries) > 4:
        raise SystemExit('Give 1..4 text queries')
    info = media.probe(video)
    start, end = max(0.0, start or 0.0), min(end or info['duration'], info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    times, prob, meta = scores(video, queries, info)
    keep = (times >= start) & (times <= end)
    times, prob = times[keep], prob[:, keep]
    if not len(times):
        raise SystemExit('No embedded frames in that window')
    step = 1.0 / meta['rate_fps']
    gap = gap or max(2.0, (end - start) / 40)
    results, marks, images = [], [], []
    for q, text in enumerate(queries):
        s = _smooth(prob[q], 3)
        idx = peaks(times, s, top, gap)
        median = float(np.median(s))
        hits = [dict(seconds=round(float(times[i]), 2), score=round(float(s[i]), 4),
                     relative=round(float(s[i]) / max(median, 1e-6), 1),
                     window=[round(max(start, float(times[i]) - gap / 2), 1), round(min(end, float(times[i]) + gap / 2), 1)])
                for i in idx]
        marks.append([h['seconds'] for h in hits])
        tiles = [media.frame_at(video, h['seconds'], width=max(tile * 2, 640), info=info) for h in hits]
        labels = [f"{h['seconds']:.1f}s  {h['score']:.3f}" for h in hits]
        images.append(media.save(media.sheet(tiles, labels, 4, f'vt find "{text[:60]}": best moments in time order',
                                             tile), 'find.jpg'))
        results.append(dict(query=text, median_score=round(median, 4), max_score=round(float(s.max()), 4), hits=hits))
    curve = media.save(_plot(times, [_smooth(p, 3) for p in prob], queries, marks, start, end), 'find_curve.jpg')
    return dict(command='find', window=[round(start, 2), round(end, 2)], embedded_every_s=round(step, 2),
                results=results, images=images, curve=curve, index=meta,
                note=('Scores are image-text similarity (SigLIP 2), comparable within a query, not across queries; '
                      'low absolute values are normal. They point to where to look: confirm with vt frames/zoom on '
                      'the window. Events shorter than the embedding spacing can be missed; rephrase or use '
                      'vt timeline for brief events.'))


def guided_times(times, s, start, end, n, floor=0.3):
    """n times in [start, end], spaced by inverse-transform sampling of a density that is `floor` uniform and
    (1 - floor) proportional to the query score above its median."""
    keep = (times >= start) & (times <= end)
    t, w = times[keep], s[keep]
    if len(t) < 2:
        return list(np.linspace(start, end, n))
    w = np.clip(w - np.median(w), 0, None)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
    density = floor / len(w) + (1 - floor) * w
    cdf = np.cumsum(density) / density.sum()
    picks = [float(np.interp((k + 0.5) / n, cdf, t)) for k in range(n)]
    return sorted(round(p, 2) for p in picks)


def guided_frames(video, text, start, end, n=24, floor=0.3, tile=None, cols=6):
    if not 1 <= n <= 96:
        raise SystemExit('--n must be 1..96 for guided frames')
    info = media.probe(video)
    start, end = max(0.0, start), min(end if end is not None else info['duration'], info['duration'])
    times, prob, meta = scores(video, [text], info)
    s = _smooth(prob[0], 3)
    picks = guided_times(times, s, start, end, n, floor)
    score_at = lambda x: float(np.interp(x, times, s))
    tiles = [media.frame_at(video, t, info=info) for t in picks]
    labels = [f'{t:.2f}s  {score_at(t):.3f}' for t in picks]
    tw = tile or min(480, max(160, int(2400 / cols)))
    paths = [media.save(media.sheet(tiles[i:i + 24], labels[i:i + 24], cols,
                                    f'guided by "{text[:50]}": {n} frames {start:.1f}-{end:.1f}s, '
                                    f'{int(floor * 100)}% spread evenly, the rest where the match is higher', tw),
                        f'guided_{start:.0f}_{end:.0f}.jpg') for i in range(0, len(tiles), 24)]
    gaps = np.diff([start] + picks + [end])
    return dict(command='frames --guided', query=text, window=[round(start, 2), round(end, 2)], times=picks,
                largest_gap_s=round(float(gaps.max()), 2), images=paths, index=meta,
                note='Frames are denser where the query matches; check the largest gap if the event could be brief.')
