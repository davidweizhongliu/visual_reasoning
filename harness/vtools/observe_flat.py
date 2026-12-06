"""Overlay observation format for the flat model commands (tool-menu ablation in overlay mode, 2026-12-06).

Same rule as observe.py (read its docstring): the agent receives images only. Each flat command (vm.py) still computes
exactly what it computes in the text arm; this module draws its result and strips the printed result down to the
command, its status, the agent's own inputs, the model name, the image paths and observe.NOTE.

  sam3            the frame (enlarged when small) with each instance's mask filled translucent, its box, and #k
  sam3-video      frame sheets of the sampled frames (48 tiles per sheet) with each frame's masks, boxes and #k
  siglip          a chart: match probability (0..1) over time, one curve per text, legend of the texts
  siglip-embed    a frame-by-frame similarity matrix with time axes (bright = alike)
  depth-anything  the frame beside its relative depth colours (red = near, blue = far), your points/boxes on both
  moge            the frame beside its metric depth (z) colours with a colour scale in metres, points/boxes on both
  vitpose         the 17-joint skeleton of the person in each box, drawn on the enlarged frame
  text-detect     the frame with each detected text region boxed and numbered
  flow / framediff / camera-shift   charts over time with axes
ocr, whisper, video-info, frames, sweep and zoom are printed unchanged (observe.UNCHANGED).

Every drawn frame has a source-pixel ruler along its top and left edges (in a margin outside the picture), so the agent
can still give coordinates to follow-up commands (ocr --box, vitpose --box, depth-anything --point). Numeric sidecars
(masks, maps, embeddings, full score series; written by vm.py to a private folder in overlay mode) are deleted after
drawing and their paths removed from the printed result.
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from .observe import CYAN, GREEN, GREY, NOTE, RED, YELLOW, _big_frame, _font, _safe_t

PALETTE = [CYAN, YELLOW, GREEN, RED, (230, 120, 255), (255, 160, 60), (120, 255, 220), (255, 120, 170)]
LIGHT, DARK = (225, 225, 225), (22, 22, 22)
KEEP = {'command', 'status', 'running_s', 'next_step', 'model', 'method'}
# per command: the agent's own inputs echoed back (not measurements)
INPUTS = {'sam3': {'text', 'at', 'threshold'}, 'sam3-video': {'text', 'start', 'end', 'fps'}, 'siglip': {'texts'},
          'siglip-embed': set(), 'depth-anything': {'at'}, 'moge': {'at'}, 'vitpose': {'at'}, 'text-detect': {'at'},
          'flow': {'fps', 'roi'}, 'framediff': set(), 'camera-shift': {'fps', 'roi'}}
SHEET_TILES = 48
COCO17 = ['nose', 'left eye', 'right eye', 'left ear', 'right ear', 'left shoulder', 'right shoulder', 'left elbow',
          'right elbow', 'left wrist', 'right wrist', 'left hip', 'right hip', 'left knee', 'right knee', 'left ankle',
          'right ankle']
LIMBS = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
         (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
MIN_JOINT = 0.3          # ViTPose's usual confidence cut-off (as vtools.body): joints below it are not drawn


# ------------------------------------------------------------------------------------------------------- helpers
def _save(img, name):
    from . import media
    return media.save(img, name)


def _ruler(img, scale, font=None):
    """img with a margin on top and on the left holding source-pixel axis rulers (labels every 100 px or wider, so
    they stay at least ~90 drawn pixels apart; short ticks half way)."""
    W, H = img.size
    f = font or _font(11)
    top, left = 16, 36
    out = Image.new('RGB', (W + left, H + top), DARK)
    out.paste(img, (left, top))
    d = ImageDraw.Draw(out)
    step = next(s for s in (100, 200, 250, 500, 1000, 2000, 5000, 10000) if s * scale >= 90)
    for axis, length in ((0, W), (1, H)):
        v = 0.0
        while v * scale <= length + 1e-6:
            major = abs(v / step - round(v / step)) < 1e-6
            p = v * scale
            if axis == 0:
                x = left + p
                d.line([x, top - (7 if major else 3), x, top - 1], fill=LIGHT)
                if major and p + 30 < length:
                    d.text((x + 2, 1), str(int(v)), fill=LIGHT, font=f)
            else:
                y = top + p
                d.line([left - (7 if major else 3), y, left - 1, y], fill=LIGHT)
                if major and p + 14 < length:
                    d.text((1, y + 1), str(int(v)), fill=LIGHT, font=f)
            v += step / 2
    d.text((2, 1), 'px', fill=GREY, font=f)
    return out


def _titled(img, title, size=16):
    """img under a title strip (wrapped to the image width)."""
    f = _font(size)
    words, lines, cur = title.split(), [], ''
    per_line = max(20, int(img.width / (size * 0.55)))
    for w in words:
        if len(cur) + len(w) + 1 > per_line and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + ' ' + w).strip()
    lines.append(cur)
    h = 6 + len(lines) * (size + 4)
    out = Image.new('RGB', (img.width, img.height + h), DARK)
    d = ImageDraw.Draw(out)
    for i, line in enumerate(lines):
        d.text((6, 3 + i * (size + 4)), line, fill=YELLOW, font=f)
    out.paste(img, (0, h))
    return out


def _hstack(imgs, gap=12):
    W, H = sum(i.width for i in imgs) + gap * (len(imgs) - 1), max(i.height for i in imgs)
    out = Image.new('RGB', (W, H), DARK)
    x = 0
    for i in imgs:
        out.paste(i, (x, 0))
        x += i.width + gap
    return out


def _label(d, xy, text, colour, f):
    x, y = xy
    try:
        l, t, r, b = d.textbbox((x, y), text, font=f)
    except AttributeError:
        l, t, r, b = x, y, x + 8 * len(text), y + 14
    d.rectangle([l - 2, t - 1, r + 2, b + 1], fill=DARK)
    d.text((x, y), text, fill=colour, font=f)


def _fill_masks(img, masks_cols, alpha=0.45):
    """Blend each (bool mask at img size, colour) into img."""
    arr = np.asarray(img.convert('RGB')).astype(np.float32)
    for m, col in masks_cols:
        if m is not None and m.any():
            arr[m] = (1 - alpha) * arr[m] + alpha * np.asarray(col, np.float32)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def _mask_to(mask, size):
    return np.asarray(Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127


def _source_frame(video, t, max_w=1200):
    """The frame for side-by-side panels: source pixels, enlarged 2x when under 500 px wide, shrunk when over max_w.
    Returns (image, scale from source pixels to drawing pixels)."""
    from . import media
    img = media.frame_at(video, _safe_t(video, t)).convert('RGB')
    s = 2.0 if img.width < 500 else (max_w / img.width if img.width > max_w else 1.0)
    if s != 1.0:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return img, s


def _ticks(lo, hi, n=6):
    span = (hi - lo) or 1.0
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw - 1e-12)
    dec = max(0, -int(math.floor(math.log10(step)))) + (1 if abs(step / mag - 2.5) < 1e-9 else 0)
    first = math.ceil(lo / step - 1e-9) * step
    out, v = [], first
    while v <= hi + step * 1e-6:
        if abs(v) < step * 1e-6:
            v = 0.0                                     # no "-0.0" labels
        out.append((v, f'{v:.{dec}f}'))
        v += step
    return out


def _chart(panels, title, xlabel='time (s)', W=1400, Hp=330):
    """Line charts stacked vertically with a shared x axis. panels: [dict(series=[(label, xs, ys, colour)],
    ylim=(lo, hi) | None, ylabel=str, zero=bool)]."""
    L, R, T, B = 80, 24, 34, 46
    xs_all = [x for p in panels for _, xs, _, _ in p['series'] for x in xs]
    if not xs_all:
        raise ValueError('nothing to plot')
    x0, x1 = min(xs_all), max(xs_all)
    if x1 - x0 < 1e-9:
        x0, x1 = x0 - 0.5, x1 + 0.5
    f, fs = _font(14), _font(13)
    imgs = []
    for p in panels:
        if p.get('log'):                                # log10 axis (probabilities spanning decades)
            p = dict(p, series=[(lab, xs, [math.log10(max(y, 1e-9)) if y is not None else None for y in ys], col)
                                for lab, xs, ys, col in p['series']])
            ys_l = [y for _, _, ys, _ in p['series'] for y in ys if y is not None]
            p['ylim'] = (min(-1.0, math.floor(min(ys_l) if ys_l else -1.0)), 0.0)
        ys_all = [y for _, _, ys, _ in p['series'] for y in ys if y is not None and np.isfinite(y)]
        lo, hi = p.get('ylim') or ((min(ys_all), max(ys_all)) if ys_all else (0.0, 1.0))
        if p.get('zero') and not p.get('ylim'):
            lo, hi = min(lo, 0.0), max(hi, 0.0)
        if hi - lo < 1e-9:
            lo, hi = lo - 0.5, hi + 0.5
        if not p.get('ylim'):
            pad = 0.05 * (hi - lo)
            lo, hi = lo - pad, hi + pad
        img = Image.new('RGB', (W, Hp), (250, 250, 250))
        d = ImageDraw.Draw(img)
        X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
        Y = lambda v: T + (hi - v) / (hi - lo) * (Hp - T - B)
        yt = ([(float(e), '1' if e == 0 else f'1e{e}') for e in range(int(lo), int(hi) + 1)] if p.get('log')
              else _ticks(lo, hi))
        for v, s in yt:
            d.line([L, Y(v), W - R, Y(v)], fill=(225, 225, 225))
            d.text((4, Y(v) - 8), s, fill=(40, 40, 40), font=fs)
        for v, s in _ticks(x0, x1, 12):
            d.line([X(v), T, X(v), Hp - B], fill=(235, 235, 235))
            d.line([X(v), Hp - B, X(v), Hp - B + 5], fill=(40, 40, 40))
            d.text((X(v) - 10, Hp - B + 7), s, fill=(40, 40, 40), font=fs)
        if lo < 0 < hi:
            d.line([L, Y(0), W - R, Y(0)], fill=(120, 120, 120), width=1)
        d.rectangle([L, T, W - R, Hp - B], outline=(40, 40, 40))
        d.text((L, Hp - 20), xlabel, fill=(40, 40, 40), font=fs)
        d.text((L + 4, T - 18), p.get('ylabel', ''), fill=(40, 40, 40), font=fs)
        try:                                            # legend after the axis label
            lx = L + max(300, int(d.textlength(p.get('ylabel', ''), font=fs)) + 40)
        except AttributeError:
            lx = L + max(300, 8 * len(p.get('ylabel', '')) + 40)
        for label, xs, ys, col in p['series']:
            pts = [(X(x), Y(min(max(y, lo), hi))) for x, y in zip(xs, ys) if y is not None and np.isfinite(y)]
            if len(pts) > 1:
                d.line(pts, fill=col, width=2)
            if len(pts) <= 60:
                for x, y in pts:
                    d.ellipse([x - 2.5, y - 2.5, x + 2.5, y + 2.5], fill=col)
            text = label if len(label) <= 70 else label[:67] + '...'
            d.line([lx, T - 10, lx + 22, T - 10], fill=col, width=4)
            d.text((lx + 26, T - 18), text, fill=(20, 20, 20), font=f)
            try:
                lx += 40 + int(d.textlength(text, font=f))
            except AttributeError:
                lx += 40 + 8 * len(text)
        imgs.append(img)
    out = Image.new('RGB', (W, sum(i.height for i in imgs)), (250, 250, 250))
    y = 0
    for i in imgs:
        out.paste(i, (0, y))
        y += i.height
    return _titled(out, title)


def _depth_colours(v):
    """v in 0..1, 1 = near: red = near, blue = far (as observe._contact)."""
    v = np.clip(v, 0, 1)
    return (np.stack([v, 0.3 * np.ones_like(v), 1 - v], -1) * 255).astype(np.uint8)


def _marks(img, s, points, boxes):
    """The agent's own points (+ ring) and boxes, with their labels (or P1.., B1..), on a drawn image."""
    d = ImageDraw.Draw(img)
    f = _font(max(14, img.width // 70))
    for k, p in enumerate(points, 1):
        x, y = p['x'] * s, p['y'] * s
        d.line([x - 9, y, x + 9, y], fill=YELLOW, width=2)
        d.line([x, y - 9, x, y + 9], fill=YELLOW, width=2)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(0, 0, 0), width=1)
        _label(d, (x + 8, y + 4), p.get('label') or f'P{k}', YELLOW, f)
    for k, b in enumerate(boxes, 1):
        x0, y0, x1, y1 = (v * s for v in b['box'])
        d.rectangle([x0, y0, x1, y1], outline=CYAN, width=2)
        _label(d, (x0 + 3, y0 + 2), b.get('label') or f'B{k}', CYAN, f)
    return img


def _inputs_pb(res):
    """The points and boxes the agent passed (their coordinates and labels, without the values read there)."""
    pts = [dict(x=p['x'], y=p['y'], label=p.get('label')) for p in res.get('points') or []]
    boxes = [dict(box=b['box'], label=b.get('label')) for b in res.get('boxes') or []]
    return pts, boxes


# ----------------------------------------------------------------------------------------------------- renderers
def _sam3(res, ctx):
    img, s = _big_frame(ctx['video'], float(res['at']))
    insts = res.get('instances') or []
    mc = []
    for k, ins in enumerate(insts):
        m = None
        if ins.get('mask_png') and os.path.exists(ins['mask_png']):
            m = _mask_to(np.asarray(Image.open(ins['mask_png']).convert('L')) > 127, img.size)
        mc.append((m, PALETTE[k % len(PALETTE)]))
    img = _fill_masks(img, mc)
    d = ImageDraw.Draw(img)
    f = _font(max(16, img.width // 70))
    for k, ins in enumerate(insts):
        col = PALETTE[k % len(PALETTE)]
        x0, y0, x1, y1 = (v * s for v in ins['box'])
        d.rectangle([x0, y0, x1, y1], outline=col, width=3)
        _label(d, (x0 + 3, y0 + 2), f'#{ins.get("id", k)}', col, f)
    img = _ruler(img, s)
    title = (f'sam3 "{res.get("text")}" at {float(res["at"]):.2f}s: every instance found is filled, boxed and numbered '
             '(#0 = best match); nothing drawn = nothing found. Rulers: source pixels.')
    return [_save(_titled(img, title), f'sam3_{float(res["at"]):.2f}.jpg')]


def _sam3_video(res, ctx):
    from . import media
    video = ctx['video']
    start, end = float(res['start']), float(res['end'])
    fps = float(res['fps'])
    cap = 160 / max(end - start, 1e-6)                 # vm.sam3_video's frame cap (its fps is printed rounded)
    if abs(fps - cap) < 0.006:
        fps = cap
    frames = res.get('frames') or []
    masks = {}
    if res.get('masks_npz') and os.path.exists(res['masks_npz']):
        with np.load(res['masks_npz']) as z:
            masks = {k: z[k] for k in z.files}
    tw = 480 if len(frames) <= 12 else 360
    info = media.probe(video)
    s = min(tw, info['width']) / info['width']
    tiles, labels = [], []
    for k, (t, arr) in enumerate(media.frames_at_rate(video, start, end, fps, width=tw, info=info)):
        if k >= len(frames):
            break
        img = Image.fromarray(arr).convert('RGB')
        dets = frames[k].get('detections') or []
        img = _fill_masks(img, [(_mask_to(masks[x['mask_key']], img.size) if x.get('mask_key') in masks else None,
                                 PALETTE[j % len(PALETTE)]) for j, x in enumerate(dets)])
        d = ImageDraw.Draw(img)
        f = _font(13)
        for j, x in enumerate(dets):
            col = PALETTE[j % len(PALETTE)]
            x0, y0, x1, y1 = (v * img.width / info['width'] for v in x['box'])
            d.rectangle([x0, y0, x1, y1], outline=col, width=2)
            _label(d, (x0 + 2, y0 + 1), f'#{j}', col, f)
        tiles.append(_ruler(img, img.width / info['width'], _font(10)))
        labels.append(f'{float(frames[k].get("t", t)):.2f}s')
    if not tiles:
        return []
    out = []
    pages = [(i, tiles[i:i + SHEET_TILES], labels[i:i + SHEET_TILES]) for i in range(0, len(tiles), SHEET_TILES)]
    for n, (i, tl, lb) in enumerate(pages, 1):
        title = (f'sam3-video "{res.get("text")}": masks and boxes on each sampled frame; #k numbers detections '
                 'within one frame only (not linked across frames). Rulers: source pixels.'
                 + (f' Sheet {n} of {len(pages)}.' if len(pages) > 1 else ''))
        out.append(_save(media.sheet(tl, lb, 6 if len(tl) > 16 else 4, title, None),
                         f'sam3_video_{start:.1f}_{end:.1f}_{n}.jpg'))
    return out


def _siglip(res, ctx):
    times, scores = None, None
    if res.get('full_scores_json') and os.path.exists(res['full_scores_json']):
        with open(res['full_scores_json']) as fh:
            j = json.load(fh)
        times, scores = j['times'], j['scores']
    if times is None:                                   # fall back to the printed (thinned) rows
        rows = res.get('scores') or []
        times = [r['t'] for r in rows]
        scores = {q: [r.get(q) for r in rows] for q in res.get('texts') or []}
    series = [(q, times, scores[q], PALETTE[k % len(PALETTE)]) for k, q in enumerate(res.get('texts') or scores)]
    img = _chart([dict(series=series, ylim=(0.0, 1.0), ylabel='match probability'),
                  dict(series=series, log=True, ylabel='match probability, log scale')],
                 'siglip: SigLIP 2 match of every embedded frame with each text, over time (comparable within one '
                 'text, not across texts); top: 0 to 1, bottom: log scale')
    return [_save(img, 'siglip_chart.jpg')]


def _siglip_embed(res, ctx):
    E = np.load(res['embeddings_npy']).astype(np.float32)
    t = np.load(res['times_npy']).astype(np.float64)
    if len(E) == 0:
        return []
    if len(E) > 1500:                                   # display only: evenly thinned
        idx = np.linspace(0, len(E) - 1, 1500).round().astype(int)
        E, t = E[idx], t[idx]
    sim = E @ E.T
    lo = float(sim.min())
    v = (sim - lo) / max(1e-6, 1.0 - lo)
    # dark blue (different) -> teal -> yellow (alike)
    c0, c1, c2 = np.array([20, 20, 80.]), np.array([30, 150, 140.]), np.array([255, 235, 60.])
    v3 = v[..., None]
    col = np.where(v3 < 0.5, c0 + (c1 - c0) * (v3 / 0.5), c1 + (c2 - c1) * ((v3 - 0.5) / 0.5))
    S = int(min(900, max(420, len(E) * 4)))
    mat = Image.fromarray(col.clip(0, 255).astype(np.uint8)).resize((S, S), Image.NEAREST)
    L, T, R, B = 70, 20, 90, 50
    img = Image.new('RGB', (L + S + R, T + S + B), (250, 250, 250))
    img.paste(mat, (L, T))
    d = ImageDraw.Draw(img)
    fs = _font(13)
    t0, t1 = float(t[0]), float(t[-1])
    span = max(1e-6, t1 - t0)
    for val, s in _ticks(t0, t1, 10):
        p = (val - t0) / span * S
        d.line([L + p, T + S, L + p, T + S + 5], fill=(40, 40, 40))
        d.text((L + p - 10, T + S + 7), s, fill=(40, 40, 40), font=fs)
        d.line([L - 5, T + p, L, T + p], fill=(40, 40, 40))
        d.text((4, T + p - 8), s, fill=(40, 40, 40), font=fs)
    d.text((L, T + S + 28), 'time (s) of frame A', fill=(40, 40, 40), font=fs)
    d.text((4, 2), 'frame B (s)', fill=(40, 40, 40), font=fs)
    bx = L + S + 25                                     # colour key in words (no values)
    for k in range(S):
        vv = 1 - k / S
        cc = c0 + (c1 - c0) * (vv / 0.5) if vv < 0.5 else c1 + (c2 - c1) * ((vv - 0.5) / 0.5)
        d.line([bx, T + k, bx + 18, T + k], fill=tuple(int(x) for x in cc))
    d.text((bx - 6, T + S + 4), 'differ', fill=(40, 40, 40), font=fs)
    d.text((bx - 6, 2), 'alike', fill=(40, 40, 40), font=fs)
    title = ('siglip-embed: how alike every pair of frames looks (SigLIP 2 image embeddings); bright = alike, dark = '
             'different; the bright diagonal is each frame with itself, bright blocks elsewhere = a view shown again')
    return [_save(_titled(img, title, 15), 'siglip_embed_similarity.jpg')]


def _depth_anything(res, ctx):
    at = float(res['at'])
    img, s = _source_frame(ctx['video'], at)
    dmap = np.load(res['map_npy']).astype(np.float32)
    lo, hi = np.percentile(dmap, 1), np.percentile(dmap, 99)
    dep = Image.fromarray(_depth_colours((dmap - lo) / max(1e-6, hi - lo))).resize(img.size, Image.BILINEAR)
    pts, boxes = _inputs_pb(res)
    panels = [_ruler(_marks(img, s, pts, boxes), s), _ruler(_marks(dep, s, pts, boxes), s)]
    title = (f'depth-anything at {at:.2f}s: left = frame, right = relative depth (red = near the camera, blue = far; no '
             'units, compare within this frame only); your points and boxes are marked on both. Rulers: source pixels.')
    return [_save(_titled(_hstack(panels), title), f'depth_anything_{at:.2f}.jpg')]


def _moge(res, ctx):
    at = float(res['at'])
    img, s = _source_frame(ctx['video'], at)
    pts3 = np.load(res['points_npy']).astype(np.float32)
    valid = np.load(res['valid_npy']).astype(bool)
    z = pts3[..., 2]
    zv = z[valid & np.isfinite(z)]
    if zv.size == 0:
        raise ValueError('no valid depth')
    lo, hi = float(np.percentile(zv, 2)), float(np.percentile(zv, 98))
    if hi - lo < 1e-6:
        hi = lo + 1e-3
    col = _depth_colours(1 - (z - lo) / (hi - lo))
    col[~valid] = (110, 110, 110)
    dep = Image.fromarray(col).resize(img.size, Image.NEAREST)
    pts, boxes = _inputs_pb(res)
    right = _ruler(_marks(dep, s, pts, boxes), s)
    # colour scale in metres beside the depth panel (a scale ruler)
    bw, H = 92, right.height
    bar = Image.new('RGB', (bw, H), DARK)
    d = ImageDraw.Draw(bar)
    fs = _font(12)
    y0, y1 = 24, H - 10
    for y in range(y0, y1):
        v = (y - y0) / max(1, y1 - y0)                  # top = near (lo), bottom = far (hi)
        c = _depth_colours(np.array([1 - v]))[0]
        d.line([8, y, 28, y], fill=tuple(int(x) for x in c))
    for v, txt in _ticks(lo, hi, 8):
        y = y0 + (v - lo) / (hi - lo) * (y1 - y0)
        d.line([28, y, 34, y], fill=LIGHT)
        d.text((37, y - 7), f'{txt} m', fill=LIGHT, font=fs)
    d.text((4, 4), 'depth z', fill=LIGHT, font=fs)
    panels = [_ruler(_marks(img, s, pts, boxes), s), _hstack([right, bar], gap=4)]
    title = (f'moge at {at:.2f}s: left = frame, right = metric depth straight ahead of the camera (red = near, blue = '
             'far, grey = no estimate; colour scale in metres, roughly 10-20% off); your points and boxes are marked '
             'on both. Rulers: source pixels.')
    return [_save(_titled(_hstack(panels), title), f'moge_{at:.2f}.jpg')]


def _vitpose(res, ctx):
    at = float(res['at'])
    img, s = _big_frame(ctx['video'], at)
    d = ImageDraw.Draw(img)
    f = _font(max(16, img.width // 70))
    w = max(3, img.width // 400)
    for k, p in enumerate(res.get('people') or []):
        x0, y0, x1, y1 = (v * s for v in p['box'])
        d.rectangle([x0, y0, x1, y1], outline=GREY, width=2)
        _label(d, (x0 + 3, y0 + 2), p.get('label') or f'#{k + 1}', LIGHT, f)
        kp = p.get('keypoints') or {}
        J = {i: (kp[n][0] * s, kp[n][1] * s) for i, n in enumerate(COCO17)
             if n in kp and kp[n][2] is not None and kp[n][2] >= MIN_JOINT}
        for a, b in LIMBS:
            if a in J and b in J:
                side = 'left' if COCO17[a].startswith('left') and COCO17[b].startswith('left') else \
                       'right' if COCO17[a].startswith('right') and COCO17[b].startswith('right') else 'mid'
                col = {'left': CYAN, 'right': YELLOW, 'mid': GREEN}[side]
                d.line([J[a], J[b]], fill=col, width=w)
        for i, (x, y) in J.items():
            col = CYAN if COCO17[i].startswith('left') else YELLOW if COCO17[i].startswith('right') else GREEN
            d.ellipse([x - w - 1, y - w - 1, x + w + 1, y + w + 1], fill=col, outline=(0, 0, 0))
    img = _ruler(img, s)
    title = (f'vitpose at {at:.2f}s: the joints the pose model returns (nose, eyes, wrists) of the person in each of '
             'your boxes (cyan = the person\'s left side, yellow = right, green = nose; joints the model is unsure of are '
             'left out). Rulers: source pixels.')
    return [_save(_titled(img, title), f'vitpose_{at:.2f}.jpg')]


def _text_detect(res, ctx):
    at = float(res['at'])
    img, s = _big_frame(ctx['video'], at)
    d = ImageDraw.Draw(img)
    f = _font(max(15, img.width // 80))
    for k, b in enumerate(res.get('boxes') or [], 1):
        col = PALETTE[(k - 1) % len(PALETTE)]
        x0, y0, x1, y1 = (v * s for v in b)
        d.rectangle([x0, y0, x1, y1], outline=col, width=2)
        _label(d, (x0, max(0, y0 - f.size - 4) if hasattr(f, 'size') else y0), f'#{k}', col, f)
    img = _ruler(img, s)
    title = (f'text-detect at {at:.2f}s: each detected text region boxed and numbered (#k); to read one, run ocr --at '
             'T --box x0,y0,x1,y1 with corners read off the source-pixel rulers.')
    return [_save(_titled(img, title), f'text_detect_{at:.2f}.jpg')]


def _mid(rows):
    return [(r['t0'] + r['t1']) / 2 for r in rows]


def _flow(res, ctx):
    rows = res.get('steps') or []
    if not rows:
        return []
    xs = _mid(rows)
    img = _chart([dict(series=[('mean dx (+ = right)', xs, [r['mean_dx'] for r in rows], CYAN),
                               ('mean dy (+ = down)', xs, [r['mean_dy'] for r in rows], RED),
                               ('mean magnitude', xs, [r['mean_magnitude'] for r in rows], (40, 40, 40))],
                       ylabel='pixels per step', zero=True)],
                 'flow: dense optical flow (Farneback) between consecutive sampled frames, averaged over the frame (or '
                 'your region); each point is one step, placed at its midpoint')
    return [_save(img, f'flow_{rows[0]["t0"]:.1f}_{rows[-1]["t1"]:.1f}.jpg')]


def _framediff(res, ctx):
    vals, fps, start = None, None, None
    if res.get('full_values_json') and os.path.exists(res['full_values_json']):
        with open(res['full_values_json']) as fh:
            j = json.load(fh)
        vals, fps, start = j['values'], float(j['fps']), float(j['start'])
        xs = [start + i / fps for i in range(len(vals))]
    else:
        rows = res.get('values') or []
        xs, vals = [r['t'] for r in rows], [r['diff'] for r in rows]
    if not vals:
        return []
    img = _chart([dict(series=[('change from the previous frame', xs, vals, RED)], ylabel='mean grey-level difference',
                       zero=True)],
                 'framediff: how much each frame differs from the one before (global shift removed first); spikes = '
                 'sudden changes (cuts, flashes, fast moves)')
    return [_save(img, f'framediff_{xs[0]:.1f}_{xs[-1]:.1f}.jpg')]


def _camera_shift(res, ctx):
    rows = res.get('steps') or []
    if not rows:
        return []
    xs = _mid(rows)
    img = _chart([dict(series=[('dx (+ = image content moves right)', xs, [r['dx_px'] for r in rows], CYAN),
                               ('dy (+ = down)', xs, [r['dy_px'] for r in rows], RED)],
                       ylabel='global shift, pixels per step', zero=True),
                  dict(series=[('change left after removing the shift', xs, [r['residual_change'] for r in rows],
                                (40, 40, 40))], ylabel='residual change', zero=True)],
                 'camera-shift: global image shift between consecutive sampled frames (phase correlation; a camera-'
                 'motion signal) and the change that remains after removing it')
    return [_save(img, f'camera_shift_{rows[0]["t0"]:.1f}_{rows[-1]["t1"]:.1f}.jpg')]


RENDER = {'sam3': _sam3, 'sam3-video': _sam3_video, 'siglip': _siglip, 'siglip-embed': _siglip_embed,
          'depth-anything': _depth_anything, 'moge': _moge, 'vitpose': _vitpose, 'text-detect': _text_detect,
          'flow': _flow, 'framediff': _framediff, 'camera-shift': _camera_shift}


def _sidecars(res):
    """Paths of the numeric files a flat command wrote (masks, maps, embeddings, full series)."""
    out = [i.get('mask_png') for i in res.get('instances') or []]
    out += [res.get(k) for k in ('masks_npz', 'full_scores_json', 'embeddings_npy', 'times_npy', 'map_npy',
                                 'points_npy', 'valid_npy', 'full_values_json')]
    return [p for p in out if isinstance(p, str) and p]


def _strip(res, cmd):
    out = {k: v for k, v in res.items() if k in KEEP | INPUTS.get(cmd, set())}
    if cmd in ('depth-anything', 'moge'):
        pts, boxes = _inputs_pb(res)
        if pts:
            out['points'] = pts
        if boxes:
            out['boxes'] = boxes
    if cmd == 'vitpose':
        out['boxes'] = [dict(box=p['box'], label=p.get('label')) for p in res.get('people') or []]
    return out


def convert(res, ctx):
    """The flat command's result as the overlay arm receives it (images only)."""
    cmd = ctx['cmd']
    images = []
    try:
        images = RENDER[cmd](res, ctx)
    except (Exception, SystemExit) as e:          # an overlay is a help; never break the command
        print(f'vt overlay: {cmd}: {type(e).__name__}: {e}', file=sys.stderr)
        images = []
    finally:
        for p in _sidecars(res):                  # the numeric files never stay where the agent could read them
            try:
                os.remove(p)
            except OSError:
                pass
        from . import vm                          # and vm.py's private per-call folder goes too
        if vm.SIDE:
            import shutil
            shutil.rmtree(vm.SIDE, ignore_errors=True)
            vm.SIDE = None
    out = _strip(res, cmd)
    out['images'] = images
    out['note'] = NOTE
    return out
