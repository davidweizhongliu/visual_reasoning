"""vt objects: every instance of a described thing, numbered, measured, and (over a window) tracked. SAM3 (text-prompted
segmentation and video tracking, facebook/sam3 through transformers; gated weights, licence: SAM License).

Ported from the inspect2 people map / referent view. Two modes:
  --at T            one frame at full resolution: every instance with its box, size, ground-contact row and relative
                    nearness (median Depth Anything V2 over the object's own mask, not a hand-placed point), drawn and
                    numbered, plus enlarged crops of each.
  --start S --end E track every instance through the window: when each is visible, how its centre moves with camera
                    movement removed (phase correlation on the whole frame), how its box height changes (approach,
                    crouch, bend) and how its long axis tilts. Numbered overlays, crop strips per track, and a motion plot.
Masks are model output: check the numbered overlay before relying on a measurement.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from . import measure, media, metric
from .timeline import _shift

MODEL = os.environ.get('VT_SAM3_MODEL', 'facebook/sam3')
COLOURS = [(255, 70, 70), (70, 200, 255), (255, 220, 0), (110, 255, 110), (255, 110, 255), (255, 160, 50),
           (160, 120, 255), (0, 255, 200), (255, 255, 255), (200, 255, 80)]
MAX_INSTANCES = 10
MAX_TRACK_FRAMES = 64


def _dev():
    import torch
    return ('cuda', torch.bfloat16) if torch.cuda.is_available() else ('cpu', torch.float32)


def _edge(mask, width=2):
    m = mask.astype(bool)
    inner = m.copy()
    for _ in range(width):
        inner = inner & np.roll(inner, 1, 0) & np.roll(inner, -1, 0) & np.roll(inner, 1, 1) & np.roll(inner, -1, 1)
    return m & ~inner


def _paint(img, masks, ids, boxes):
    arr = np.array(img).copy()
    for k, (m, i) in enumerate(zip(masks, ids)):
        arr[_edge(m, max(2, img.width // 400))] = COLOURS[(i - 1) % len(COLOURS)]
    out = Image.fromarray(arr)
    d = ImageDraw.Draw(out)
    f = media._font(max(14, img.width // 70))
    for b, i in zip(boxes, ids):
        x, y = b[0], max(0, b[1] - f.size - 4)
        d.rectangle([x, y, x + f.size * (1 + len(str(i))) * 0.7, y + f.size + 2], fill=(0, 0, 0))
        d.text((x + 2, y), f'#{i}', fill=COLOURS[(i - 1) % len(COLOURS)], font=f)
    return out


def _grow2(m, n=2):
    g = m.copy()
    for _ in range(n):
        g = g | np.roll(g, 1, 0) | np.roll(g, -1, 0) | np.roll(g, 1, 1) | np.roll(g, -1, 1)
    return g


def _tilt(mask):
    """Angle of the mask's long axis in degrees (0 = horizontal, +ve = right end up), and its elongation."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None, None
    c = np.cov(np.stack([xs - xs.mean(), ys - ys.mean()]))
    w, v = np.linalg.eigh(c)
    major = v[:, 1]
    ang = math.degrees(math.atan2(-major[1], major[0]))
    ang = (ang + 90) % 180 - 90
    elong = float(math.sqrt(w[1] / max(w[0], 1e-6)))
    return (round(ang, 1) if elong >= 1.5 else None), round(elong, 2)     # no long axis: tilt undefined


def _crop(img, box, size=320, pad=0.15):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, y0 = max(0, x0 - w * pad), max(0, y0 - h * pad)
    x1, y1 = min(img.width, x1 + w * pad), min(img.height, y1 + h * pad)
    c = img.crop((int(x0), int(y0), int(max(x0 + 2, x1)), int(max(y0 + 2, y1))))
    s = size / max(c.width, c.height)
    return c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.LANCZOS), round(s, 1)


DEPTH_STOPS = [(0.0, (20, 20, 90)), (0.15, (40, 70, 200)), (0.35, (0, 190, 220)), (0.6, (240, 230, 40)),
               (0.8, (255, 140, 0)), (1.0, (220, 20, 20))]       # far = dark blue ... near = red


def _colour(v):
    """values 0..1 (1 = near) -> RGB uint8, piecewise-linear through DEPTH_STOPS."""
    xs = np.array([s[0] for s in DEPTH_STOPS])
    out = np.empty(v.shape + (3,), np.uint8)
    for c in range(3):
        out[..., c] = np.interp(v, xs, [s[1][c] for s in DEPTH_STOPS]).astype(np.uint8)
    return out


def _heatmap(img, disp, masks, ids, boxes, labels):
    """Frame and its depth map side by side, the same numbered outlines on both, with a near/far colour bar."""
    lo, hi = np.percentile(disp, 1), np.percentile(disp, 99)
    v = np.clip((disp - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.5      # sqrt: spreads the middle distance apart
    depth = Image.fromarray(_colour(v))
    left, right = _paint(img, masks, ids, boxes), _paint(depth, masks, ids, boxes)
    w, h = img.width, img.height
    bar_h, pad = 40, 30
    out = Image.new('RGB', (2 * w, h + pad + bar_h + 60), (16, 16, 16))
    out.paste(left, (0, pad))
    out.paste(right, (w, pad))
    d = ImageDraw.Draw(out)
    f = media._font(max(14, w // 60))
    d.text((6, 4), 'frame', fill=(230, 230, 230), font=f)
    d.text((w + 6, 4), 'depth (red = near, blue = far; same numbers as on the frame)', fill=(230, 230, 230), font=f)
    ramp = _colour(np.linspace(1, 0, w)[None, :].repeat(bar_h // 2, 0))
    out.paste(Image.fromarray(ramp), (w, h + pad + 8))
    d.text((w + 4, h + pad + 8 + bar_h // 2 + 2), 'near', fill=(230, 230, 230), font=f)
    d.text((2 * w - 60, h + pad + 8 + bar_h // 2 + 2), 'far', fill=(230, 230, 230), font=f)
    d.text((6, h + pad + bar_h + 26), '  '.join(labels)[:400], fill=(255, 220, 0), font=f)
    return out


DEPTH_SCALE = ('nearness = relative inverse depth on this one frame, rescaled so 1.0 = the nearest 1% of the frame '
               '(usually the foreground ground) and 0.0 = the farthest 1% (sky or horizon). Things in the middle '
               'distance often score 0.03-0.3: compare objects with each other, not with 1. Higher = nearer.')


def _compare(ratio):
    if ratio is None:
        return None
    if ratio > 2.0:
        return 'much nearer'
    if ratio > 1.33:
        return 'nearer'
    if ratio >= 0.75:
        return 'similar depth'
    if ratio >= 0.5:
        return 'farther'
    return 'much farther'


def preload():
    import torch  # noqa: F401
    from transformers import Sam3Model, Sam3Processor, Sam3VideoModel, Sam3VideoProcessor
    dev, dtype = _dev()
    media.cached_model(('sam3', MODEL, dev), lambda: (
        Sam3Processor.from_pretrained(MODEL), Sam3Model.from_pretrained(MODEL, dtype=dtype).to(dev).eval()))
    media.cached_model(('sam3video', MODEL, dev), lambda: (
        Sam3VideoProcessor.from_pretrained(MODEL), Sam3VideoModel.from_pretrained(MODEL, dtype=dtype).to(dev).eval()))


def at_frame(video, texts, t, threshold=0.4, ref=None, max_width=1600):
    """Every instance of each description on one frame, measured on the SAME depth map so they can be compared."""
    import torch
    from transformers import Sam3Model, Sam3Processor
    texts = [texts] if isinstance(texts, str) else list(texts)
    if not 1 <= len(texts) <= 4:
        raise SystemExit('Give 1..4 descriptions')
    info = media.probe(video)
    img = media.frame_at(video, t, width=max_width, info=info)
    scale = info['width'] / img.width
    dev, dtype = _dev()
    proc, model = media.cached_model(('sam3', MODEL, dev), lambda: (
        Sam3Processor.from_pretrained(MODEL), Sam3Model.from_pretrained(MODEL, dtype=dtype).to(dev).eval()))
    found = []                                   # (text, mask, box, score)
    for text in texts:
        inputs = proc(images=img, text=text, return_tensors='pt').to(dev)
        inputs = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
        r = proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=0.5,
                                                    target_sizes=[img.size[::-1]])[0]
        order = np.argsort(-r['scores'].float().cpu().numpy())[:MAX_INSTANCES]
        found += [(text, r['masks'][i].cpu().numpy().astype(bool), [float(v) for v in r['boxes'][i].float().cpu().numpy()],
                   float(r['scores'][i])) for i in order]
    missing = [x for x in texts if not any(f[0] == x for f in found)]
    if not found:
        return dict(command='objects', text=texts, seconds=round(t, 2), instances=[], NOT_FOUND=missing,
                    note=f'Nothing found above score {threshold}; try other words or a lower --threshold.')
    disp = measure.disparity(img)
    near = measure._near(disp) if disp is not None else None
    same = {}                                        # instance found under two descriptions: one object
    for i, (ti, mi, _, _) in enumerate(found):
        for j in range(i):
            tj, mj = found[j][0], found[j][1]
            if ti != tj:
                inter = float((mi & mj).sum())
                if inter / max(1.0, float(min(mi.sum(), mj.sum()))) > 0.8:
                    same[i + 1] = j + 1
                    break
    rows = []
    for n, (text, m, b, s) in enumerate(found, 1):
        ys, xs = np.nonzero(m)
        ang, elong = _tilt(m)
        row = dict(id=n, what=text + (f' (same object as #{same[n]})' if n in same else ''), score=round(s, 2),
                   box=[round(v * scale) for v in b],
                   width_px=round((b[2] - b[0]) * scale), height_px=round((b[3] - b[1]) * scale),
                   centre=[round(float(xs.mean()) * scale), round(float(ys.mean()) * scale)] if len(xs) else None,
                   ground_contact_row=round(float(ys.max()) * scale) if len(ys) else None,
                   mask_area_px=int(m.sum() * scale * scale), tilt_deg=ang, elongation=elong)
        if len(xs):
            fx = float(xs.mean()) / img.width
            row['image_position'] = 'left' if fx < 1 / 3 else 'right' if fx > 2 / 3 else 'centre'
        if near and m.any():
            row['nearness'] = near(np.median(disp[m]))
            row['_disp'] = float(np.median(disp[m]))
        rows.append(row)
    ids = [r['id'] for r in rows]
    overlay = media.save(_paint(img, [f[1] for f in found], ids, [f[2] for f in found]), f'objects_{t:.0f}.jpg')
    crops = [_crop(img, f[2]) for f in found]
    sheet = media.save(media.sheet([c for c, _ in crops], [f'#{r["id"]} {r["what"][:14]} x{s}' for r, (_, s) in
                                                           zip(rows, crops)], 5,
                                   f'at {t:.2f}s: each instance enlarged', None), f'objects_{t:.0f}_crops.jpg')
    res = dict(command='objects', text=texts, seconds=round(t, 2), images=[overlay, sheet])
    if near:
        # reference: --ref "<description>" (its first instance) or --ref <id>; default: the first description's best
        # instance (if that description found nothing, the first instance found, and the output says so)
        rid = rows[0]['id']
        if ref is not None:
            if str(ref).isdigit() and any(r['id'] == int(ref) for r in rows):
                rid = int(ref)
            else:
                match = [r for r in rows if r['what'] == ref]
                if not match:
                    raise SystemExit(f'--ref {ref!r} is neither an id nor one of the descriptions that was found')
                rid = match[0]['id']
        rd = next(r for r in rows if r['id'] == rid).get('_disp')
        for r in rows:
            if r['id'] != rid and rd and '_disp' in r:
                ratio = r['_disp'] / rd
                r['vs_reference'] = f'{_compare(ratio)} ({ratio:.2f}x)'
        ordered = sorted(rows, key=lambda r: -r.get('_disp', -1))
        ref_row = next(r for r in rows if r['id'] == rid)
        res['images'].append(media.save(_heatmap(img, disp, [f[1] for f in found], ids, [f[2] for f in found],
                                                 [f"#{r['id']} {r['what'][:16]}" for r in rows[:12]]),
                                        f'objects_{t:.0f}_depth.jpg'))
    metric_lines, scale_lines = None, []
    pm = metric.point_map(img)
    if pm is not None:
        pts, valid = pm
        objp = {r['id']: metric.object_points(pts, valid, f[1]) for r, f in zip(rows, found)}
        sums = {i: metric.summary(p) for i, p in objp.items() if p is not None}
        plane = metric.ground_plane(pts, valid)
        rest = {}
        if plane is not None:
            for i, p in objp.items():
                if p is not None:
                    b = metric.base_height(p[1], plane)
                    rest[i] = ('on the ground' if b < 0.5 else f'base {b:.1f} m above the ground (resting on something)')
        for r, f in zip(rows, found):
            hid = metric.base_hidden(pts, valid, f[1])
            # most of the lower edge hidden: what it stands on is not visible, so do not report a support
            if hid is not None and hid > 0.5:
                rest[r['id']] = (f'LOWER EDGE HIDDEN on {int(round(100 * hid))}% of its width (nearer things or the '
                                 'frame edge cover it): what it stands on - wheels, legs, a stand, people - is not '
                                 'visible here, so its support is NOT measured; look at other moments where its base '
                                 'shows')
        foot = {i: metric.footprint(p[1], plane) for i, p in objp.items() if p is not None}
        masks_by_id = {r['id']: f[1] for r, f in zip(rows, found)}
        for r in rows:
            if r['id'] in sums:
                sm = sums[r['id']]
                r['metric'] = dict(x_m=round(sm['x'], 2), z_m=round(sm['z'], 2), height_m=round(sm['height'], 2),
                                   distance_from_camera_m=round(sm['range'], 1))
                if foot.get(r['id']):
                    r['metric']['footprint_m'] = [round(foot[r['id']][0], 2), round(foot[r['id']][1], 2)]
        mrid = rid if near else rows[0]['id']
        if mrid in sums:
            rs = sums[mrid]
            mref = next(r for r in rows if r['id'] == mrid)
            metric_lines = [f"#{mrid} {mref['what']} [{mref.get('image_position', '?')}] (REFERENCE): height "
                            f"{rs['height']:.1f} m, {rs['range']:.0f} m from the camera"
                            + (f"; footprint {foot[mrid][0]:.1f} m long x {foot[mrid][1]:.1f} m wide" if foot.get(mrid) else '')
                            + (f"; {rest[mrid]}" if mrid in rest else '')]
            others = []
            for r in rows:
                if r['id'] == mrid or r['id'] not in sums:
                    continue
                gap = metric.closest_gap(objp[r['id']][0], objp[mrid][0])
                side, depth = metric.relation(sums[r['id']], rs)
                # second opinion on nearer/farther from an independent model (Depth Anything, relative depth)
                check = ''
                da, dr = r.get('_disp'), mref.get('_disp')
                if da and dr:
                    m_far = sums[r['id']]['range'] > rs['range'] * 1.1
                    m_near = sums[r['id']]['range'] < rs['range'] * 0.9
                    d_far, d_near = da / dr < 0.8, da / dr > 1.25
                    if m_far or m_near:
                        agree = (m_far and d_far) or (m_near and d_near)
                        check = ('; Depth Anything agrees it is ' + ('farther' if m_far else 'nearer')) if agree else \
                                ('; Depth Anything does not confirm (check the depth image)')
                others.append((gap, f"#{r['id']} {r['what']} [{r.get('image_position', '?')}]: {side} and {depth} "
                                    f"#{mrid}; closest ground gap {gap:.1f} m; height {sums[r['id']]['height']:.1f} m"
                                    + (f"; footprint {foot[r['id']][0]:.1f} m long x {foot[r['id']][1]:.1f} m wide"
                                       if foot.get(r['id']) else '')
                                    + (f"; {rest[r['id']]}" if r['id'] in rest else '') + check))
                r['metric']['closest_gap_to_reference_m'] = round(gap, 2)
            metric_lines += [line for _, line in sorted(others)]
            # Things that touch in the picture but are far apart in depth: say why (a distant, narrow view).
            flat = []
            rb = mref['box'] if 'box' in mref else None
            for r in rows:
                if r['id'] == mrid or r['id'] not in sums or rb is None:
                    continue
                b = r['box']
                hgap = max(0, max(b[0], rb[0]) - min(b[2], rb[2]))
                vover = min(b[3], rb[3]) - max(b[1], rb[1])
                # far apart in 3D = the closest ground gap between the two objects' surfaces is large (a trailer on
                # a road has a gap near zero even if the road's middle is far away)
                dz = metric.closest_gap(objp[r['id']][0], objp[mrid][0])
                size = max(rs['height'], sums[r['id']]['height'], 2.0)
                # only when the independent depth model (Depth Anything) agrees on the direction
                da, dr = r.get('_disp'), mref.get('_disp')
                farther = sums[r['id']]['z'] > rs['z']
                agrees = bool(da and dr) and ((da / dr < 0.8) if farther else (da / dr > 1.25))
                if hgap < 0.03 * info['width'] and vover > 0 and dz > max(10.0, 3 * size) and agrees:
                    why = (f" Seen from {rs['range']:.0f} m away, differences in depth shrink in the picture, so things "
                           "far apart in depth can look adjacent; ground rows and apparent sizes do not show it"
                           if rs['range'] > 25 else '')
                    flat.append(f"#{mrid} and #{r['id']} look side by side in the picture, but their closest surfaces are "
                                f"{dz:.0f} m apart, #{r['id']} {'farther from' if farther else 'nearer to'} the camera "
                                "(both depth models agree)." + why)
            if len(metric_lines) > 14:
                extra = len(metric_lines) - 14
                metric_lines = metric_lines[:14] + [f'... {extra} more in the details file']
            metric_lines += ['LOOKS ADJACENT BUT IS NOT: ' + f for f in flat[:4]]    # always kept, and last
        scale_lines = metric.scale_check([(r['id'], r['what'], sums[r['id']]['height']) for r in rows
                                          if r['id'] in sums])
        if plane is not None:
            scale_lines.append(f'ground plane found; camera pitched {metric.camera_pitch_deg(plane):.0f} deg '
                               f'{"down" if metric.camera_pitch_deg(plane) >= 0 else "up"}')
        mapped = [(r['id'], r['what'], objp[r['id']][0]) for r in rows if objp.get(r['id']) is not None]
        if mapped:
            res['images'].append(media.save(metric.top_down(mapped, COLOURS), f'objects_{t:.0f}_topdown.jpg'))
    for r in rows:
        r.pop('_disp', None)
    # Full per-instance details go to a file; stdout stays short with the decisive lines LAST (agents read the tail).
    details = media.save_json(dict(command='objects', text=texts, seconds=round(t, 2), instances=rows),
                              f'objects_{t:.0f}.json')
    res['instances'] = [f"#{r['id']} {r['what']} (score {r['score']}): box {r['box']}, "
                        f"ground-contact row {r['ground_contact_row']}" + (f", tilt {r['tilt_deg']} deg"
                                                                           if r['tilt_deg'] is not None else '')
                        for r in rows]
    res['details_file'] = details
    res['note'] = ('Footprint = length x width on the ground of the visible part: a partly hidden or cut-off object, a '
                   'road seen only in part, or a vehicle seen nose-on (only its front is visible) measures shorter '
                   'than it is - measure lengths from a side view. '
                   'Check the numbered overlay, the depth image and the top-down map: the model can miss instances or '
                   'include wrong ones. [left/centre/right] is where each instance is in the image. The relative depth '
                   'table says nearer/farther from the camera; the metric 3D table says how many metres apart things '
                   'are on the ground (sideways and in depth) and how tall they are.')
    if near:
        res['depth_scale'] = DEPTH_SCALE
        res['reference'] = f"#{rid} {ref_row['what']}"
        res['depth_table_nearest_first'] = [
            f"#{r['id']} {r['what']} [{r.get('image_position', '?')}]: nearness {r.get('nearness')} - "
            + ('REFERENCE' if r['id'] == rid else r.get('vs_reference', '?')) for r in ordered]
    if metric_lines:
        res['metric_limits'] = metric.LIMITS
        if scale_lines:
            res['scale_check'] = scale_lines + ['(a full-height object that is partly hidden or cut off by the frame '
                                                'measures smaller)']
        res['metric_3d_table_closest_first'] = metric_lines
    if missing:
        res['NOT_FOUND'] = [f'"{m}": no instance found, so it is NOT in the table; try simpler or more common words '
                            f'(e.g. "crane", "vehicle", "person") or a lower --threshold' for m in missing]
        if near and ref is None and ref_row['what'] != texts[0]:
            res['NOT_FOUND'].append(f'The reference is #{rid} {ref_row["what"]} because "{texts[0]}" was not found.')
    return res


def _signal(values, k=5):
    """(range of the running median, jitter = median absolute deviation from it). A change counts as real when the
    smoothed range is well above the jitter, so no size or angle threshold is needed."""
    v = np.asarray(values, float)
    if len(v) < 3:
        return float(np.ptp(v)) if len(v) else 0.0, 0.0
    k = min(k, len(v) if len(v) % 2 else len(v) - 1)
    pad = np.pad(v, k // 2, mode='edge')
    med = np.array([np.median(pad[i:i + k]) for i in range(len(v))])
    return float(np.ptp(med)), float(np.median(np.abs(v - med)))


def track(video, text, start, end, fps=None, threshold=0.4, width=960):
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    info = media.probe(video)
    start, end = max(0.0, start), min(end, info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    fps = fps or min(8.0, max(1.0, 48 / (end - start)))
    if (end - start) * fps > MAX_TRACK_FRAMES:
        raise SystemExit(f'{int((end - start) * fps)} frames; at most {MAX_TRACK_FRAMES} (narrow the window or '
                         f'lower --fps)')
    times, frames = [], []
    for t, arr in media.frames_at_rate(video, start, end, fps, width=width, info=info):
        times.append(t)
        frames.append(Image.fromarray(arr))
    if len(frames) < 2:
        raise SystemExit('Window too short to track; use --at')
    scale = info['width'] / frames[0].width
    # camera motion: cumulative whole-frame shift between consecutive frames (source px)
    grey = [np.asarray(f.convert('L').resize((192, max(2, round(192 * f.height / f.width)))), np.float32) for f in frames]
    k = frames[0].width / 192 * scale
    cam = [(0.0, 0.0)]
    for a, b in zip(grey, grey[1:]):
        dy, dx = _shift(b, a)
        cam.append((cam[-1][0] + dx * k, cam[-1][1] + dy * k))
    dev, dtype = _dev()
    proc, model = media.cached_model(('sam3video', MODEL, dev), lambda: (
        Sam3VideoProcessor.from_pretrained(MODEL), Sam3VideoModel.from_pretrained(MODEL, dtype=dtype).to(dev).eval()))
    session = proc.init_video_session(video=frames, inference_device=dev, processing_device='cpu',
                                      video_storage_device='cpu', dtype=dtype)
    session = proc.add_text_prompt(inference_session=session, text=text)
    per = {}                       # obj id -> list of (frame index, box, mask, score)
    with torch.no_grad():
        for out in model.propagate_in_video_iterator(inference_session=session, max_frame_num_to_track=len(frames)):
            r = proc.postprocess_outputs(session, out)
            for j, oid in enumerate(r['object_ids']):
                s = float(r['scores'][j])
                if s < threshold:
                    continue
                per.setdefault(int(oid), []).append((int(out.frame_idx), r['boxes'][j].float().cpu().numpy(),
                                                     r['masks'][j].cpu().numpy().astype(bool), s))
    del session
    if not per:
        return dict(command='objects', text=text, window=[round(start, 2), round(end, 2)], tracks=[],
                    note=f'No "{text}" found; try other words, --at on a frame where it is visible, or a lower '
                         f'--threshold.')
    ranked = sorted(per.items(), key=lambda kv: (-len(kv[1]), -np.mean([x[3] for x in kv[1]])))[:MAX_INSTANCES]
    renum = {oid: n for n, (oid, _) in enumerate(ranked, 1)}
    tracks = []
    for oid, obs in ranked:
        obs.sort(key=lambda x: x[0])
        pts = []
        for fi, b, m, s in obs:
            ys, xs = np.nonzero(m)
            if not len(xs):
                continue
            ang, _ = _tilt(m)
            cx, cy = float(xs.mean()) * scale, float(ys.mean()) * scale
            pts.append(dict(t=round(times[fi], 2), x=round(cx), y=round(cy),
                            x_scene=round(cx - cam[fi][0]), y_scene=round(cy - cam[fi][1]),
                            h=round(float(b[3] - b[1]) * scale), tilt=ang,
                            length=float(np.hypot(b[2] - b[0], b[3] - b[1]))))   # in the tracked frame's pixels
        if not pts:
            continue
        hs = [p['h'] for p in pts]
        tilts = [p['tilt'] for p in pts if p['tilt'] is not None]
        lengths = [p['length'] for p in pts if p['tilt'] is not None]
        ang_res = float(np.degrees(2.0 / max(8.0, float(np.median(lengths))))) if lengths else 0.0
        step = max(1, len(pts) // 12)
        tracks.append(dict(
            id=renum[oid], frames_seen=len(pts), first_s=pts[0]['t'], last_s=pts[-1]['t'],
            moved_in_scene_px=[pts[-1]['x_scene'] - pts[0]['x_scene'], pts[-1]['y_scene'] - pts[0]['y_scene']],
            moved_in_image_px=[pts[-1]['x'] - pts[0]['x'], pts[-1]['y'] - pts[0]['y']],
            box_height_px=dict(first=hs[0], min=min(hs), max=max(hs), last=hs[-1],
                               min_at_s=pts[int(np.argmin(hs))]['t']),
            # angle resolution of an outline L px long: a one-pixel shift at one end turns it by about 2/L radians
            tilt_deg=dict(first=tilts[0], min=min(tilts), max=max(tilts), last=tilts[-1],
                          swing=round(_signal(tilts)[0], 1),
                          jitter=round(max(_signal(tilts)[1], ang_res), 1)) if tilts else None,
            motion_px=dict(range=round(_signal([p['x_scene'] for p in pts])[0] + _signal([p['y_scene'] for p in pts])[0]),
                           jitter=round(_signal([p['x_scene'] for p in pts])[1] + _signal([p['y_scene'] for p in pts])[1], 1)),
            path=[{k: p[k] for k in ('t', 'x_scene', 'y_scene', 'h', 'tilt')} for p in pts[::step]]))
    # images: numbered overlays over time, a crop strip per track, a motion plot
    pick = sorted(set(np.linspace(0, len(frames) - 1, min(12, len(frames))).astype(int)))
    tiles = []
    for fi in pick:
        ms, ids, bs = [], [], []
        for oid, obs in ranked:
            for f2, b, m, s in obs:
                if f2 == fi:
                    ms.append(m); ids.append(renum[oid]); bs.append([float(v) for v in b])
        tiles.append(_paint(frames[fi], ms, ids, bs))
    images = [media.save(media.sheet(tiles, [f'{times[i]:.2f}s' for i in pick], 4,
                                     f'"{text}" tracked {start:.1f}-{end:.1f}s at {fps:.1f} fps (numbered)', 480),
                         f'objects_track_{start:.0f}_{end:.0f}.jpg')]
    for oid, obs in ranked[:6]:
        sel = obs[::max(1, len(obs) // 12)][:12]
        crops = [_crop(frames[fi], [float(v) for v in b], 240) for fi, b, m, s in sel]
        images.append(media.save(media.sheet([c for c, _ in crops], [f'{times[fi]:.2f}s' for fi, *_ in sel], 6,
                                             f'#{renum[oid]} over time (enlarged)', None),
                                 f'objects_track_{renum[oid]}.jpg'))
    images.append(media.save(_plot(tracks, start, end), f'objects_motion_{start:.0f}_{end:.0f}.jpg'))
    # One compact line per track (every candidate visible side by side), with the full paths in a details file.
    W = info['width']
    pos = lambda x: 'left' if x < W / 3 else ('right' if x > 2 * W / 3 else 'centre')
    lines = []
    for tr in tracks:
        p0 = tr['path'][0]
        mv = tr['moved_in_scene_px']
        hb = tr['box_height_px']
        tl = tr['tilt_deg']
        lines.append(f"#{tr['id']} [{pos(p0['x_scene'])}, x {p0['x_scene']}, y {p0['y_scene']}]: seen {tr['first_s']}-"
                     f"{tr['last_s']}s in {tr['frames_seen']} frames; moved {mv[0]:+d},{mv[1]:+d} px (pans removed); "
                     f"box height {hb['first']}->{hb['last']} px (min {hb['min']} at {hb['min_at_s']}s, max {hb['max']})"
                     + (f"; tilt {tl['first']}->{tl['last']} deg (min {tl['min']}, max {tl['max']}; smoothed swing "
                        f"{tl['swing']} vs measurement noise {tl['jitter']})" if tl else '; tilt undefined (no long axis)'))
    flags = []
    clear = lambda ch, jit: ch > 3 * max(jit, 0.1)          # well above the track's own measurement noise
    tilting = [tr for tr in tracks if tr['tilt_deg'] and clear(tr['tilt_deg']['swing'], tr['tilt_deg']['jitter'])]
    # pan removal is measured on 192-px-wide frames: each step is uncertain by about one of those pixels (W/192 source
    # px), accumulating like a random walk over the steps - movement must exceed that as well as the track's jitter
    pan_res = (info['width'] / 192) * float(np.sqrt(max(1, len(frames) - 1)))
    moving = [tr for tr in tracks if clear(tr['motion_px']['range'], max(tr['motion_px']['jitter'], pan_res))]
    flags.append('tilt changes clearly above measurement noise: ' + (', '.join(
        f"#{tr['id']} (swing {tr['tilt_deg']['swing']} deg vs noise {tr['tilt_deg']['jitter']})"
        for tr in sorted(tilting, key=lambda tr: -tr['tilt_deg']['swing'])) or 'none'))
    flags.append(f'movement clearly above measurement noise (pan-removal uncertainty about {pan_res:.0f} px here): ' + (', '.join(
        f"#{tr['id']} ({tr['motion_px']['range']} px vs noise {tr['motion_px']['jitter']})"
        for tr in sorted(moving, key=lambda tr: -tr['motion_px']['range'])) or 'none'))
    details = media.save_json(dict(command='objects', text=text, window=[round(start, 2), round(end, 2)],
                                   tracks=tracks), f'objects_track_{start:.0f}_{end:.0f}.json')
    return dict(command='objects', text=text, window=[round(start, 2), round(end, 2)], fps=round(fps, 2),
                image_content_shift_px=[round(cam[-1][0]), round(cam[-1][1])], images=images, details_file=details,
                note='Every track is one line below; match the one the question means by its position (check the '
                     'numbered overlay). A change is "clearly above measurement noise" when it is more than 3 times the '
                     'track\'s noise: its own frame-to-frame jitter, and at least the angle a one-pixel outline error '
                     'makes for an object that size (small objects measure angles coarsely). A mask that jumps to a '
                     'neighbouring object also shows as a large change: check the overlay. '
                     'numbered overlay). x/y: source pixels at its first appearance. Movement removes whole-frame '
                     'camera shift (pans), not zoom or parallax. Box height: a drop can be crouching, bending or '
                     'moving away. Tilt = long axis of the mask (0 = horizontal, + = right end up). Per-frame paths '
                     'are in the details file. Brief swings need a dense window (narrow --start/--end, --fps 10).',
                most_changing=flags, tracks=lines)


def _plot(tracks, start, end, W=1200, H=420):
    img = Image.new('RGB', (W, H), (16, 16, 16))
    d = ImageDraw.Draw(img)
    f = media._font(13)
    panels = [('x in scene (px)', 'x_scene'), ('box height (px)', 'h'), ('tilt (deg)', 'tilt')]
    ph = (H - 30) // 3
    span = max(end - start, 1e-6)
    for p, (title, key) in enumerate(panels):
        top = 20 + p * ph
        vals = [q[key] for tr in tracks for q in tr['path'] if q.get(key) is not None]
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        hi = hi if hi > lo else lo + 1
        d.text((6, top), title, fill=(200, 200, 200), font=f)
        X = lambda t: 60 + (t - start) / span * (W - 70)
        Y = lambda v: top + 16 + (1 - (v - lo) / (hi - lo)) * (ph - 26)
        for tr in tracks:
            pts = [(X(q['t']), Y(q[key])) for q in tr['path'] if q.get(key) is not None]
            col = COLOURS[(tr['id'] - 1) % len(COLOURS)]
            if len(pts) > 1:
                d.line(pts, fill=col, width=2)
            if pts:
                d.text(pts[-1], f"#{tr['id']}", fill=col, font=f)
    d.text((W - 160, H - 16), f'{start:.1f}s ... {end:.1f}s', fill=(160, 160, 160), font=f)
    return img
