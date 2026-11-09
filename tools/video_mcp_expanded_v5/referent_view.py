"""v7 close-inspection tools for a referent the question names, from SAM3 text prompts.

video_referent_view: find every instance of a described object in a span and show each one large (tight crops
over time beside an outlined full frame), with its measured pixel extent. It is for the failure where the agent
looked at the right moment but judged a thin, small or partly hidden object from a sliver of the frame.

video_compare_extent: at one moment, measure two described objects along a chosen axis and report their ratio,
drawn on the frame. It is a 2D image measurement: objects at different depths or seen at an angle are not
comparable without care, and the result says so.

Both cut the requested span into a segment (SAM3 loads a whole video, at most 600 s), run SAM3 on it with the
agent's text, wait for it, and read its masks. Frame numbers and times are reported on the SOURCE video.
They return evidence images and measurements to check, never an answer."""
import io
import os
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from segments import cut_segment

MAX_INSTANCES = 4
MAX_COLUMNS = 8
TILE = 300
COLOURS = [(255, 64, 64), (64, 160, 255), (64, 220, 96), (255, 200, 40)]
LIMITATION = ('SAM3 finds what matches the text, which may include look-alikes or miss a thin, small or occluded '
              'object; check the outlines against the clean crops. Extents are 2D pixel lengths in this image: '
              'parts hidden behind other objects are not counted, and objects at different depths or angles are '
              'not directly comparable.')


def _segment_and_sam3(server, inspector, video_path, prompts, start_seconds, end_seconds):
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    if not 0 <= start_seconds < end_seconds:
        raise ValueError('Give start_seconds < end_seconds')
    start = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - start_seconds))
    end = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - end_seconds))
    if end <= start:
        end = min(len(elapsed) - 1, start + 1)
    segment = cut_segment(inspector, video_path, start, end)
    job = server.sam3_jobs.submit(segment['segment_path'], prompts, None, 0, prompts[0][:60], None, 0.4)
    if job['status'] in {'queued', 'running', 'unknown', 'building'}:
        job = server.sam3_jobs.wait_for_result(job['request_id'], max(server.sam3_wait_seconds, 1800))
    if job['status'] != 'complete' or not job.get('results_path'):
        raise RuntimeError(f"SAM3 did not complete ({job.get('status')}); try sam3_status with request_id "
                           f"{job.get('request_id')}, or a shorter span")
    return segment, job['results_path'], video


def _mask_extent(mask):
    """Length and width of a mask along its own principal axes, its centre, box and axis direction."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return None
    pts = np.stack([xs, ys], 1).astype(float)
    centre = pts.mean(0)
    cov = np.cov((pts - centre).T)
    values, vectors = np.linalg.eigh(cov)
    major = vectors[:, int(np.argmax(values))]
    minor = np.array([-major[1], major[0]])
    proj_major, proj_minor = (pts - centre) @ major, (pts - centre) @ minor
    return dict(length_px=round(float(proj_major.max() - proj_major.min()), 1),
                width_px=round(float(proj_minor.max() - proj_minor.min()), 1),
                box=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                centre=[round(float(centre[0]), 1), round(float(centre[1]), 1)],
                axis=[round(float(major[0]), 3), round(float(major[1]), 3)],
                area_px=int(len(xs)))


def _extent_along(mask, direction):
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return None
    proj = np.stack([xs, ys], 1).astype(float) @ np.asarray(direction, float)
    return float(proj.max() - proj.min())


def _instances(workspace, results_path, seg_indices):
    """Per sampled segment frame: {track_id: (mask, score)} from SAM3's saved masks."""
    root = (Path(workspace) / results_path).resolve(strict=True)
    out = {}
    for i in seg_indices:
        path = root / 'masks' / f'{i:06d}.npz'
        if not path.is_file():
            continue
        data = np.load(path)
        ids = data['track_ids'] if 'track_ids' in data else [str(o) for o in data['object_ids']]
        out[i] = {str(t): (data['masks'][k], float(data['scores'][k])) for k, t in enumerate(ids)}
    return out


def _outline(draw, mask, colour, scale=1.0, offset=(0, 0), width=3):
    edge = mask & ~np.pad(mask, 1, mode='edge')[2:, 1:-1] | mask & ~np.pad(mask, 1, mode='edge')[:-2, 1:-1] \
        | mask & ~np.pad(mask, 1, mode='edge')[1:-1, 2:] | mask & ~np.pad(mask, 1, mode='edge')[1:-1, :-2]
    ys, xs = np.nonzero(edge)
    step = max(1, len(xs) // 4000)
    for x, y in zip(xs[::step], ys[::step]):
        px, py = (x - offset[0]) * scale, (y - offset[1]) * scale
        draw.rectangle([px - width / 2, py - width / 2, px + width / 2, py + width / 2], fill=colour)


def _jpeg(image):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=88)
    return buffer.getvalue()


def referent_view(server, inspector, evidence, decode, video_path, text, start_seconds, end_seconds, fps=2):
    segment, results_path, source = _segment_and_sam3(server, inspector, video_path, [text], start_seconds,
                                                      end_seconds)
    seg_video = inspector._load(segment['segment_path'])
    n = seg_video['frame_count']
    step = max(1, round((n / max(seg_video['elapsed'][-1], 1e-6)) / max(fps, 0.1)))
    sampled = list(range(0, n, step))
    found = _instances(inspector.workspace, results_path, sampled)
    seen = {}
    for i, objs in found.items():
        for track, (mask, score) in objs.items():
            if mask.any():
                seen.setdefault(track, []).append(i)
    tracks = sorted(seen, key=lambda t: -len(seen[t]))[:MAX_INSTANCES]
    offset = segment['source_start_frame']
    summary = dict(text=text, results_path=results_path, segment=segment['segment_path'],
                   span_seconds=[round(source['elapsed'][offset], 3),
                                 round(source['elapsed'][segment['source_end_frame']], 3)],
                   instances_found=len(seen), limitation=LIMITATION, instances=[])
    if not tracks:
        summary['note'] = ('SAM3 found nothing matching this text in the span. Rephrase the description (shorter, '
                           'the object class plus one distinguishing word), widen the span, or inspect by eye.')
        return summary, None, None, None
    columns = {t: [seen[t][round(k * (len(seen[t]) - 1) / max(1, min(MAX_COLUMNS, len(seen[t])) - 1))]
                   for k in range(min(MAX_COLUMNS, len(seen[t])))] for t in tracks}
    need = sorted({i for t in tracks for i in columns[t]})
    frames = decode(seg_video, need)
    sheet = Image.new('RGB', (TILE * MAX_COLUMNS, (TILE + 22) * len(tracks)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    best = (None, -1)
    for row, track in enumerate(tracks):
        colour = COLOURS[row % len(COLOURS)]
        lengths = []
        for col, i in enumerate(columns[track]):
            mask = found[i][track][0]
            ext = _mask_extent(mask)
            if ext is None:
                continue
            lengths.append(ext['length_px'])
            x0, y0, x1, y1 = ext['box']
            pad = int(0.3 * max(x1 - x0, y1 - y0, 16))
            box = (max(0, x0 - pad), max(0, y0 - pad), min(seg_video['width'], x1 + pad), min(seg_video['height'], y1 + pad))
            crop = frames[i].crop(box)
            scale = min(TILE / crop.width, TILE / crop.height)
            tile = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))))
            tdraw = ImageDraw.Draw(tile)
            _outline(tdraw, mask[box[1]:box[3], box[0]:box[2]], colour, scale, width=2)
            sheet.paste(tile, (col * TILE, row * (TILE + 22) + 22))
            source_index = offset + i
            draw.text((col * TILE + 4, row * (TILE + 22) + 4),
                      f"{track} {source['elapsed'][source_index]:.1f}s  len {ext['length_px']:.0f}px x{scale:.1f}",
                      fill=colour)
            if ext['area_px'] > best[1]:
                best = (i, ext['area_px'])
        summary['instances'].append(dict(
            track_id=track, colour_rgb=list(colour), frames_with_mask=len(seen[track]),
            first_seconds=round(source['elapsed'][offset + seen[track][0]], 3),
            last_seconds=round(source['elapsed'][offset + seen[track][-1]], 3),
            length_px_max=max(lengths) if lengths else None,
            length_px_median=float(np.median(lengths)) if lengths else None))
    overview_index = best[0]
    full = frames[overview_index].copy()
    fdraw = ImageDraw.Draw(full)
    for row, track in enumerate(tracks):
        if track in found.get(overview_index, {}):
            _outline(fdraw, found[overview_index][track][0], COLOURS[row % len(COLOURS)], width=3)
    if full.width > 1280:
        full = full.resize((1280, round(full.height * 1280 / full.width)))
    meta = lambda idxs: dict(frames=[dict(frame_index=offset + i, seconds=source['elapsed'][offset + i]) for i in idxs],
                             results_path=results_path)
    sheet_meta = evidence.register(video_path, 'video_referent_view', meta(need), _jpeg(sheet))
    full_meta = evidence.register(video_path, 'video_referent_view', meta([overview_index]), _jpeg(full))
    summary['inspection_ids'] = [sheet_meta['inspection_id'], full_meta['inspection_id']]
    summary['overview_frame_seconds'] = round(source['elapsed'][offset + overview_index], 3)
    return summary, _jpeg(sheet), _jpeg(full), None


def compare_extent(server, inspector, evidence, decode, video_path, seconds, first, second, axis='major'):
    if axis not in {'major', 'horizontal', 'vertical', 'first_major'}:
        raise ValueError('axis must be major (each object along its own long axis), horizontal, vertical, or '
                         "first_major (both along the first object's long axis)")
    segment, results_path, source = _segment_and_sam3(server, inspector, video_path, [first, second],
                                                      max(0.0, seconds - 1.0), seconds + 1.0)
    seg_video = inspector._load(segment['segment_path'])
    offset = segment['source_start_frame']
    target = min(range(seg_video['frame_count']),
                 key=lambda i: abs(source['elapsed'][offset + i] - seconds))
    objs = _instances(inspector.workspace, results_path, [target]).get(target, {})
    picked = {}
    for prompt in (first, second):
        cands = [(t, m) for t, (m, s) in objs.items() if t.split(':')[0] == prompt and m.any()]
        if cands:
            picked[prompt] = max(cands, key=lambda c: c[1].sum())
    summary = dict(seconds=round(source['elapsed'][offset + target], 3), axis=axis, results_path=results_path,
                   limitation=LIMITATION,
                   instances_found={p: sum(1 for t in objs if t.split(':')[0] == p) for p in (first, second)})
    missing = [p for p in (first, second) if p not in picked]
    if missing:
        summary['note'] = (f'SAM3 found nothing for {missing} at this moment. Rephrase (object class plus one '
                           'distinguishing word) or choose a moment where both are visible.')
        return summary, None
    ext = {p: _mask_extent(picked[p][1]) for p in picked}
    if axis == 'major':
        length = {p: ext[p]['length_px'] for p in ext}
    else:
        direction = {'horizontal': (1, 0), 'vertical': (0, 1), 'first_major': ext[first]['axis']}[axis]
        length = {p: round(_extent_along(picked[p][1], direction), 1) for p in picked}
    summary['measurements'] = {p: dict(track_id=picked[p][0], extent_px=length[p], box=ext[p]['box'],
                                       major_length_px=ext[p]['length_px'], width_px=ext[p]['width_px'])
                               for p in picked}
    summary['ratio_first_to_second'] = round(length[first] / length[second], 3) if length[second] else None
    image = decode(seg_video, [target])[target].copy()
    draw = ImageDraw.Draw(image)
    for k, p in enumerate((first, second)):
        colour = COLOURS[k]
        _outline(draw, picked[p][1], colour, width=3)
        x0, y0, _, _ = ext[p]['box']
        draw.text((x0, max(0, y0 - 14)), f'{p}: {length[p]:.0f}px ({axis})', fill=colour)
    if image.width > 1280:
        image = image.resize((1280, round(image.height * 1280 / image.width)))
    meta = evidence.register(video_path, 'video_compare_extent',
                             dict(frames=[dict(frame_index=offset + target, seconds=source['elapsed'][offset + target])],
                                  results_path=results_path), _jpeg(image))
    summary['inspection_id'] = meta['inspection_id']
    return summary, _jpeg(image)


DEPTH_PYTHON = os.environ.get('VR_DEPTH_PYTHON', '/scratch/gpfs/KARTHIKN/dl3533/conda/envs/vstat/bin/python')
DEPTH_MODEL = os.environ.get('VR_DEPTH_MODEL', '/scratch/gpfs/KARTHIKN/dl3533/hf_cache/hub/models--depth-anything--'
                             'Depth-Anything-V2-Small-hf/snapshots/5426e4f0f36572d16453bbda7a8389317b1bef99')
DEPTH_LIMITATION = ('Relative depth from Depth Anything V2 Small on one frame: it orders things by distance within this '
                    'image and is not in metres. Nearness 0..1 is scaled to this frame (1 = nearest). Thin, reflective '
                    'or sky-adjacent objects can be mis-estimated; the ground-contact row (lowest row of an object on '
                    'level ground: lower in the image = nearer) is an independent check. Convert to metres with known '
                    'sizes of objects at the same depth.')


def _depth_map(inspector, frame_image, name):
    import subprocess
    folder = inspector.workspace / 'depth'
    folder.mkdir(exist_ok=True)
    png, npy = folder / f'{name}.png', folder / f'{name}.npy'
    if not npy.is_file():
        frame_image.save(png)
        subprocess.run([DEPTH_PYTHON, str(Path(__file__).with_name('depth_worker.py')), DEPTH_MODEL, str(png), str(npy)],
                       check=True, capture_output=True, timeout=900,
                       env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'))
    return np.load(npy)


def depth_view(server, inspector, evidence, decode, video_path, seconds, referents=None, points=None, boxes=None):
    if not referents and not points and not boxes:
        raise ValueError('Give boxes [{x0, y0, x1, y1, label}] or points [{x, y, label}] in source pixels (fast), or 1..4 '
                         'referents as short descriptions (SAM3, slower)')
    if referents and len(referents) > 4:
        raise ValueError('At most 4 referents per call')
    source = inspector._load(video_path)
    target = min(range(source['frame_count']), key=lambda i: abs(source['elapsed'][i] - seconds))
    frame = decode(source, [target])[target]
    disparity = _depth_map(inspector, frame, f'{Path(video_path).stem}_{target}')
    lo, hi = np.percentile(disparity, 1), np.percentile(disparity, 99)
    near = lambda v: round(float(np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)), 3)
    items, masks = [], []
    if referents:
        segment, results_path, _ = _segment_and_sam3(server, inspector, video_path, list(referents),
                                                     max(0.0, seconds - 1.0), seconds + 1.0)
        offset = segment['source_start_frame']
        objs = _instances(inspector.workspace, results_path, [target - offset]).get(target - offset, {})
        for track, (mask, score) in sorted(objs.items()):
            if mask.shape != disparity.shape or not mask.any():
                continue
            ys, xs = np.nonzero(mask)
            items.append(dict(label=track, nearness=near(np.median(disparity[mask])),
                              ground_contact_row=int(ys.max()), box=[int(xs.min()), int(ys.min()), int(xs.max()),
                                                                     int(ys.max())], area_px=int(mask.sum())))
            masks.append(mask)
        found = {r: sum(1 for i in items if i['label'].split(':')[0] == r) for r in referents}
    for b in boxes or []:
        x0, y0, x1, y1 = (int(b[c]) for c in ('x0', 'y0', 'x1', 'y1'))
        region = disparity[max(0, y0):y1, max(0, x0):x1]
        if region.size == 0:
            raise ValueError(f'empty box {b}')
        items.append(dict(label=str(b.get('label', f'box {x0},{y0}')), nearness=near(np.median(region)),
                          ground_contact_row=y1, box=[x0, y0, x1, y1]))
        masks.append(None)
    for p in points or []:
        x, y = int(p['x']), int(p['y'])
        patch = disparity[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        items.append(dict(label=str(p.get('label', f'point {x},{y}')), nearness=near(np.median(patch)),
                          point=[x, y]))
        masks.append(None)
    order = sorted(range(len(items)), key=lambda k: -items[k]['nearness'])
    summary = dict(seconds=round(source['elapsed'][target], 3), frame_index=target, limitation=DEPTH_LIMITATION,
                   nearest_to_farthest=[items[k]['label'] for k in order], items=[items[k] for k in order])
    if referents:
        summary['instances_found'] = found
        missing = [r for r, n in found.items() if not n]
        if missing:
            summary['note'] = (f'SAM3 found nothing for {missing} at this moment; rephrase (object class plus one '
                               'distinguishing word) or use points on the object.')
    norm = np.clip((disparity - lo) / max(hi - lo, 1e-6), 0, 1)
    colour = np.stack([norm * 255, norm * 140 + 20, (1 - norm) * 200], -1).astype(np.uint8)
    left, right = frame.copy(), Image.fromarray(colour)
    for k, (item, mask) in enumerate(zip(items, masks)):
        c = COLOURS[k % len(COLOURS)]
        for im in (left, right):
            d = ImageDraw.Draw(im)
            if mask is not None:
                _outline(d, mask, c, width=3)
                x0, y0 = item['box'][0], item['box'][1]
            elif 'box' in item:
                x0, y0 = item['box'][0], item['box'][1]
                d.rectangle(item['box'], outline=c, width=3)
            else:
                x0, y0 = item['point']
                d.ellipse([x0 - 8, y0 - 8, x0 + 8, y0 + 8], outline=c, width=3)
            d.text((x0, max(0, y0 - 14)), f"{item['label']} near {item['nearness']:.2f}", fill=c)
    both = Image.new('RGB', (left.width * 2, left.height))
    both.paste(left, (0, 0)); both.paste(right, (left.width, 0))
    if both.width > 1920:
        both = both.resize((1920, round(both.height * 1920 / both.width)))
    meta = evidence.register(video_path, 'video_depth', dict(frames=[dict(frame_index=target,
                             seconds=source['elapsed'][target])]), _jpeg(both))
    summary['inspection_id'] = meta['inspection_id']
    return summary, _jpeg(both)


def box_view(inspector, evidence, decode, video_path, box, start_seconds, end_seconds, fps=4):
    """Fast mode of video_referent_view: the same image box over a span, enlarged, no SAM3."""
    source = inspector._load(video_path)
    x0, y0, x1, y1 = [int(v) for v in box]
    if not (0 <= x0 < x1 <= source['width'] and 0 <= y0 < y1 <= source['height']):
        raise ValueError(f"box must be [x0, y0, x1, y1] inside the {source['width']}x{source['height']} frame")
    elapsed = source['elapsed']
    wanted = [start_seconds + k / max(fps, 0.1) for k in range(int((end_seconds - start_seconds) * fps) + 1)][:24]
    idx = sorted({min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - t)) for t in wanted})
    frames = decode(source, idx)
    cols = 6
    sheet = Image.new('RGB', (TILE * cols, (TILE + 18) * math.ceil(len(idx) / cols)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for k, i in enumerate(idx):
        crop = frames[i].crop((x0, y0, x1, y1))
        scale = min(TILE / crop.width, TILE / crop.height)
        tile = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))))
        sheet.paste(tile, ((k % cols) * TILE, (k // cols) * (TILE + 18) + 18))
        d.text(((k % cols) * TILE + 4, (k // cols) * (TILE + 18) + 2), f'{elapsed[i]:.2f}s x{scale:.1f}', fill=(255, 255, 0))
    meta = evidence.register(video_path, 'video_referent_view', dict(frames=[dict(frame_index=i, seconds=elapsed[i])
                             for i in idx]), _jpeg(sheet))
    return dict(mode='box', box=[x0, y0, x1, y1], frames=len(idx), inspection_id=meta['inspection_id'],
                note='Crops of a fixed box (no tracking): if the referent moves out of the box, widen it or use text.'), \
        _jpeg(sheet)


def line_extent(inspector, evidence, decode, video_path, seconds, lines):
    """Fast mode of video_compare_extent: lengths of line segments the agent places on one frame, their ratio, and the
    relative depth at each segment (so a comparison across different depths is flagged), no SAM3."""
    if not 2 <= len(lines) <= 4:
        raise ValueError('Give 2..4 lines [{x0, y0, x1, y1, label}] in source pixels on the same frame')
    source = inspector._load(video_path)
    target = min(range(source['frame_count']), key=lambda i: abs(source['elapsed'][i] - seconds))
    frame = decode(source, [target])[target]
    disparity = _depth_map(inspector, frame, f'{Path(video_path).stem}_{target}')
    lo, hi = np.percentile(disparity, 1), np.percentile(disparity, 99)
    out, image = [], frame.copy()
    draw = ImageDraw.Draw(image)
    for k, l in enumerate(lines):
        x0, y0, x1, y1 = (int(l[c]) for c in ('x0', 'y0', 'x1', 'y1'))
        xs, ys = np.linspace(x0, x1, 25).astype(int), np.linspace(y0, y1, 25).astype(int)
        xs, ys = xs.clip(0, disparity.shape[1] - 1), ys.clip(0, disparity.shape[0] - 1)
        near = float(np.clip((np.median(disparity[ys, xs]) - lo) / max(hi - lo, 1e-6), 0, 1))
        length = math.hypot(x1 - x0, y1 - y0)
        c = COLOURS[k % len(COLOURS)]
        draw.line([x0, y0, x1, y1], fill=c, width=4)
        draw.text((x0, max(0, y0 - 14)), f"{l.get('label', k)}: {length:.0f}px near {near:.2f}", fill=c)
        out.append(dict(label=str(l.get('label', k)), length_px=round(length, 1), nearness=round(near, 3)))
    spread = max(o['nearness'] for o in out) - min(o['nearness'] for o in out)
    summary = dict(seconds=round(source['elapsed'][target], 3), lines=out,
                   ratio_first_to_second=round(out[0]['length_px'] / out[1]['length_px'], 3) if out[1]['length_px'] else None,
                   depth_warning=('the lines lie at clearly different depths (nearness differs by %.2f): their pixel '
                                  'lengths are not directly comparable; use known sizes near each' % spread)
                   if spread > 0.15 else None, limitation=DEPTH_LIMITATION)
    if image.width > 1600:
        image = image.resize((1600, round(image.height * 1600 / image.width)))
    meta = evidence.register(video_path, 'video_compare_extent', dict(frames=[dict(frame_index=target,
                             seconds=source['elapsed'][target])]), _jpeg(image))
    summary['inspection_id'] = meta['inspection_id']
    return summary, _jpeg(image)
