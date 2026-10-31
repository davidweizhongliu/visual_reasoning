"""Propose discrete change events on one object: bursts of motion WITHIN the object that its
own overall motion does not explain (a part turns, flips or moves), with before/after views."""
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

ANALYSIS_WIDTH = 320
MAX_FRAMES = 9000
PAIRS_PER_PAGE = 12
SENSITIVITY = {'high': 1.0, 'medium': 2.5, 'low': 4.0}
LIMITATION = ('Candidates are motion bursts, not verified events. A burst can be a regrip, a hand '
              'passing over the object or a whole-object rotation; two fast changes can merge into one '
              'burst; a change hidden from the camera leaves no visible before/after difference. '
              'Proposals are deliberately over-complete at sensitivity=high.')


def _region_masks(workspace, results_path, track_ids, frame_count, size):
    """Per-frame union of the selected SAM3 masks, resized to the analysis grid."""
    root = (workspace / results_path).resolve(strict=True)
    if not root.is_relative_to(workspace):
        raise ValueError('SAM3 results must be inside this session\'s workspace')
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('status') != 'complete' or manifest.get('frame_count') != frame_count:
        raise ValueError('Expected a complete SAM3 result covering every source frame')
    masks = {}
    for index in range(frame_count):
        path = root / 'masks' / f'{index:06d}.npz'
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            if 'track_ids' in data:
                names = [str(x) for x in data['track_ids']]
            else:
                names = [f'ID {int(x)}' for x in data['object_ids']]
            keep = [i for i, name in enumerate(names) if not track_ids or name in track_ids]
            if keep:
                union = data['masks'][keep].any(0).astype(np.uint8)
                masks[index] = cv2.resize(union, size, interpolation=cv2.INTER_NEAREST) > 0
    if not masks:
        raise ValueError('No selected SAM3 masks; check track_ids against sam3_tracks')
    return masks


def _signal(video, start, end, region, timeout):
    """Robust internal motion (90th percentile of flow minus the region's median flow) per frame."""
    elapsed = video['elapsed']
    first = next(i for i, t in enumerate(elapsed) if t >= start - 1e-6)
    last = max(i for i, t in enumerate(elapsed) if t <= end + 1e-6)
    if last - first + 1 > MAX_FRAMES:
        raise ValueError(f'At most {MAX_FRAMES} frames per call; split the interval')
    width = ANALYSIS_WIDTH
    height = max(2, int(round(video['height'] * width / video['width'] / 2)) * 2)
    scale = video['width'] / width
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-threads', '2', '-protocol_whitelist', 'file,pipe', '-noautorotate',
           '-i', video['decode_path'], '-map', '0:v:0', '-vf', f'select=between(n\\,{first}\\,{last}),scale={width}:{height}:flags=area',
           '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    masks = region(width, height) if callable(region) else None
    box = None if callable(region) or region is None else [int(v / scale) for v in region]
    cv2.setNumThreads(4)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    rows, prev = [], None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            for index in range(first, last + 1):
                raw = proc.stdout.read(width * height)
                if len(raw) != width * height:
                    raise ValueError('Decoder returned fewer frames than expected')
                gray = np.frombuffer(raw, np.uint8).reshape(height, width)
                row = dict(frame_index=index, internal=None, overall=None, box=None)
                if masks is not None:
                    mask = masks.get(index)
                    if mask is not None and mask.sum() >= 20:
                        ys, xs = np.nonzero(mask)
                        row['box'] = [int(xs.min() * scale), int(ys.min() * scale),
                                      int((xs.max() + 1) * scale), int((ys.max() + 1) * scale)]
                else:
                    mask = np.zeros((height, width), bool)
                    x0, y0, x1, y1 = box or [0, 0, width, height]
                    mask[y0:y1, x0:x1] = True
                    row['box'] = [int(x0 * scale), int(y0 * scale), int(x1 * scale), int(y1 * scale)]
                if prev is not None and mask is not None and mask.sum() >= 20:
                    flow = dis.calc(prev, gray, None)[mask]
                    median = np.median(flow, axis=0)
                    row['overall'] = float(np.linalg.norm(median) * scale)
                    row['internal'] = float(np.percentile(np.linalg.norm(flow - median, axis=1), 90) * scale)
                rows.append(row)
                prev = gray
        finally:
            proc.kill()
    return rows


def _events(rows, factor, min_gap):
    values = np.array([r['internal'] if r['internal'] is not None else np.nan for r in rows], float)
    known = np.isfinite(values)
    if known.sum() < 8:
        raise ValueError('The object region is missing in too many frames to measure motion')
    filled = np.interp(np.arange(len(values)), np.flatnonzero(known), values[known])
    smooth = np.convolve(filled, np.ones(3) / 3, 'same')
    baseline = float(np.median(smooth))
    prominence = factor * max(baseline, 1e-3)
    peaks = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] < smooth[i - 1] or smooth[i] <= smooth[i + 1]:
            continue
        left, right = smooth[max(0, i - min_gap):i].min(), smooth[i + 1:i + 1 + min_gap].min()
        if smooth[i] - max(left, right) < prominence:
            continue
        if peaks and i - peaks[-1] < min_gap:
            if smooth[i] > smooth[peaks[-1]]:
                peaks[-1] = i
        else:
            peaks.append(i)
    # Before/after views are the calmest frames between neighbouring bursts.
    cuts = [0] + [p + int(np.argmin(smooth[p:q])) for p, q in zip(peaks, peaks[1:])] + [len(smooth) - 1]
    events = []
    for k, p in enumerate(peaks):
        overall = [rows[i]['overall'] for i in range(cuts[k], cuts[k + 1] + 1) if rows[i]['overall'] is not None]
        events.append(dict(event_id=f'C{k + 1:03d}', peak_frame=rows[p]['frame_index'],
                           before_frame=rows[cuts[k]]['frame_index'], after_frame=rows[cuts[k + 1]]['frame_index'],
                           strength=round(float(smooth[p] / max(baseline, 1e-3)), 2),
                           overall_motion_ratio=round(float(max(overall, default=0) / max(smooth[p], 1e-3)), 2)))
    return events, smooth, baseline


def _decode(video, indices, timeout):
    with tempfile.TemporaryDirectory(prefix='video-mcp-') as tmp:
        select = '+'.join(f'eq(n\\,{i})' for i in indices)
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-protocol_whitelist', 'file,pipe',
                        '-noautorotate', '-i', video['decode_path'], '-map', '0:v:0', '-vf', f'select={select}',
                        '-vsync', '0', '-frames:v', str(len(indices)), str(Path(tmp) / '%04d.png')],
                       check=True, capture_output=True, timeout=timeout)
        files = sorted(Path(tmp).glob('*.png'))
        if len(files) != len(indices):
            raise ValueError('Decoder returned an unexpected frame count')
        frames = {}
        for index, file in zip(indices, files):
            with Image.open(file) as raw:
                frames[index] = raw.convert('RGB')
        return frames


def _pair_box(rows_by_frame, event, video):
    """One crop for both views: union of the object boxes, padded, so the views are comparable."""
    boxes = [rows_by_frame[f]['box'] for f in (event['before_frame'], event['after_frame'])
             if rows_by_frame.get(f, {}).get('box')]
    if not boxes:
        return [0, 0, video['width'], video['height']]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    pad = int(0.25 * max(x1 - x0, y1 - y0))
    return [max(0, x0 - pad), max(0, y0 - pad), min(video['width'], x1 + pad), min(video['height'], y1 + pad)]


def _plot(rows, smooth, events, video):
    width, height = 1200, 180
    image = Image.new('RGB', (width, height + 20), '#161616')
    draw = ImageDraw.Draw(image)
    top = max(float(np.percentile(smooth, 99.5)), 1e-3)
    n = len(smooth)
    x = lambda i: int(i / max(1, n - 1) * (width - 1))
    y = lambda v: int(height - 4 - min(v / top, 1) * (height - 20))
    draw.line([(x(i), y(v)) for i, v in enumerate(smooth)], fill='#f80', width=1)
    first = rows[0]['frame_index']
    for e in events:
        px = x(e['peak_frame'] - first)
        draw.line([(px, height - 4), (px, 14)], fill='#357', width=1)
        draw.text((px + 1, 2), e['event_id'][1:].lstrip('0'), fill='#9cf')
    for second in range(int(video['elapsed'][rows[0]['frame_index']]), int(video['elapsed'][rows[-1]['frame_index']]) + 1, 5):
        index = min(range(len(rows)), key=lambda i: abs(video['elapsed'][rows[i]['frame_index']] - second))
        draw.text((x(index), height + 4), f'{second}s', fill='#ccc')
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=90)
    return buffer.getvalue()


def _sam3_available(workspace, video):
    digest = hashlib.sha256(Path(video['path']).read_bytes()).hexdigest()
    for manifest in (workspace / 'sam3_results').glob('*/manifest.json'):
        try:
            value = json.loads(manifest.read_text())
        except (OSError, ValueError):
            continue
        if value.get('status') == 'complete' and value.get('source_sha256') == digest:
            return True
    return False


def motion_rows(inspector, video, start_seconds, end, results_path, track_ids, roi, timeout=300):
    """Per-frame internal/overall object motion, cached in the workspace by region and interval."""
    workspace = inspector.workspace
    spec = dict(video=video['path'], size=Path(video['path']).stat().st_size, start=start_seconds, end=end,
                results_path=results_path, track_ids=sorted(track_ids or []), roi=roi, width=ANALYSIS_WIDTH)
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    cache = workspace / 'change_event_reports' / f'{key}.json'
    if cache.is_file():
        return json.loads(cache.read_text())['rows'], key
    region = None
    if results_path:
        region = lambda w, h: _region_masks(workspace, results_path, set(track_ids or []),
                                            video['frame_count'], (w, h))
    elif roi:
        region = list(roi)
    rows = _signal(video, start_seconds, end, region, timeout)
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(dict(spec=spec, rows=rows)))
    return rows, key


def inspect_change_events(inspector, video_path, start_seconds=0, end_seconds=None, results_path=None,
                          track_ids=None, roi=None, sensitivity='high', min_gap_seconds=0.2, page=0,
                          tile_width=200, timeout=300):
    video = inspector._load(video_path)
    end = video['elapsed'][-1] if end_seconds is None else end_seconds
    if not (math.isfinite(start_seconds) and math.isfinite(end) and 0 <= start_seconds < end <= video['duration_seconds']):
        raise ValueError('Expected 0 <= start_seconds < end_seconds <= duration')
    if sensitivity not in SENSITIVITY:
        raise ValueError('sensitivity must be high, medium or low')
    if not 0.05 <= min_gap_seconds <= 2 or not 120 <= tile_width <= 320 or type(page) is not int or page < 0:
        raise ValueError('min_gap_seconds must be 0.05..2, tile_width 120..320, page >= 0')
    if results_path and roi:
        raise ValueError('Use results_path (SAM3 object masks) OR roi, not both')
    if roi is not None and (len(roi) != 4 or not (0 <= roi[0] < roi[2] <= video['width'] and 0 <= roi[1] < roi[3] <= video['height'])):
        raise ValueError('roi must be [left, top, right, bottom] inside the encoded frame')
    workspace = inspector.workspace
    rows, key = motion_rows(inspector, video, start_seconds, end, results_path, track_ids, roi, timeout)
    fps = len(video['elapsed']) / max(video['duration_seconds'], 1e-6)
    events, smooth, baseline = _events(rows, SENSITIVITY[sensitivity], max(1, int(round(min_gap_seconds * fps))))
    elapsed = video['elapsed']
    for e in events:
        e.update(peak_seconds=round(elapsed[e['peak_frame']], 3), before_seconds=round(elapsed[e['before_frame']], 3),
                 after_seconds=round(elapsed[e['after_frame']], 3))
    pages = max(1, math.ceil(len(events) / PAIRS_PER_PAGE))
    if page >= pages:
        raise ValueError(f'page must be < {pages}')
    region_kind = 'sam3_mask' if results_path else 'roi' if roi else 'whole_frame'
    analysis_id = hashlib.sha256(json.dumps(dict(key=key, sensitivity=sensitivity, gap=min_gap_seconds),
                                            sort_keys=True).encode()).hexdigest()[:12]
    candidates = workspace / 'change_event_reports' / f'{analysis_id}.candidates.json'
    if not candidates.is_file():
        candidates.parent.mkdir(exist_ok=True)
        candidates.write_text(json.dumps(dict(video_path=video['path'], interval_seconds=[start_seconds, end],
                                              region=region_kind, sensitivity=sensitivity, events=events)))
    summary = dict(video_path=video['path'], analysis_id=analysis_id, interval_seconds=[start_seconds, round(end, 3)],
                   region=region_kind, sensitivity=sensitivity, candidate_count=len(events), pages=pages, page=page,
                   baseline_internal_motion_px=round(baseline, 3), events=events, limitation=LIMITATION,
                   note=('Each candidate is a burst of motion inside the object, numbered in time order. '
                         'strength is the burst relative to the median; overall_motion_ratio near or above 1 '
                         'means the whole object moved (e.g. rotated) rather than part of it. Candidates '
                         'LOCATE where the object may change; they are not a count. One change can make two '
                         'bursts, so a "before" view may already be mid-change. To count, view the object '
                         'with video_contact_sheet and compare settled states; use these candidates to find '
                         'spans worth a closer look.'))
    if roi and _sam3_available(workspace, video):
        summary['region_warning'] = ('A completed SAM3 result exists for this video. With a fixed roi, hand or '
                                     'background motion inside the box also creates candidates; prefer '
                                     'results_path (SAM3 masks exclude occluding hands).')
    rows_by_frame = {r['frame_index']: r for r in rows}
    chosen = events[page * PAIRS_PER_PAGE:(page + 1) * PAIRS_PER_PAGE]
    if page:
        # The full list was returned with page 0; later pages list only their own candidates.
        summary['events'] = chosen
    if not chosen:
        return summary, _plot(rows, smooth, events, video), None, None
    frames = _decode(video, sorted({f for e in chosen for f in (e['before_frame'], e['after_frame'])}), timeout)
    cell_w, label_h, gap = tile_width, 16, 6
    columns = 2
    tiles = []
    for e in chosen:
        box = _pair_box(rows_by_frame, e, video)
        views = []
        for f in (e['before_frame'], e['after_frame']):
            tile = frames[f].crop(tuple(box))
            tile.thumbnail((cell_w, cell_w), Image.Resampling.LANCZOS)
            views.append((f, tile))
        tiles.append((e, box, views))
    tile_h = max(v.height for _, _, views in tiles for _, v in views)
    pair_w = 2 * cell_w + gap
    sheet = Image.new('RGB', (columns * (pair_w + 3 * gap), math.ceil(len(tiles) / columns) * (tile_h + 2 * label_h + gap)), '#161616')
    draw = ImageDraw.Draw(sheet)
    mapping = []
    for n, (e, box, views) in enumerate(tiles):
        ox = (n % columns) * (pair_w + 3 * gap)
        oy = (n // columns) * (tile_h + 2 * label_h + gap)
        draw.text((ox + 2, oy + 1), f"{e['event_id']} peak {e['peak_seconds']:.2f}s  strength {e['strength']}"
                  f"  overall {e['overall_motion_ratio']}", fill='#9cf')
        for k, (f, tile) in enumerate(views):
            x, y = ox + k * (cell_w + gap), oy + 2 * label_h
            draw.text((x + 2, oy + label_h), f"{'before' if k == 0 else 'after'} f{f} {elapsed[f]:.2f}s", fill='white')
            sheet.paste(tile, (x, y))
            mapping.append(dict(frame_index=f, seconds=elapsed[f], source_pts_seconds=video['pts'][f], roi=box,
                                event_id=e['event_id'], view='before' if k == 0 else 'after',
                                rendered_width=tile.width, rendered_height=tile.height,
                                sheet_image_box=[x, y, x + tile.width, y + tile.height]))
    buffer = io.BytesIO()
    sheet.save(buffer, format='JPEG', quality=90)
    sheet_metadata = dict(video_path=video['path'], coordinate_system=video['coordinate_system'], page=page,
                          analysis_id=analysis_id,
                          candidate_ids=[e['event_id'] for e in chosen], frames=mapping,
                          note='Each pair shows one candidate: calm frame before the burst (left) and after (right), same crop.')
    if results_path:
        sheet_metadata['results_path'] = results_path
    return summary, _plot(rows, smooth, events, video) if page == 0 else None, sheet_metadata, buffer.getvalue()
