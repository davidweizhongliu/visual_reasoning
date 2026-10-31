"""Draw external-model predictions on their source frames, beside the clean frames.

Adapters on prediction contract 2 supply an explicit "overlay" per record. Older
results have none, so common coordinate fields are drawn instead and the drawn
field paths are reported; anything not drawn stays readable in the JSON.
"""
import io
import math
import re
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw

from model_builder_worker import validate_overlay

PALETTE = [('lime', (60, 230, 60)), ('cyan', (40, 220, 240)), ('yellow', (250, 230, 40)),
           ('magenta', (240, 60, 240)), ('orange', (255, 150, 30)), ('red', (255, 50, 50)),
           ('blue', (70, 120, 255)), ('pink', (255, 150, 200)), ('white', (250, 250, 250)),
           ('purple', (170, 90, 255)), ('teal', (0, 200, 170)), ('gold', (255, 210, 120))]
COCO17_EDGES = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12],
                [11, 13], [13, 15], [12, 14], [14, 16], [0, 1], [0, 2], [1, 3], [2, 4]]

# Field names that hold model-space values, appearance statistics or relative offsets, not source pixels.
SKIP = re.compile(r'model|grid|heatmap_shape|homograph|calib|rgb|colou?r|window|size|_wh$|^wh$|offset|'
                  r'velocity|speed|tlwh|xywh|shape|dims?$|^(image|frame)_(width|height)$', re.I)
BOX = re.compile(r'(^|_)(bbox|box|rect)(_xyxy)?(_px)?$|_xyxy$', re.I)
KEYPOINTS = re.compile(r'keypoints|kpts|landmarks|joints', re.I)
LINE = re.compile(r'polygon|corners|line|trajectory|path|polyline', re.I)
POINT = re.compile(r'(^|_)(xy|center|centre|point|position|location|peak_xy|argmax)(_[a-z]+)*$|_px$', re.I)
CANDIDATE = re.compile(r'candidate|blob|raw|low_threshold|peak|argmax', re.I)
LABEL_KEYS = ('track_id', 'track', 'id', 'object_id', 'label', 'class_name', 'name')
SCORE_KEYS = ('score', 'confidence', 'bbox_score', 'conf', 'tracker_score', 'track_score', 'blob_score')


def _num(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _pair(v):
    return isinstance(v, list) and len(v) in (2, 3) and all(_num(x) for x in v)


def _meta(obj):
    track = next((obj[k] for k in LABEL_KEYS[:4] if k in obj and isinstance(obj[k], (int, str))
                  and not isinstance(obj[k], bool)), None)
    label = next((str(obj[k]) for k in LABEL_KEYS[4:] if isinstance(obj.get(k), str)), None)
    score = next((obj[k] for k in SCORE_KEYS if _num(obj.get(k))), None)
    out = {}
    if track is not None: out['track'] = track
    if label: out['label'] = label[:40]
    if score is not None: out['score'] = score
    return out


def derive_overlay(data, width, height):
    """Best-effort drawable items from common field names; returns (items, drawn field paths)."""
    items, fields = [], {}
    inside = lambda p: -0.05*width <= p[0] <= 1.05*width and -0.05*height <= p[1] <= 1.05*height

    def add(path, kind, item):
        geometry = item.get('xy') or item.get('xyxy') or item.get('points')
        pts = [p for p in ([geometry[:2], geometry[2:]] if kind == 'box' else
                           [geometry] if kind == 'point' else geometry) if p is not None]
        if not pts or not all(inside(p) for p in pts) or len(items) >= 200: return
        if kind == 'box' and (geometry[2] < geometry[0] or geometry[3] < geometry[1]): return
        items.append(dict(item, kind=kind)); fields[path] = kind

    def walk(obj, path, role, meta):
        if isinstance(obj, list):
            for v in obj:
                walk(v, path + '[]', role, meta)
            return
        if not isinstance(obj, dict): return
        meta = dict(meta, **_meta(obj))
        valid = obj.get('keypoints_valid'); scores = obj.get('keypoint_scores')
        for prefix in ('', 'ball_', 'center_'):
            for suffix in ('', '_px'):
                x, y = obj.get(prefix + 'x' + suffix), obj.get(prefix + 'y' + suffix)
                if _num(x) and _num(y):
                    add(f'{path}.{prefix}x{suffix},{prefix}y{suffix}'.lstrip('.'), 'point', dict(meta, xy=[x, y], role=role))
        for a, b in (('x1', 'y1'), ('x1_px', 'y1_px')):
            c, d = a.replace('1', '2'), b.replace('1', '2')
            if all(_num(obj.get(k)) for k in (a, b, c, d)):
                add(f'{path}.{a}..{d}'.lstrip('.'), 'box', dict(meta, xyxy=[obj[a], obj[b], obj[c], obj[d]], role=role))
        for key, value in obj.items():
            child = f'{path}.{key}'.lstrip('.')
            if SKIP.search(key): continue
            child_role = 'candidate' if role == 'candidate' or CANDIDATE.search(key) else 'primary'
            if BOX.search(key) and isinstance(value, list) and len(value) == 4 and all(_num(v) for v in value):
                add(child, 'box', dict(meta, xyxy=list(value), role=child_role))
            elif KEYPOINTS.search(key) and isinstance(value, list) and len(value) >= 2:
                pts = []
                for i, p in enumerate(value[:512]):
                    p = p.get('xy') if isinstance(p, dict) else p
                    ok = _pair(p) and not (isinstance(valid, list) and i < len(valid) and valid[i] is False) and not (
                        isinstance(scores, list) and i < len(scores) and _num(scores[i]) and scores[i] < 0.3)
                    pts.append(list(p[:2]) if ok else None)
                if any(pts):
                    add(child, 'keypoints', dict(meta, points=pts, role=child_role,
                                                 edges=COCO17_EDGES if len(pts) == 17 else []))
            elif LINE.search(key) and isinstance(value, list) and len(value) >= 2 and all(_pair(p) for p in value):
                add(child, 'line', dict(meta, points=[list(p[:2]) for p in value[:512]], role=child_role,
                                        closed=bool(re.search('polygon|corners', key, re.I))))
            elif POINT.search(key) and isinstance(value, list) and len(value) == 2 and all(_num(v) for v in value):
                add(child, 'point', dict(meta, xy=list(value), role=child_role))
            elif isinstance(value, list) and value and all(_pair(p) for p in value) and CANDIDATE.search(key):
                for p in value:
                    add(child + '[]', 'point', dict(meta, xy=list(p[:2]), role='candidate',
                                                    **({'score': p[2]} if len(p) == 3 else {})))
            elif isinstance(value, (dict, list)):
                walk(value, child, child_role, {} if isinstance(value, list) else meta)
    walk(data, '', 'primary', {})
    return items, fields


def overlay_for(record, width, height):
    """Adapter overlay when supplied (validated), else derived; returns (items, source, fields)."""
    if 'overlay' in record:
        validate_overlay(record['overlay'])
        return record['overlay'], 'adapter', None
    if record.get('status') != 'ok': return [], 'none', {}
    items, fields = derive_overlay(record.get('data') or {}, width, height)
    return items, 'derived', fields


def colour(key, legend):
    """Distinct colours in order of first appearance within one sheet; the legend maps them."""
    if key not in legend:
        legend[key] = PALETTE[len(legend) % len(PALETTE)][0]
    return legend[key], dict(PALETTE)[legend[key]]


def _draw(draw, items, roi, scale, legend):
    x0, y0 = roi[0], roi[1]
    at = lambda p: ((p[0]-x0)*scale, (p[1]-y0)*scale)
    labelled = set()
    for item in sorted(items, key=lambda i: i['kind'] != 'box'):
        track = item.get('track')
        candidate = item.get('role') == 'candidate'
        name, rgb = colour(f'track {track}' if track is not None else
                           f"{item['kind']}{' (candidate)' if candidate else ''}", legend)
        width = 1 if candidate else 2
        # One label per track and frame, preferably on its box.
        text = None
        if track is None or track not in labelled:
            text = ' '.join(str(v) for v in (track, item.get('label'),
                            f"{item['score']:.2f}" if _num(item.get('score')) else None) if v is not None)
            if track is not None: labelled.add(track)
        if item['kind'] == 'box':
            a, b = at(item['xyxy'][:2]), at(item['xyxy'][2:])
            draw.rectangle([a, b], outline=rgb, width=width)
            anchor = a
        elif item['kind'] == 'point':
            # Rings, not dots, so the predicted object stays visible inside the mark.
            (x, y), r = at(item['xy']), 4 if candidate else 8
            draw.ellipse([x-r, y-r, x+r, y+r], outline=rgb, width=1 if candidate else 2)
            anchor = (x+r+2, y-r)
        elif item['kind'] == 'keypoints':
            pts = [None if p is None else at(p) for p in item['points']]
            for i, j in item.get('edges', []):
                if pts[i] and pts[j]: draw.line([pts[i], pts[j]], fill=rgb, width=width+1)
            for p in pts:
                if p: draw.ellipse([p[0]-3, p[1]-3, p[0]+3, p[1]+3], fill=rgb)
            # COCO wrists are the usual action cue: mark them when present.
            if len(pts) == 17:
                for k, tag in ((9, 'L'), (10, 'R')):
                    if pts[k]:
                        draw.ellipse([pts[k][0]-6, pts[k][1]-6, pts[k][0]+6, pts[k][1]+6], outline='white', width=2)
                        draw.text((pts[k][0]+7, pts[k][1]-6), tag, fill='white')
            visible = [p for p in pts if p]
            anchor = min(visible, key=lambda p: p[1]) if visible else (0, 0)
        else:
            pts = [at(p) for p in item['points']]
            if item.get('closed') and len(pts) > 2: pts.append(pts[0])
            if len(pts) > 1: draw.line(pts, fill=rgb, width=width)
            anchor = pts[0]
        if text:
            draw.text((anchor[0]+2, anchor[1]-12), text, fill=rgb)


def render_predictions(inspector, video_path, records, frame_indices, roi=None, zoom=2):
    """Rows of [clean | predictions drawn] for 1..8 frames; returns (metadata, jpeg)."""
    if not 1 <= len(frame_indices) <= 8 or len(set(frame_indices)) != len(frame_indices):
        raise ValueError('Inspect 1..8 distinct frames')
    if not _num(zoom) or not 1 <= zoom <= 6: raise ValueError('zoom must be 1..6')
    video = inspector._load(video_path)
    width, height = video['width'], video['height']
    roi = [0, 0, width, height] if roi is None else roi
    if (not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi)
            or not 0 <= roi[0] < roi[2] <= width or not 0 <= roi[1] < roi[3] <= height):
        raise ValueError('roi must be source-pixel [left, top, right, bottom] inside the video')
    cw, ch = roi[2]-roi[0], roi[3]-roi[1]
    scale = min(float(zoom), 640/cw, 640/ch)
    tw, th = max(1, round(cw*scale)), max(1, round(ch*scale))
    indices = sorted(frame_indices)
    sheet = Image.new('RGB', (2*tw, len(indices)*(th+30)), '#161616')
    draw = ImageDraw.Draw(sheet)
    frames, legend, sources, fields = [], {}, set(), {}
    select = '+'.join(f'eq(n\\,{i})' for i in indices)
    with tempfile.TemporaryDirectory(prefix='prediction-overlay-') as tmp:
        inspector._run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-protocol_whitelist', 'file,pipe',
                        '-noautorotate', '-i', video['decode_path'], '-map', '0:v:0',
                        '-vf', f'select={select},crop={cw}:{ch}:{roi[0]}:{roi[1]}:exact=1',
                        '-vsync', '0', '-frames:v', str(len(indices)), '-threads', '1', str(Path(tmp)/'%03d.png')])
        files = sorted(Path(tmp).glob('*.png'))
        if len(files) != len(indices): raise ValueError('Decoder returned an unexpected frame count')
        for row, (index, file) in enumerate(zip(indices, files)):
            with Image.open(file) as raw:
                clean = raw.convert('RGB').resize((tw, th), Image.Resampling.LANCZOS)
            items, source, drawn = overlay_for(records[index], width, height)
            sources.add(source); fields.update(drawn or {})
            marked = clean.copy()
            _draw(ImageDraw.Draw(marked), items, roi, scale, legend)
            top = row*(th+30)
            status = records[index].get('status')
            draw.text((4, top+2), f"f{index} | {video['elapsed'][index]:.3f}s | CLEAN", fill='white')
            draw.text((tw+4, top+2), f"PREDICTIONS ({len(items)} drawn, {source})" if status == 'ok'
                      else f"UNAVAILABLE: {str(records[index].get('reason', ''))[:60]}", fill='white')
            sheet.paste(clean, (0, top+30)); sheet.paste(marked, (tw, top+30))
            frames.append(dict(frame_index=index, seconds=video['elapsed'][index], items_drawn=len(items),
                               clean_sheet_box=[0, top+30, tw, top+30+th], overlay_sheet_box=[tw, top+30, 2*tw, top+30+th]))
    buffer = io.BytesIO()
    sheet.save(buffer, 'JPEG', quality=92)
    note = ('Left: clean source; right: the model\'s predictions drawn on the same pixels (unverified). '
            'Colours follow the model\'s own track ids (legend in colours), which can switch between bodies; '
            'candidates are thin/hollow. '
            'For COCO skeletons the wrists are ringed L/R.')
    if 'derived' in sources:
        note += (' This adapter supplied no overlay: coordinates were drawn from the listed fields; '
                 'other fields are only in the JSON.')
    return dict(frames=frames, roi=roi, rendered_scale=scale, overlay_source=sorted(sources),
                drawn_fields=fields, colours=legend, overlay_note=note), buffer.getvalue()


def render_overlay_video(inspector, video_path, records, output, max_width=960, timeout=900):
    """Every processed frame with its predictions drawn, at the processed frame rate; returns info."""
    import subprocess
    video = inspector._load(video_path)
    width, height = video['width'], video['height']
    scale = min(1.0, max_width/width)
    ow, oh = max(2, round(width*scale)) // 2 * 2, max(2, round(height*scale)) // 2 * 2
    indices = sorted(records)
    if not indices: raise ValueError('No prediction records to draw')
    step = indices[1]-indices[0] if len(indices) > 1 else 1
    rate = len(video['elapsed']) / max(video['duration_seconds'], 1e-6) / max(step, 1)
    decode = subprocess.Popen(['ffmpeg', '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe', '-noautorotate',
                               '-i', video['decode_path'], '-map', '0:v:0', '-vf', f'scale={ow}:{oh}', '-vsync', '0',
                               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    encode = subprocess.Popen(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                               '-s', f'{ow}x{oh}', '-r', f'{rate:.4f}', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                               '-crf', '23', str(output)], stdin=subprocess.PIPE)
    legend, sources, fields, drawn = {}, set(), {}, 0
    wanted = set(indices)
    try:
        for index in range(len(video['elapsed'])):
            raw = decode.stdout.read(ow*oh*3)
            if len(raw) < ow*oh*3: break
            if index not in wanted: continue
            frame = Image.frombytes('RGB', (ow, oh), raw)
            items, source, used = overlay_for(records[index], width, height)
            sources.add(source); fields.update(used or {}); drawn += len(items)
            draw = ImageDraw.Draw(frame)
            _draw(draw, items, [0, 0, width, height], ow/width, legend)
            draw.text((6, 4), f"f{index} | {video['elapsed'][index]:.2f}s"
                      + ('' if records[index].get('status') == 'ok' else ' | unavailable'), fill='white')
            encode.stdin.write(frame.tobytes())
    finally:
        encode.stdin.close(); decode.stdout.close()
        encode.wait(timeout); decode.wait(timeout)
    if encode.returncode: raise ValueError('Overlay video encoding failed')
    return dict(frames=len(indices), frame_step=step, fps=round(rate, 3), size=[ow, oh], items_drawn=drawn,
                overlay_source=sorted(sources), drawn_fields=fields, colours=legend)


def compact_predictions(rows, limit=24000):
    """Prediction rows for an inspect response, bounded in size: when the full records exceed
    the limit, each record's data is replaced by a truncated preview and its overlay by item
    counts (the overlays are still drawn in full); the complete records remain available
    through the query/results tools."""
    import json
    if len(json.dumps(rows)) <= limit:
        return rows
    budget = max(400, limit // max(1, len(rows)) - 200)
    compact = []
    for row in rows:
        overlay = row.get('overlay') or []
        kinds = {}
        for item in overlay:
            kinds[item.get('kind', '?')] = kinds.get(item.get('kind', '?'), 0) + 1
        text = json.dumps(row.get('data', {}), sort_keys=True)
        compact.append(dict(frame_index=row.get('frame_index'), status=row.get('status'),
                            reason=row.get('reason'), overlay_items=kinds,
                            data_preview=text[:budget] + ('...' if len(text) > budget else ''),
                            data_characters=len(text), truncated=True))
    return compact
