"""Find where an object's motion changes and show who is at it then.

Given object positions [frame, x, y] (from any tracker or model output), the contact
candidate is the frame with the largest change in the object's velocity. The view shows
consecutive native-rate frames around it, zoomed with one fixed box, with the object
marked and SAM3 track outlines drawn, and reports each track's distance to the object."""
import io
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from change_events import _decode

COLORS = ['#ff4d4d', '#4da6ff', '#4dff88', '#ffd24d', '#d24dff', '#4dffff', '#ff9f4d', '#ffffff']
LIMITATION = ('The contact frame is where the supplied positions change velocity most; detection gaps, '
              'jitter and camera motion also change velocity. A body near the object is not proof of a '
              'touch: check in the frames that the object changes course at that body.')


def _velocity_changes(points):
    """Score each interior point by |v_after - v_before| in pixels per frame."""
    changes = []
    for (f0, x0, y0), (f1, x1, y1), (f2, x2, y2) in zip(points, points[1:], points[2:]):
        before = np.array([x1 - x0, y1 - y0]) / (f1 - f0)
        after = np.array([x2 - x1, y2 - y1]) / (f2 - f1)
        changes.append(dict(frame=f1, change_px_per_frame=round(float(np.linalg.norm(after - before)), 2),
                            gap_frames=[f1 - f0, f2 - f1]))
    return changes


def _position(points, frame):
    frames = [p[0] for p in points]
    if frame <= frames[0] or frame >= frames[-1]:
        return None
    i = next(k for k in range(1, len(frames)) if frames[k] >= frame)
    (fa, xa, ya), (fb, xb, yb) = points[i - 1], points[i]
    w = (frame - fa) / (fb - fa)
    return xa + w * (xb - xa), ya + w * (yb - ya)


def _tracks(workspace, results_path, track_ids, frame):
    root = (workspace / results_path).resolve(strict=True)
    if not root.is_relative_to(workspace):
        raise ValueError('SAM3 results must be inside this session\'s workspace')
    path = root / 'masks' / f'{frame:06d}.npz'
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        names = ([str(x) for x in data['track_ids']] if 'track_ids' in data
                 else [f'ID {int(x)}' for x in data['object_ids']])
        return {name: data['masks'][i] for i, name in enumerate(names) if not track_ids or name in track_ids}


def _distance(mask, xy):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return float(np.min(np.hypot(xs - xy[0], ys - xy[1])))


def inspect_contact_view(inspector, video_path, object_points, results_path=None, track_ids=None,
                         frame=None, span=5, box=96, zoom=4, timeout=300):
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    if not isinstance(object_points, list) or len(object_points) < 3:
        raise ValueError('object_points needs at least 3 [frame, x, y] positions of the object')
    points = []
    for p in object_points:
        if (not isinstance(p, (list, tuple)) or len(p) != 3 or type(p[0]) is not int
                or not 0 <= p[0] < video['frame_count'] or not all(math.isfinite(float(v)) for v in p[1:])):
            raise ValueError('Each object point is [frame_index, x, y] in source pixels')
        points.append((p[0], float(p[1]), float(p[2])))
    points = sorted(dict((p[0], p) for p in points).values())
    if len(points) < 3:
        raise ValueError('object_points needs at least 3 distinct frames')
    if not 2 <= span <= 12 or not 48 <= box <= 240 or not 2 <= zoom <= 6:
        raise ValueError('span must be 2..12, box 48..240 source pixels, zoom 2..6')
    changes = sorted(_velocity_changes(points), key=lambda c: -c['change_px_per_frame'])
    contact = frame if frame is not None else changes[0]['frame']
    if type(contact) is not int or not 0 <= contact < video['frame_count']:
        raise ValueError('frame must be a source frame index')
    center = _position(points, contact) or min(points, key=lambda p: abs(p[0] - contact))[1:]
    half = box // 2
    x0 = int(min(max(0, center[0] - half), max(0, video['width'] - box)))
    y0 = int(min(max(0, center[1] - half), max(0, video['height'] - box)))
    crop = [x0, y0, min(video['width'], x0 + box), min(video['height'], y0 + box)]
    shown = list(range(max(0, contact - span), min(video['frame_count'], contact + span + 1)))
    frames = _decode(video, shown, timeout)
    workspace = inspector.workspace
    colors, near, tiles, mapping = {}, {}, [], []
    for index in shown:
        image = frames[index].crop(tuple(crop)).resize(((crop[2] - crop[0]) * zoom, (crop[3] - crop[1]) * zoom),
                                                        Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        masks = _tracks(workspace, results_path, set(track_ids or []), index) if results_path else {}
        xy = _position(points, index) or next((p[1:] for p in points if p[0] == index), None)
        for name, mask in masks.items():
            color = colors.setdefault(name, COLORS[len(colors) % len(COLORS)])
            local = mask[crop[1]:crop[3], crop[0]:crop[2]].astype(np.uint8)
            contours, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                outline = [(int(px * zoom), int(py * zoom)) for px, py in contour[:, 0]]
                if len(outline) > 1:
                    draw.line(outline + [outline[0]], fill=color, width=2)
                    draw.text(outline[0], name, fill=color)
            if xy is not None and abs(index - contact) <= 2:
                distance = _distance(mask, xy)
                if distance is not None:
                    near.setdefault(name, {})[index] = round(distance, 1)
        if xy is not None:
            cx, cy = (xy[0] - crop[0]) * zoom, (xy[1] - crop[1]) * zoom
            draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], outline='#ffff00', width=2)
        tiles.append((index, image))
    cols = 4
    w, h = tiles[0][1].size
    sheet = Image.new('RGB', (cols * (w + 4), math.ceil(len(tiles) / cols) * (h + 18)), '#161616')
    draw = ImageDraw.Draw(sheet)
    for n, (index, image) in enumerate(tiles):
        x, y = (n % cols) * (w + 4), (n // cols) * (h + 18)
        label = f'f{index} {elapsed[index]:.2f}s' + ('  CONTACT?' if index == contact else '')
        draw.text((x + 2, y + 2), label, fill='#ff0' if index == contact else '#9cf')
        sheet.paste(image, (x, y + 16))
        mapping.append(dict(frame_index=index, seconds=elapsed[index], roi=crop, zoom=zoom,
                            sheet_image_box=[x, y + 16, x + w, y + 16 + h]))
    buffer = io.BytesIO()
    sheet.save(buffer, format='JPEG', quality=90)
    bodies = sorted(({'track_id': name, 'distance_px_by_frame': d, 'min_distance_px': min(d.values())}
                     for name, d in near.items()), key=lambda b: b['min_distance_px'])
    summary = dict(video_path=video['path'], contact_frame=contact, contact_seconds=round(elapsed[contact], 3),
                   object_position=[round(v, 1) for v in center], crop=crop,
                   velocity_changes=changes[:5], bodies_near_object=bodies, limitation=LIMITATION,
                   note=('Tiles are consecutive source frames around the candidate contact, zoomed with one box; '
                         'yellow circle = object position, outlines = SAM3 tracks. Attribute a contact to the '
                         'body at the object in the frame where its course changes, then follow that body '
                         'before and after. Other velocity_changes are alternative contact frames (pass frame='
                         'to view one).'))
    metadata = dict(video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping)
    if results_path:
        metadata['results_path'] = results_path
    return summary, metadata, buffer.getvalue()
