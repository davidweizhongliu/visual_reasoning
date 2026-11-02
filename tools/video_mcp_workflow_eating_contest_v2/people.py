"""People followed through a video, and magnified crops of each one over time (eating_contest_v1, person_events).

  poses     RTMPose (open-mmlab/mmpose, Apache-2.0) person boxes in every native frame (2x upscaled when the video is
            small), cached in the workspace.
  follow    each person's box in every frame: from the agent's anchor point, the detected person whose box holds
            (or is nearest to) the previous position, frame by frame forward and backward; a frame uses the
            person's nearest anchor in time. Nothing is decided: the boxes only place the crops.
  crops     a fixed-size crop per person (its median box, with a margin) centred on the followed box, drawn as
            pages of a timeline over the whole video or as every native frame around one moment.
"""
import io
import json
from pathlib import Path

import numpy as np

MARGIN = 0.15         # crop margin around a person's median box (fraction of its size)
MAX_JUMP = 0.6        # a detection farther than this (in box widths) from the previous position is not the person
TIMELINE_FPS = 6      # timeline samples per second
PAGE = 24             # timeline crops per page
SMOOTH = 5            # frames in the running median of the crop centre


def _frames(video):
    import cv2
    cap = cv2.VideoCapture(video['decode_path'])
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    if len(frames) != len(video['elapsed']):
        raise ValueError('Decoder returned an unexpected frame count')
    return frames


def poses(workspace, video, timeout=3600):
    """Per frame: [[x0, y0, x1, y1], ...] person boxes in source pixels; cached."""
    import cv2
    from PIL import Image
    from pose_side import _run_pose
    cache = Path(workspace) / 'workflow' / 'people_boxes.json'
    if cache.is_file():
        return json.loads(cache.read_text())
    up = 2 if video['height'] < 480 else 1
    frames = [Image.fromarray(cv2.cvtColor(cv2.resize(f, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
                                           if up > 1 else f, cv2.COLOR_BGR2RGB)) for f in _frames(video)]
    out = [[[round(v / up, 1) for v in p['bbox_xyxy']] for p in (r.get('data') or {}).get('persons', [])]
           for r in _run_pose(frames, timeout)]
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def _pick(boxes, point, width):
    best, dist = None, None
    for b in boxes:
        inside = b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3]
        d = 0.0 if inside else np.hypot((b[0] + b[2]) / 2 - point[0], (b[1] + b[3]) / 2 - point[1])
        if dist is None or d < dist or (d == dist and inside):
            best, dist = b, d
    if best is None or (width and dist > MAX_JUMP * width):
        return None
    return best


def follow(boxes, anchors):
    """{person: [box or None per frame]}. anchors: {person: [{"frame", "xy"}]}."""
    n = len(boxes)
    result = {}
    for person, marks in anchors.items():
        paths = []
        for mark in marks:
            path = [None] * n
            for order in (range(mark['frame'], n), range(mark['frame'], -1, -1)):
                point, width = mark['xy'], None
                for k in order:
                    b = _pick(boxes[k], point, width)
                    if b is not None:
                        path[k] = b
                        point, width = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], b[2] - b[0]
            paths.append((mark['frame'], path))
        result[person] = [min(paths, key=lambda p: abs(p[0] - k))[1][k] for k in range(n)]
    return result


def crop_boxes(path, width, height):
    """A fixed-size crop per frame centred on the person's followed box (running median), or None."""
    found = [b for b in path if b is not None]
    if not found:
        return [None] * len(path)
    w = float(np.median([b[2] - b[0] for b in found])) * (1 + 2 * MARGIN)
    h = float(np.median([b[3] - b[1] for b in found])) * (1 + 2 * MARGIN)
    w, h = min(w, width), min(h, height)
    centres = [None if b is None else ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in path]
    out = []
    for k in range(len(path)):
        near = [c for c in centres[max(0, k - SMOOTH // 2):k + SMOOTH // 2 + 1] if c is not None]
        if not near:
            out.append(None)
            continue
        cx, cy = float(np.median([c[0] for c in near])), float(np.median([c[1] for c in near]))
        x0 = int(round(min(max(cx - w / 2, 0), width - w)))
        y0 = int(round(min(max(cy - h / 2, 0), height - h)))
        out.append([x0, y0, x0 + int(round(w)), y0 + int(round(h))])
    return out


def timeline_indices(video):
    n = len(video['elapsed'])
    step = max(1, int(round(n / max(video['duration_seconds'], 1e-6) / TIMELINE_FPS)))
    return list(range(0, n, step))


def draw(video, indices, crops, tile_height=300, columns=6):
    """A sheet of the person's crops at the given frames, each labelled with frame and seconds.
    Returns (jpeg bytes, mapping)."""
    import cv2
    from PIL import Image
    frames = _frames(video)
    ref = next((c for c in crops if c is not None), None)
    if ref is None:
        raise ValueError('The person was not found in any frame; add an anchor where they are clear')
    tile_width = int(round(tile_height * (ref[2] - ref[0]) / (ref[3] - ref[1])))
    tiles, mapping = [], []
    for k in indices:
        c = crops[k]
        if c is None:
            img = np.zeros((tile_height, tile_width, 3), np.uint8)
            cv2.putText(img, 'not found', (8, tile_height // 2), 0, 0.6, (255, 255, 255), 1)
        else:
            img = cv2.resize(frames[k][c[1]:c[3], c[0]:c[2]], (tile_width, tile_height), interpolation=cv2.INTER_CUBIC)
        cv2.putText(img, f'f{k} {video["elapsed"][k]:.2f}s', (4, 16), 0, 0.5, (0, 0, 0), 3)
        cv2.putText(img, f'f{k} {video["elapsed"][k]:.2f}s', (4, 16), 0, 0.5, (255, 255, 255), 1)
        tiles.append(img)
    columns = min(columns, len(tiles))
    rows = [np.hstack(tiles[r:r + columns] + [np.zeros_like(tiles[0])] * (columns - len(tiles[r:r + columns])))
            for r in range(0, len(tiles), columns)]
    for n, k in enumerate(indices):
        mapping.append(dict(frame_index=k, seconds=video['elapsed'][k], crop=crops[k],
                            sheet_image_box=[(n % columns) * tile_width, (n // columns) * tile_height,
                                             (n % columns + 1) * tile_width, (n // columns + 1) * tile_height]))
    buffer = io.BytesIO()
    Image.fromarray(cv2.cvtColor(np.vstack(rows), cv2.COLOR_BGR2RGB)).save(buffer, format='JPEG', quality=88)
    return buffer.getvalue(), mapping
