"""Observation format for the ablation: JSON measurements versus overlays on frames.

VT_OBSERVATION=overlay (unset = v5 unchanged): every vt command still computes exactly what it computes in v5, but what
the agent receives is only images. Measured values (times of events, positions, sizes, distances, angles, counts, scores,
rates) are removed from the printed result; each one is shown instead on video frames - boxes, masks, tracks, arrows,
rulers, coloured borders, depth colours - and the agent judges them itself. Allowed in images: identifiers (#1, M1), axes
and scale rulers, and the time labels of frame sheets. Not changed (no visual form other than the raw pixels): OCR text
(`vt read`), speech (`vt index`), video metadata (`vt info`), and the looking commands (frames, sweep, zoom).

The flat model commands of the tool-menu ablation (vm.py: sam3, siglip, depth-anything, moge, ...) are drawn by
observe_flat.py under the same rule (ocr, whisper, video-info, frames, sweep and zoom unchanged).

to_overlay(result, ctx) is called by media.emit for every command; ctx = dict(cmd, video, argv) set by cli.main.
"""
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw

OVERLAY = os.environ.get('VT_OBSERVATION') == 'overlay'      # draw images in the overlay style (no printed values)
# print overlay results instead of JSON; off where a caller needs the JSON itself (the runner's overview, VT_RAW_JSON=1)
CONVERT = OVERLAY and not os.environ.get('VT_RAW_JSON')

# printed unchanged in both arms
UNCHANGED = {'info', 'frames', 'sweep', 'zoom', 'read', 'index',
             'ocr', 'whisper', 'video-info'}      # flat tools (observe_flat.py): OCR text, transcript, metadata
# always kept: status of the call and file pointers
KEEP = {'command', 'status', 'running_s', 'next_step', 'images', 'image', 'curve', 'thumbnails',
        'hands_close_up_every_frame'}
# per command: the agent's own inputs echoed back (not measurements); everything else is a measurement
INPUTS = {'objects': {'text', 'window', 'NOT_FOUND'}, 'find': {'query'}, 'timeline': {'window', 'roi'},
          'contact': {'a', 'b', 'window'}, 'handling': {'thing', 'window'}, 'motion': {'who', 'window'},
          'motionmap': {'window'}, 'origins': {'text', 'window'}, 'passes': {'text', 'region', 'window'},
          'support': {'thing', 'window'}, 'body': {'who', 'window'}, 'depth': set(), 'camera': {'roi'},
          'replays': set(), 'reach': set(), 'sightline': set(), 'measure': set()}
NOTE = ('Results are shown as images only: open each image and judge what it shows yourself (positions, sizes, '
        'directions, timing and depth are drawn on the frames, not stated).')
GREEN, GREY, RED, YELLOW, CYAN = (60, 220, 90), (150, 150, 150), (235, 70, 60), (255, 220, 0), (80, 200, 255)


def _font(size=16):
    from . import media
    return media._font(size)


def _strip(res, cmd):
    keep = KEEP | INPUTS.get(cmd, set())
    if cmd == 'objects' and 'tracks' not in res:
        keep = keep | {'seconds'}                       # objects --at T: the frame the agent asked for
    out = {k: v for k, v in res.items() if k in keep}
    out['note'] = NOTE
    return out


def _sheet_save(tiles, labels, title, name, cols=4):
    from . import media
    return media.save(media.sheet(tiles, labels, cols, title, None), name)


def _safe_t(video, t):
    """A time the video can be decoded at: inside [0, duration - 0.25 s] (end times and segment midpoints near the
    end can fall past the last decodable frame)."""
    from . import media
    dur = float(media.probe(video).get('duration') or 0)
    return max(0.0, min(float(t), dur - 0.25)) if dur > 0.5 else 0.0


def _frame(video, t, width=640):
    from . import media
    return media.frame_at(video, _safe_t(video, t), width=width).convert('RGB')


def _border(img, colour, w=8):
    img = img.convert('RGB').copy()
    d = ImageDraw.Draw(img)
    for i in range(w):
        d.rectangle([i, i, img.width - 1 - i, img.height - 1 - i], outline=colour)
    return img


def _segments(lines, word):
    """[(t0, t1, state_text)] from lines like '0.0-7.17s (44 frames): outlines meet; ...'."""
    segs = []
    for s in lines or []:
        m = re.match(r'\s*([\d.]+)-([\d.]+)s', s)
        if m:
            segs.append((float(m.group(1)), float(m.group(2)), s))
    return segs


# ---------------------------------------------------------------------------------------------------- renderers
def _camera(res, ctx):
    """Each shot (and each turning segment): a frame with an arrow for the camera's net turn and tilt, drawn to scale
    against a degree ruler (left/right = turn, up/down = tilt)."""
    video = ctx['video']
    items = []
    for s in res.get('shots', []):
        m = re.search(r'([\d.]+)-([\d.]+)s, net turn (\d+) deg (left|right), net tilt (\d+) deg (up|down)', s)
        if m:
            t0, t1, yaw, ydir, pit, pdir = m.groups()
            items.append((float(t0), float(t1), float(yaw) * (-1 if ydir == 'left' else 1),
                          float(pit) * (-1 if pdir == 'up' else 1)))
    for s in res.get('camera_motion', []):
        m = re.match(r'([\d.]+)-([\d.]+)s: (?:camera )?(pans|tilts|turns)?.*?(\d+) deg (left|right|up|down)', s)
        if m:
            t0, t1, _, deg, d = m.groups()
            v = float(deg)
            items.append((float(t0), float(t1), (-v if d == 'left' else v) if d in ('left', 'right') else 0.0,
                          (-v if d == 'up' else v) if d in ('up', 'down') else 0.0))
    tiles, labels = [], []
    for t0, t1, yaw, pit in items[:12]:
        img = _frame(video, (t0 + t1) / 2)
        d = ImageDraw.Draw(img)
        cx, cy = img.width // 2, img.height // 2
        k = (img.width * 0.4) / 45.0                                 # 45 degrees = 40% of the frame width
        # ruler: ticks every 10 degrees horizontally and vertically through the centre
        for deg in range(-40, 41, 10):
            d.line([cx + deg * k, cy - 6, cx + deg * k, cy + 6], fill=GREY, width=2)
            d.line([cx - 6, cy + deg * k, cx + 6, cy + deg * k], fill=GREY, width=2)
        d.line([cx - 40 * k, cy, cx + 40 * k, cy], fill=GREY, width=1)
        d.line([cx, cy - 40 * k, cx, cy + 40 * k], fill=GREY, width=1)
        ex, ey = cx + yaw * k, cy + pit * k
        d.line([cx, cy, ex, ey], fill=YELLOW, width=6)
        if abs(yaw) + abs(pit) > 0.5:
            ang = np.arctan2(ey - cy, ex - cx)
            for a in (ang + 2.6, ang - 2.6):
                d.line([ex, ey, ex + 18 * np.cos(a), ey + 18 * np.sin(a)], fill=YELLOW, width=6)
        else:
            d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], outline=YELLOW, width=4)
        tiles.append(img)
        labels.append(f'{t0:.1f}-{t1:.1f}s')
    if not tiles:
        return []
    return [_sheet_save(tiles, labels, 'camera turn: arrow = direction and size; ticks 10 deg; ring = none',
                        'camera_overlay.jpg', cols=3)]


def _state_sheet(video, window, segs, on_test, title, name, fps=4.0, closeup=None):
    """Frames over the window, bordered green where the state holds and grey where it does not."""
    t0, t1 = window
    n = int(min(48, max(4, (t1 - t0) * fps)))
    times = np.linspace(t0, t1, n)
    tiles, labels = [], []
    for t in times:
        on = any(a - 1e-6 <= t <= b + 1e-6 and on_test(s) for a, b, s in segs)
        img = _frame(video, t, width=360)
        tiles.append(_border(img, GREEN if on else GREY))
        labels.append(f'{t:.2f}s')
    return [_sheet_save(tiles, labels, title, name, cols=6)]


def _contact(res, ctx):
    video = ctx['video']
    segs = _segments(res.get('timeline'), 'meet')
    out = _state_sheet(video, res['window'], segs, lambda s: 'outlines meet' in s,
                       f'"{res.get("a")}" and "{res.get("b")}": green border = their outlines meet on that frame, '
                       'grey = apart', f'contact_overlay_{res["window"][0]:.0f}_{res["window"][1]:.0f}.jpg')
    # depth at the meeting moments: the frame beside its relative depth (red = near, blue = far)
    meet = [(a, b) for a, b, s in segs if 'outlines meet' in s][:4]
    if meet:
        from . import measure
        tiles, labels = [], []
        for a, b in meet:
            t = (a + b) / 2
            img = _frame(video, t, width=480)
            disp = measure.disparity(img)
            v = (disp - disp.min()) / max(1e-6, float(disp.max() - disp.min()))
            col = np.stack([v, 0.3 * np.ones_like(v), 1 - v], -1)
            tiles += [img, Image.fromarray((col * 255).astype(np.uint8)).resize(img.size)]
            labels += [f'{t:.2f}s frame', f'{t:.2f}s depth']
        out.append(_sheet_save(tiles, labels, 'depth where they meet: red = near the camera, blue = far (judge whether '
                               'the two surfaces are at the same depth)', 'contact_depth.jpg', cols=4))
    return out


def _handling(res, ctx):
    segs = _segments(res.get('hands_on_segments_in_time_order'), 'hands')
    return _state_sheet(ctx['video'], res['window'], segs, lambda s: 'hands on' in s,
                        f'hands on "{res.get("thing")}": green border = hands on it on that frame, grey = not',
                        f'handling_overlay_{res["window"][0]:.0f}_{res["window"][1]:.0f}.jpg', fps=2.0)


def _objects_at(res, ctx):
    """A metre ruler beside each numbered object, drawn to the object's measured height (ticks every 0.5 m)."""
    rows = {}
    for s in res.get('metric_3d_table_closest_first', []):
        m = re.match(r'#(\d+) .*?height ([\d.]+) m', s)
        if m:
            rows[int(m.group(1))] = float(m.group(2))
    boxes = {}
    for s in res.get('instances', []):
        m = re.match(r'#(\d+) .*?box \[(\d+), (\d+), (\d+), (\d+)\]', s)
        if m:
            boxes[int(m.group(1))] = [int(v) for v in m.groups()[1:]]
    if not rows or not boxes:
        return []
    from . import media
    img, s = _big_frame(ctx['video'], float(res['seconds']))      # boxes are in source pixels; s = drawing scale
    d = ImageDraw.Draw(img)
    f = _font(max(16, img.width // 80))
    for oid, box in boxes.items():
        x0, y0, x1, y1 = (v * s for v in box)
        h_m = rows.get(oid)
        d.rectangle([x0, y0, x1, y1], outline=CYAN, width=2)
        d.text((x0 + 3, y0 + 1), f'#{oid}', fill=CYAN, font=f)
        if not h_m or h_m <= 0:
            continue
        px_per_m = (y1 - y0) / h_m
        rx = x1 + 4
        d.line([rx, y1, rx, y1 - px_per_m * h_m], fill=YELLOW, width=2)
        k = 0.0
        while k <= h_m + 1e-6:
            y = y1 - k * px_per_m
            w = 7 if abs(k - round(k)) < 1e-6 else 3                # long tick every metre, short every 0.5 m
            d.line([rx - w, y, rx + w, y], fill=YELLOW, width=2)
            k += 0.5
    return [media.save(img, f'objects_{float(res["seconds"]):.0f}_rulers.jpg')]


def _big_frame(video, t):
    """The frame at source resolution, enlarged 2x when it is small (under 1000 px wide) so thin marks stay legible.
    Returns (image, scale from source pixels to drawing pixels)."""
    from . import media
    img = media.frame_at(video, _safe_t(video, t)).convert('RGB')
    s = 2 if img.width < 1000 else 1
    return (img.resize((img.width * s, img.height * s), Image.LANCZOS) if s > 1 else img), s


def _objects_track(res, ctx):
    """Each track's path on the first frame: a start dot, dots at equal time steps (their spacing shows speed), an
    arrowhead at the end. The tracks that change most (movement or tilt above noise) are drawn thicker, with their
    box height at the start and at the end as bars and their tilt at the start and end as short lines."""
    try:
        det = json.load(open(res['details_file']))
    except (OSError, KeyError, ValueError):
        return []
    from . import media
    t0 = res['window'][0]
    img, s = _big_frame(ctx['video'], float(t0))                  # positions are in source pixels
    d = ImageDraw.Draw(img)
    f = _font(max(16, img.width // 80))
    strong = set(int(x) for x in re.findall(r'#(\d+) \(', ' '.join(res.get('most_changing', []))))
    palette = [CYAN, YELLOW, GREEN, RED, (230, 120, 255), (255, 160, 60)]
    for i, tr in enumerate(det.get('tracks', [])):
        path = tr.get('path') or []
        if not path:
            continue
        col = palette[i % len(palette)]
        big = tr['id'] in strong
        w = 4 if big else 2
        pts = [(p['x_scene'] * s, p['y_scene'] * s) for p in path]
        if len(pts) > 1:
            d.line(pts, fill=col, width=w)
        for (x, y) in pts:
            d.ellipse([x - w, y - w, x + w, y + w], fill=col)
        x, y = pts[0]
        d.ellipse([x - 3 * w, y - 3 * w, x + 3 * w, y + 3 * w], outline=col, width=2)       # start
        if len(pts) > 1:
            (xa, ya), (xb, yb) = pts[-2], pts[-1]
            a = np.arctan2(yb - ya, xb - xa)
            for da in (2.6, -2.6):                                                       # end: arrowhead
                d.line([xb, yb, xb + 5 * w * np.cos(a + da), yb + 5 * w * np.sin(a + da)], fill=col, width=w)
        if big:
            for p, (x, y) in ((path[0], pts[0]), (path[-1], pts[-1])):
                h = (p.get('h') or 0) * s
                d.line([x + 4 * w, y - h / 2, x + 4 * w, y + h / 2], fill=col, width=2)  # box height as a bar
                if p.get('tilt') is not None:
                    a = np.deg2rad(p['tilt'])
                    d.line([x - 12 * np.cos(a), y + 12 * np.sin(a), x + 12 * np.cos(a), y - 12 * np.sin(a)],
                           fill=col, width=2)
        d.text((pts[0][0] + 4 * w, pts[0][1] - 4 * w - 14), f'#{tr["id"]}', fill=col, font=f)
    return [media.save(img, f'objects_track_{t0:.0f}_paths.jpg')]


def motion_path(rows, video, start, width):
    """motion (called from motion.py in overlay mode): the subject's path, camera shift removed, on the first frame at
    the working width, dots at equal time steps (their spacing shows speed), its first outline box."""
    from . import media
    img = media.frame_at(video, _safe_t(video, rows[0]['t']), width=width).convert('RGB')
    d = ImageDraw.Draw(img)
    # positions are in scene coordinates (camera shift removed since the window start); anchor the path to the
    # subject's outline on the drawn frame
    b = rows[0]['box']
    dx, dy = (b[0] + b[2]) / 2 - rows[0]['x'], (b[1] + b[3]) / 2 - rows[0]['y']
    pts = [(r['x'] + dx, r['y'] + dy) for r in rows]
    d.line(pts, fill=YELLOW, width=3)
    for x, y in pts:
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=YELLOW)
    x0, y0, x1, y1 = rows[0]['box']
    d.rectangle([x0, y0, x1, y1], outline=CYAN, width=3)
    return media.save(img, f'motion_{start:.0f}_path.jpg')


RENDER = {'camera': _camera, 'contact': _contact, 'handling': _handling}


def to_overlay(res, ctx):
    """The result as the overlay arm receives it."""
    cmd = (ctx or {}).get('cmd') or res.get('command')
    if cmd == 'vm' and isinstance(res, dict):       # flat tools: the command named in the result
        cmd = res.get('command')
    if not isinstance(res, dict) or cmd in UNCHANGED or res.get('status') == 'STILL RUNNING':
        return res
    from . import observe_flat
    if cmd in observe_flat.RENDER:                  # flat model commands (tool-menu ablation in overlay mode)
        return observe_flat.convert(res, dict(ctx or {}, cmd=cmd))
    extra = []
    try:
        if cmd == 'objects' and 'tracks' in res:
            extra = _objects_track(res, ctx)
        elif cmd == 'objects':
            extra = _objects_at(res, ctx)
        elif cmd in RENDER:
            extra = RENDER[cmd](res, ctx)
    except (Exception, SystemExit) as e:         # an overlay is a help; never break the command (media.frame_at and
        import sys                               # other helpers report failures with SystemExit, which inside the
        print(f'vt overlay: {cmd}: {type(e).__name__}: {e}', file=sys.stderr)    # runner would end the question
        extra = []
    out = _strip(res, cmd)
    if out.get('hands_close_up_every_frame'):   # "12.0-19.5s: path" -> path (the sheets carry their own time labels)
        out['hands_close_up_every_frame'] = [s.split(': ', 1)[-1] for s in out['hands_close_up_every_frame']]
    imgs = list(out.get('images') or [])
    if out.get('image'):
        imgs.append(out.pop('image'))
    out['images'] = imgs + extra
    return out
