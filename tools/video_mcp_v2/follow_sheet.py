"""Subject-following zoom sheets: crop around ONE moving subject in every sampled frame.

A contact sheet crops one fixed box for the whole interval, so a subject that moves across
the frame (a player, a horse, a ball carrier) stays tiny. Here each tile is centred on the
subject's position in that frame, from its SAM3 track or from a point followed by template
matching, and magnified, so small actions (stroke side, ball contact, a hand on an object)
become visible. Tiles whose position is uncertain are flagged, never silently invented."""
import bisect
import hashlib
import io
import json
import math

import numpy as np
from PIL import Image, ImageDraw

from change_events import _decode

TILES_PER_PAGE = 24
COLUMNS = 6
# Template-tracking confidence (normalized cross-correlation) below which a tile is flagged.
LOW_MATCH = 0.5
# Appearance (colour histogram vs the seed) below which a match is rejected; below LOST_SAME for
# LOST_FRAMES consecutive frames the subject is treated as gone (cut, hidden, left the frame).
MIN_SAME, LOST_SAME, LOST_FRAMES = 0.3, 0.2, 3
LIMITATION = ('Positions come from the SAM3 track or from template matching, which can drift to a similar-looking '
              'neighbour: check flagged (orange "?") tiles and that the subject stays centred across the sheet. '
              'Changes faster than the sampling interval can fall between tiles; raise fps or narrow the interval.')


def _indices(video, start, end, fps):
    elapsed = video['elapsed']
    picked = []
    for k in range(int(math.floor((end - start) * fps)) + 1):
        t = start + k / fps
        i = bisect.bisect_left(elapsed, t)
        i = min(range(max(0, i - 1), min(len(elapsed), i + 1)), key=lambda j: abs(elapsed[j] - t))
        if not picked or i != picked[-1]:
            picked.append(i)
    return picked


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _track_centres(workspace, results_path, track_ids, indices, video):
    """Centre and size of the selected SAM3 objects per frame (frames without a box are
    missing), plus crossings: frames where the subject's box overlaps another tracked
    object's box heavily or shrinks to less than half its running size, i.e. moments where
    the track may have switched identity."""
    root = (workspace / results_path).resolve(strict=True)
    if not root.is_relative_to(workspace):
        raise ValueError("SAM3 results must be inside this session's workspace")
    found, crossings, sizes = {}, [], []
    elapsed = video['elapsed']
    for index in indices:
        path = root / 'frames' / f'{index:06d}.json'
        if not path.is_file():
            continue
        boxes, others = [], []
        for item in json.loads(path.read_text()).get('objects', []):
            x, y, w, h = item['box_xywh_normalized']
            box = (x * video['width'], y * video['height'], (x + w) * video['width'], (y + h) * video['height'])
            name = item.get('track_id', f"ID {item['object_id']}")
            (boxes if not track_ids or name in track_ids else others).append((name, box))
        if boxes:
            x0, y0 = min(b[0] for _, b in boxes), min(b[1] for _, b in boxes)
            x1, y1 = max(b[2] for _, b in boxes), max(b[3] for _, b in boxes)
            size = max(x1 - x0, y1 - y0)
            found[index] = ((x0 + x1) / 2, (y0 + y1) / 2, size, 1.0)
            reasons = []
            for name, box in others:
                if _iou((x0, y0, x1, y1), box) >= 0.3:
                    reasons.append(f'overlaps {name}')
            if len(sizes) >= 5 and size < 0.5 * float(np.median(sizes[-10:])):
                reasons.append('box shrank to under half its size (partly hidden)')
            sizes.append(size)
            if reasons and (not crossings or index - crossings[-1]['frame'] > 2):
                crossings.append(dict(frame=index, seconds=round(elapsed[index], 3), reason='; '.join(reasons)))
    if not found:
        raise ValueError('No selected SAM3 boxes in this interval; check track_ids against sam3_tracks')
    return found, crossings


# A second match this close to the best one, itself strong (FORK_MATCH) and resembling the seed
# (FORK_SAME), at least half a box away, is a look-alike: the track forks and both continuations
# are followed. Weak second matches (shadows, texture) do not fork.
AMBIGUOUS_RATIO = 0.92
FORK_MATCH, FORK_SAME = 0.65, 0.5
MAX_TRACKS = 4
# A sustained fall of the appearance score to below DROP_RATIO of its recent level marks a
# possible identity change (the subject merged with or passed behind another): a crossing.
DROP_RATIO, DROP_FRAMES, DROP_HISTORY = 0.8, 4, 30


def _template_centres(video, start, end, seed_index, point, box, timeout):
    """Follow a box-sized patch from the seed frame forward and backward through every source
    frame of the interval (small steps), by normalized cross-correlation in a local window.
    Each match is also scored against the seed appearance (colour histogram): a drift onto
    background or a shot cut gives a low score, which flags the tile and freezes the
    template. Where a look-alike scores almost as well as the best match, the track FORKS:
    both continuations are followed, so a crossing with a similar subject becomes a choice
    for the viewer instead of a silent switch. Returns ({track: {frame: (cx, cy, size, score)}},
    [forks]); track 'A' is the original, forks are 'B', 'C'... with the frame they split at."""
    import cv2

    elapsed = video['elapsed']
    first = min(bisect.bisect_left(elapsed, start), seed_index)
    last = max(min(len(elapsed) - 1, bisect.bisect_right(elapsed, end)), seed_index)
    every = list(range(first, last + 1))
    if len(every) > 1500:
        raise ValueError('Point following decodes every frame: at most 1500 source frames; narrow the interval')
    frames = _decode(video, every, timeout)
    colour = {i: np.asarray(frames[i]) for i in every}
    grey = {i: cv2.cvtColor(colour[i], cv2.COLOR_RGB2GRAY) for i in every}
    h, w = grey[seed_index].shape
    half = box // 2

    def corner(cx, cy):
        return min(max(0, int(round(cx)) - half), w - box), min(max(0, int(round(cy)) - half), h - box)

    def hist(index, cx, cy):
        x0, y0 = corner(cx, cy)
        hsv = cv2.cvtColor(colour[index][y0:y0 + box, x0:x0 + box], cv2.COLOR_RGB2HSV)
        value = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        return cv2.normalize(value, value).flatten()

    seed_hist = hist(seed_index, *point)
    tracks = {'A': {seed_index: (point[0], point[1], box, 1.0)}}
    misses = {}  # consecutive frames per track whose appearance no longer resembles the seed
    crossings = []
    history = {}  # recent appearance scores per track, for the drop check
    forks = []
    position = every.index(seed_index)
    for order in (every[position + 1:], every[:position][::-1]):
        x0, y0 = corner(*point)
        # live hypotheses: name -> [cx, cy, template, lost]
        live = {'A': [point[0], point[1], grey[seed_index][y0:y0 + box, x0:x0 + box], False]}
        for index in order:
            for name in list(live):
                cx, cy, template, lost = live[name]
                if lost:
                    continue  # past a cut or a lost subject nothing is followed; those tiles show "no position"
                reach = box
                wx0, wy0 = max(0, int(cx) - reach - half), max(0, int(cy) - reach - half)
                window = grey[index][wy0:min(h, int(cy) + reach + half), wx0:min(w, int(cx) + reach + half)]
                if window.shape[0] < box or window.shape[1] < box:
                    live[name][3] = True
                    continue
                scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
                _, match, _, (bx, by) = cv2.minMaxLoc(scores)
                nx, ny = wx0 + bx + half, wy0 + by + half
                same = float(cv2.compareHist(seed_hist, hist(index, nx, ny), cv2.HISTCMP_CORREL))
                accepted = float(match) >= LOW_MATCH and same >= MIN_SAME
                score = float(match) if accepted else min(float(match), same)
                # Look-alike check: best match outside half a box of the winner.
                if accepted and len(live) + len([f for f in forks if f['frame'] == index]) < MAX_TRACKS:
                    masked = scores.copy()
                    masked[max(0, by - half):by + half + 1, max(0, bx - half):bx + half + 1] = -1
                    _, second, _, (sx, sy) = cv2.minMaxLoc(masked)
                    if second >= AMBIGUOUS_RATIO * match and second >= FORK_MATCH:
                        ox, oy = wx0 + sx + half, wy0 + sy + half
                        other_same = float(cv2.compareHist(seed_hist, hist(index, ox, oy), cv2.HISTCMP_CORREL))
                        if other_same >= FORK_SAME and len(live) < MAX_TRACKS:
                            new = chr(ord('A') + len(tracks))
                            ex, ey = corner(ox, oy)
                            tracks[new] = dict(tracks[name])  # shares the history up to the fork
                            live[new] = [ox, oy, grey[index][ey:ey + box, ex:ex + box], False]
                            tracks[new][index] = (ox, oy, box, min(float(second), other_same))
                            forks.append(dict(frame=index, seconds=elapsed[index], parent=name, track=new,
                                              note='a look-alike scored nearly as well as the followed subject'))
                if accepted:
                    cx, cy = nx, ny
                    x0, y0 = corner(cx, cy)
                    live[name] = [cx, cy, grey[index][y0:y0 + box, x0:x0 + box], False]
                    misses[name] = 0
                    recent = history.setdefault(name, [])
                    if len(recent) >= DROP_HISTORY:
                        level = float(np.median(recent[-DROP_HISTORY:]))
                        low = [s for s in recent[-DROP_FRAMES + 1:]] + [same]
                        if len(low) == DROP_FRAMES and all(s < DROP_RATIO * level for s in low) and (
                                not crossings or index - crossings[-1]['frame'] > DROP_HISTORY):
                            crossings.append(dict(frame=index, seconds=round(elapsed[index], 3), track=name,
                                                  reason=f'appearance fell from {level:.2f} to {same:.2f}: the subject '
                                                         'may have merged with or passed behind another'))
                    recent.append(same)
                elif same < LOST_SAME:
                    misses[name] = misses.get(name, 0) + 1
                    if misses[name] >= LOST_FRAMES:
                        live[name][3] = True  # appearance gone (cut, occlusion, left the frame)
                tracks[name][index] = (cx, cy, box, score)
    return tracks, forks, sorted(crossings, key=lambda c: c['frame'])


def inspect_follow_sheet(inspector, video_path, start_seconds=0, end_seconds=None, fps=6, results_path=None,
                         track_ids=None, point_xy=None, point_seconds=None, box=None, zoom=None, page=0,
                         tile_width=200, timeout=300):
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    end = elapsed[-1] if end_seconds is None else end_seconds
    if not (math.isfinite(start_seconds) and math.isfinite(end) and 0 <= start_seconds < end <= video['duration_seconds']):
        raise ValueError('Expected 0 <= start_seconds < end_seconds <= duration')
    if not 1 <= fps <= 15 or not 120 <= tile_width <= 320 or type(page) is not int or page < 0:
        raise ValueError('fps must be 1..15, tile_width 120..320, page >= 0')
    if bool(results_path) == bool(point_xy):
        raise ValueError('Follow a SAM3 track (results_path, optional track_ids) OR a point (point_xy), exactly one')
    indices = _indices(video, start_seconds, end, fps)
    if len(indices) > 240:
        raise ValueError(f'{len(indices)} tiles requested; at most 240 per sheet (10 pages): narrow the interval or lower fps')
    frames = _decode(video, indices, timeout)
    forks, crossings = [], []
    if results_path:
        centres, crossings = _track_centres(inspector.workspace, results_path, set(track_ids or []), indices, video)
        tracks = {'A': centres}
        mode = 'sam3_track'
    else:
        if len(point_xy) != 2 or not (0 <= point_xy[0] < video['width'] and 0 <= point_xy[1] < video['height']):
            raise ValueError('point_xy must be [x, y] inside the encoded frame')
        box = int(box or 64)
        if not 16 <= box <= min(video['width'], video['height']) // 2:
            raise ValueError('box (template size in source pixels) must be 16..half the frame size')
        seed_t = start_seconds if point_seconds is None else point_seconds
        if not 0 <= seed_t <= video['duration_seconds']:
            raise ValueError('point_seconds must lie inside the video')
        seed = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - seed_t))
        # The subject is followed from the seed frame through to the shown interval.
        tracks, forks, crossings = _template_centres(video, min(start_seconds, seed_t), max(end, seed_t), seed, point_xy,
                                                     box, timeout)
        crossings = [c for c in crossings if start_seconds <= c['seconds'] <= end]
        mode = 'point_template'
    scale = float(zoom) if zoom else None
    pages = max(1, math.ceil(len(indices) / TILES_PER_PAGE))
    if page >= pages:
        raise ValueError(f'page must be < {pages}')
    chosen = indices[page * TILES_PER_PAGE:(page + 1) * TILES_PER_PAGE]
    cell = tile_width
    # One lane of tiles per track; a forked track only differs after its fork frame.
    lanes = [name for name in sorted(tracks) if name == 'A' or any(i in tracks[name] for i in chosen)]
    rows_per_lane = math.ceil(len(chosen) / COLUMNS)
    lane_h = rows_per_lane * (cell + 18) + (22 if len(lanes) > 1 else 0)
    sheet = Image.new('RGB', (COLUMNS * (cell + 4), len(lanes) * lane_h), '#161616')
    draw = ImageDraw.Draw(sheet)
    mapping, flagged = [], []
    fork_frames = {f['track']: f['frame'] for f in forks}
    for lane_no, name in enumerate(lanes):
        base_y = lane_no * lane_h
        if len(lanes) > 1:
            label = f'track {name}' + (f'  (forked from {forks[[f["track"] for f in forks].index(name)]["parent"]} at '
                                       f'{elapsed[fork_frames[name]]:.2f}s)' if name in fork_frames else '')
            draw.text((3, base_y + 4), label, fill='#ffd84a')
            base_y += 22
        centres = tracks[name]
        for n, index in enumerate(chosen):
            x, y = (n % COLUMNS) * (cell + 4), base_y + (n // COLUMNS) * (cell + 18)
            number = page * TILES_PER_PAGE + n + 1
            tag = f'#{number}' + (f'{name}' if len(lanes) > 1 else '')
            if index not in centres:
                draw.text((x + 2, y), f'{tag} {elapsed[index]:.2f}s no position', fill='#f55')
                flagged.append(tag)
                continue
            cx, cy, size, score = centres[index]
            side = max(32, int(size * 1.6)) if scale is None else max(16, int(cell / scale))
            side = min(side, video['width'], video['height'])
            x0 = int(min(max(0, cx - side / 2), video['width'] - side))
            y0 = int(min(max(0, cy - side / 2), video['height'] - side))
            crop = [x0, y0, x0 + side, y0 + side]
            tile = frames[index].crop(tuple(crop)).resize((cell, cell), Image.Resampling.LANCZOS)
            after_crossing = any(c['frame'] <= index for c in crossings)
            uncertain = score < LOW_MATCH or after_crossing
            if uncertain:
                flagged.append(tag)
            draw.text((x + 2, y), f'{"?" if uncertain else ""}{tag} {elapsed[index]:.2f}s',
                      fill='#f90' if uncertain else '#9cf')
            sheet.paste(tile, (x, y + 14))
            if uncertain:
                draw.rectangle([x, y + 14, x + cell - 1, y + 14 + cell - 1], outline='#f90', width=2)
            mapping.append(dict(frame_index=index, seconds=elapsed[index], tile=number, track=name, roi=crop,
                                magnification=round(cell / side, 2), match=round(score, 3),
                                sheet_image_box=[x, y + 14, x + cell, y + 14 + cell]))
    if not mapping:
        raise ValueError('No tile on this page has a subject position')
    buffer = io.BytesIO()
    sheet.save(buffer, format='JPEG', quality=90)
    sheet_id = hashlib.sha256(json.dumps(dict(video=video['path'], start=start_seconds, end=end, fps=fps, mode=mode,
        results_path=results_path, track_ids=sorted(track_ids or []), point=point_xy, seed=point_seconds, box=box,
        zoom=zoom), sort_keys=True).encode()).hexdigest()[:12]
    identity_note = ''
    if forks:
        identity_note = (' The subject crossed a look-alike: from each fork time the sheet shows one lane per '
                         'continuation (A, B, ...). Decide which lane is the subject from its distinguishing '
                         'features (cap or shirt colour, number, markings), not from the lane letter.')
    elif crossings:
        identity_note = (' crossings lists moments where the subject overlapped another tracked object or was '
                         'partly hidden; tiles from the first crossing on are flagged: confirm the subject\'s '
                         'identity from its features after each crossing before using later tiles.')
    summary = dict(video_path=video['path'], sheet_id=sheet_id, mode=mode, page=page, pages=pages, fps=fps,
                   tiles=len(chosen), interval_seconds=[start_seconds, round(end, 3)], tracks=lanes,
                   forks=[dict(track=f['track'], parent=f['parent'], seconds=round(f['seconds'], 3)) for f in forks],
                   crossings=crossings, flagged_tiles=flagged, limitation=LIMITATION,
                   note=('Each tile is cropped around the followed subject in that frame and magnified (see each '
                         "frame's roi and magnification), so the crop moves with the subject. Tiles are in time order. "
                         'Flagged tiles have an uncertain or missing position.' + identity_note))
    metadata = dict(video_path=video['path'], coordinate_system=video['coordinate_system'], sheet_id=sheet_id,
                    page=page, frames=mapping)
    if results_path:
        metadata['results_path'] = results_path
        if track_ids:
            metadata['track_ids'] = sorted(track_ids)
    return summary, metadata, buffer.getvalue()
