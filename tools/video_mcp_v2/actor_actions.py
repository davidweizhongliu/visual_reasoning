"""Count actions by ONE person from a pose model's skeletons, bound to that person's SAM3 track.

Per-frame pose models re-identify people poorly (ids switch between bodies in clinches) and
may swap left/right. Each frame's skeleton is therefore bound to the person by the share of
its keypoints inside the person's SAM3 mask, and an action is measured as wrist reach toward
the nearest other person (the larger of the two wrists, so a left/right swap does not
matter). Reach peaks, merged into short windows, become candidates; stretches where the
person is tracked but no wrist is seen become gap candidates. Each candidate is shown as a
dense sheet and gets a verdict, recorded in the event ledger."""
import hashlib
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SHOULDERS, WRISTS, HIPS = (5, 6), (9, 10), (11, 12)
WINDOW = 0.4        # seconds either side of a peak shown in its candidate
MAX_SPAN = 1.6      # longest candidate window; longer merged runs are split
GAP_MIN = 0.15      # seconds without a wrist (person tracked) that become a gap candidate
SHEET_FPS = 20
MAX_TILES = 24
VERDICTS = {'actions': 'include', 'none': 'exclude', 'other_person': 'exclude', 'unclear': 'uncertain'}
ALTERNATIVES = dict(actions='a feint, a hold, or another person\'s action', none='an action hidden in this view',
                    other_person='the person\'s own simultaneous action', unclear='one action, none, or several')
LIMITATION = ('Reach is measured from a pose model; it misses limbs the model cannot find (blur, occlusion) '
              'and rises for holds and pushes as well as strikes. Peaks are candidates, not a count; gaps are '
              'stretches where it saw no wrist of this person and need a look of their own.')


def _masks(workspace, results_path, track_id, frame_count):
    root = (workspace / results_path).resolve(strict=True)
    if not root.is_relative_to(workspace):
        raise ValueError('SAM3 results must be inside this session\'s workspace')
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('status') != 'complete':
        raise ValueError('Expected a complete SAM3 result')
    masks = {}
    for index in range(frame_count):
        path = root / 'masks' / f'{index:06d}.npz'
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            ids = [int(x) for x in data['object_ids']]
            names = ([str(x) for x in data['track_ids']] if 'track_ids' in data
                     else [f"{manifest.get('prompt')}:{i}" for i in ids])
            keep = [i for i, (name, oid) in enumerate(zip(names, ids)) if track_id in (name, f'ID {oid}')]
            if keep:
                masks[index] = data['masks'][keep].any(0)
    if not masks:
        raise ValueError('The track has no masks; check track_id against sam3_tracks')
    return masks


def _torso(points):
    have = lambda idx: [points[i] for i in idx if points[i] is not None]
    shoulders, hips = have(SHOULDERS), have(HIPS)
    if not shoulders and not hips:
        return None, None
    top = np.mean(shoulders, 0) if shoulders else None
    bottom = np.mean(hips, 0) if hips else None
    centre = np.mean([p for p in (top, bottom) if p is not None], 0)
    length = float(np.linalg.norm(top - bottom)) if top is not None and bottom is not None else None
    return centre, length


def _bind(skeletons, mask):
    """The skeleton with most valid keypoints inside the (dilated) mask, and the others."""
    h, w = mask.shape
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    scored = []
    for points in skeletons:
        valid = [p for p in points if p is not None]
        if len(valid) < 5:
            continue
        inside = sum(1 for x, y in valid if 0 <= int(y) < h and 0 <= int(x) < w and grown[int(y), int(x)])
        scored.append((inside / len(valid), inside, points))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    if scored and scored[0][0] >= 0.5:
        return scored[0][2], [s[2] for s in scored[1:] if s[0] < 0.3]
    # A point-seeded SAM3 track is often only part of the body (a glove, the legs), which holds
    # few keypoints. The part still lies inside its own person's outline: bind by the share of
    # mask pixels inside each skeleton's padded box, if one person clearly holds most of it.
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None, [s[2] for s in scored]
    covers = []
    for _, _, points in scored:
        valid = [p for p in points if p is not None]
        x0, y0 = min(p[0] for p in valid), min(p[1] for p in valid)
        x1, y1 = max(p[0] for p in valid), max(p[1] for p in valid)
        dx, dy = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
        inside = (xs >= x0 - dx) & (xs <= x1 + dx) & (ys >= y0 - dy) & (ys <= y1 + dy)
        covers.append((float(inside.mean()), points))
    covers.sort(key=lambda c: c[0], reverse=True)
    second = covers[1][0] if len(covers) > 1 else 0.0
    if covers and covers[0][0] >= 0.6 and covers[0][0] - second >= 0.2:
        return covers[0][1], [c[1] for c in covers[1:]]
    return None, [s[2] for s in scored if s[0] < 0.3]


def _reach(target, others):
    centre, length = _torso(target)
    if centre is None:
        return None, None
    if not length:
        valid = np.array([p for p in target if p is not None])
        length = (valid[:, 1].max() - valid[:, 1].min()) / 2.5
    length = max(float(length), 20.0)
    opponents = [c for c, _ in map(_torso, others) if c is not None]
    direction = None
    if opponents:
        nearest = min(opponents, key=lambda c: np.linalg.norm(c - centre))
        if np.linalg.norm(nearest - centre) > 1:
            direction = (nearest - centre) / np.linalg.norm(nearest - centre)
    best = None
    for wrist, shoulder in zip(WRISTS, SHOULDERS):
        if target[wrist] is None or target[shoulder] is None:
            continue
        offset = np.array(target[wrist]) - np.array(target[shoulder])
        value = float(offset @ direction if direction is not None else np.linalg.norm(offset)) / length
        best = value if best is None else max(best, value)
    return best, 'toward_nearest_person' if direction is not None else 'extension'


def _runs(flags):
    runs, start = [], None
    for i, flag in enumerate(flags + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1)); start = None
    return runs


def analyse(video, skeletons, masks, start, end):
    """skeletons: {frame: [17 points or None each]}; returns rows, candidates and coverage."""
    elapsed, rows = video['elapsed'], []
    frames = [f for f in range(start, end + 1) if f in skeletons]
    if len(frames) < 5:
        raise ValueError('Too few frames with pose predictions in this interval')
    for f in frames:
        mask = masks.get(f) if f in masks else next((masks[g] for g in (f - 1, f + 1, f - 2, f + 2) if g in masks), None)
        row = dict(frame=f, seconds=round(elapsed[f], 3), status='untracked', reach=None)
        if mask is not None:
            target, others = _bind(skeletons[f], mask)
            row['status'] = 'no_skeleton'
            if target is not None:
                row['reach'], row['measure'] = _reach(target, others)
                row['status'] = 'bound' if row['reach'] is not None else 'no_wrist'
        rows.append(row)
    values = [r['reach'] for r in rows if r['reach'] is not None]
    if len(values) < 5:
        raise ValueError('The person\'s skeleton was found in too few frames; check the SAM3 track and pose model')
    # A peak stands out from the reach around it, by an amount scaled to this person's own variation.
    rate = len(frames) / max(elapsed[frames[-1]] - elapsed[frames[0]], 1e-6)
    half = max(2, int(round(rate)))
    spread = float(np.median(np.abs(np.array(values) - np.median(values)))) or 0.05
    peaks = []
    for i, row in enumerate(rows):
        r = row['reach']
        if r is None:
            continue
        # Local maximum within +-2 frames (quick combinations stay separate peaks) that stands out
        # from the median of the surrounding second.
        near = [x['reach'] for x in rows[max(0, i - half):i + half + 1] if x['reach'] is not None]
        before = [x['reach'] for x in rows[max(0, i - 2):i] if x['reach'] is not None]
        after = [x['reach'] for x in rows[i + 1:i + 3] if x['reach'] is not None]
        if (r - float(np.median(near)) >= max(0.15, 2 * spread)
                and all(r > b for b in before) and all(r >= a for a in after)):
            peaks.append(i)
    spans = []
    for i in peaks:
        t = rows[i]['seconds']
        lo = next(j for j in range(len(rows)) if rows[j]['seconds'] >= t - WINDOW)
        hi = max(j for j in range(len(rows)) if rows[j]['seconds'] <= t + WINDOW)
        if spans and lo <= spans[-1][1] and rows[hi]['seconds'] - rows[spans[-1][0]]['seconds'] <= MAX_SPAN:
            spans[-1] = (spans[-1][0], hi, spans[-1][2] + [i])
        else:
            spans.append((max(lo, spans[-1][1] + 1) if spans else lo, hi, [i]))  # windows never overlap
    candidates = [dict(kind='peak', start_frame=rows[lo]['frame'], end_frame=rows[hi]['frame'],
                       peak_frames=[rows[i]['frame'] for i in group],
                       peak_reach=[round(rows[i]['reach'], 2) for i in group]) for lo, hi, group in spans]
    covered = lambda f: any(c['start_frame'] <= f <= c['end_frame'] for c in candidates)
    for lo, hi in _runs([r['status'] in ('no_wrist', 'no_skeleton') for r in rows]):
        if rows[hi]['seconds'] - rows[lo]['seconds'] < GAP_MIN or all(covered(rows[j]['frame']) for j in range(lo, hi + 1)):
            continue
        step = max(1, int(MAX_SPAN * rate))
        for a in range(lo, hi + 1, step):
            b = min(hi, a + step - 1)
            candidates.append(dict(kind='gap', start_frame=rows[a]['frame'], end_frame=rows[b]['frame'],
                                   peak_frames=[], peak_reach=[]))
    candidates.sort(key=lambda c: c['start_frame'])
    for n, c in enumerate(candidates, 1):
        c['candidate_id'] = f'A{n:03d}'
        c['start_seconds'], c['end_seconds'] = round(elapsed[c['start_frame']], 3), round(elapsed[c['end_frame']], 3)
    untracked = [[rows[a]['frame'], rows[b]['frame']] for a, b in _runs([r['status'] == 'untracked' for r in rows])]
    counts = {s: sum(r['status'] == s for r in rows) for s in ('bound', 'no_wrist', 'no_skeleton', 'untracked')}
    return dict(rows=rows, candidates=candidates, untracked_spans=untracked, frame_status=counts)


def plot(analysis, video, width=1500, height=380):
    rows, elapsed = analysis['rows'], video['elapsed']
    t0, t1 = rows[0]['seconds'], max(rows[-1]['seconds'], rows[0]['seconds'] + 1e-3)
    values = [r['reach'] for r in rows if r['reach'] is not None]
    lo, hi = min(min(values), 0) - 0.1, max(values) + 0.1
    X = lambda t: 50 + (t - t0) / (t1 - t0) * (width - 70)
    Y = lambda v: height - 50 - (v - lo) / (hi - lo) * (height - 90)
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    for c in analysis['candidates']:
        fill = (255, 236, 190) if c['kind'] == 'peak' else (225, 225, 235)
        draw.rectangle([X(c['start_seconds']), 30, X(c['end_seconds']), height - 50], fill=fill)
        draw.text((X(c['start_seconds']) + 2, 32), c['candidate_id'], fill=(120, 80, 0) if c['kind'] == 'peak' else (80, 80, 110))
    for a, b in analysis['untracked_spans']:
        draw.rectangle([X(elapsed[a]), height - 48, X(elapsed[b]), height - 42], fill=(200, 60, 60))
    step = 1 if t1 - t0 <= 30 else 5
    for s in range(int(math.floor(t0)), int(math.ceil(t1)) + 1, step):
        if t0 <= s <= t1:
            draw.line([X(s), 30, X(s), height - 50], fill=(215, 215, 215)); draw.text((X(s) - 4, height - 38), str(s), fill='black')
    draw.line([50, Y(0), width - 20, Y(0)], fill=(170, 170, 170))
    previous = None
    for r in rows:
        if r['reach'] is None:
            previous = None; continue
        point = (X(r['seconds']), Y(r['reach']))
        if previous: draw.line([previous, point], fill=(30, 90, 220), width=2)
        draw.ellipse([point[0] - 1.5, point[1] - 1.5, point[0] + 1.5, point[1] + 1.5], fill=(30, 90, 220))
        previous = point
    draw.text((50, 8), 'Wrist reach of the tracked person toward the nearest other person (/ torso length). '
              'Orange: peak candidates; grey: gap candidates (no wrist seen); red bar: person not tracked. x: seconds',
              fill='black')
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def series(inspector, video_path, model_id, skeletons, results_path, track_id, start_frame=None, end_frame=None):
    video = inspector._load(video_path)
    n = video['frame_count']
    start = 0 if start_frame is None else start_frame
    end = n - 1 if end_frame is None else end_frame
    if not 0 <= start < end < n:
        raise ValueError('Invalid source-frame interval')
    spec = dict(video=video['path'], model_id=model_id, results_path=results_path, track_id=track_id,
                start=start, end=end, window=WINDOW, gap=GAP_MIN, version=3)
    analysis_id = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    cache = inspector.workspace / 'actor_actions' / f'{analysis_id}.json'
    if cache.is_file():
        analysis = json.loads(cache.read_text())
    else:
        masks = _masks(inspector.workspace, results_path, track_id, n)
        analysis = dict(spec, video_path=video['path'], **analyse(video, skeletons, masks, start, end))
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(analysis))
    candidates = analysis['candidates']
    summary = dict(analysis_id=analysis_id, model_id=model_id, track_id=track_id,
                   interval_frames=[start, end], frame_status=analysis['frame_status'],
                   candidates=candidates, untracked_spans=analysis['untracked_spans'], limitation=LIMITATION,
                   note=('Every candidate needs a verdict: view it with external_model_actor_sheet and record it with '
                         'external_model_actor_review. A peak candidate can hold several actions (e.g. a quick '
                         'combination) or none (a hold, push or feint); a gap candidate is a stretch where no wrist '
                         'of this person was found, so an action there would not show as a peak. Frames outside '
                         'all candidates had no reach peak; untracked spans need ordinary inspection.'))
    marks = [f for c in candidates for f in (c['peak_frames'] or [c['start_frame']])] or [start]
    metadata = dict(video_path=video['path'], analysis_id=analysis_id, results_path=results_path, track_id=track_id,
                    frames=[dict(frame_index=f, seconds=video['elapsed'][f], analysis_id=analysis_id) for f in marks])
    return summary, metadata, plot(analysis, video)


def _load(workspace, analysis_id):
    if not isinstance(analysis_id, str) or not analysis_id.isalnum():
        raise ValueError('Use the analysis_id returned by external_model_actor_series')
    path = workspace / 'actor_actions' / f'{analysis_id}.json'
    if not path.is_file():
        raise ValueError('Unknown analysis_id; call external_model_actor_series first')
    return json.loads(path.read_text())


WARM, COOL = (255, 120, 40), [(40, 140, 255), (60, 200, 120), (200, 80, 220), (240, 220, 60)]


def _decode(path, picks):
    capture, frames, index, wanted = cv2.VideoCapture(str(path)), {}, 0, set(picks)
    try:
        while index <= max(picks):
            ok, frame = capture.read()
            if not ok: break
            if index in wanted: frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            index += 1
    finally:
        capture.release()
    if len(frames) != len(wanted):
        raise ValueError('Decoder returned fewer frames than expected')
    return frames


def _picks(elapsed, lo, hi, fps, extra=()):
    rate = (hi - lo) / max(elapsed[hi] - elapsed[lo], 1e-6) if hi > lo else 1
    step = max(1, int(round(rate / fps)))
    picks = list(range(lo, hi + 1, step))
    while len(picks) > MAX_TILES:
        step += 1; picks = list(range(lo, hi + 1, step))
    return sorted(set(picks) | {p for p in extra if lo <= p <= hi}), rate / step


def _tiles(video, picks, tracks, skeletons, tile, label=lambda f: '', marked=()):
    """Identity view: each SAM3 track tinted in its colour and labelled; every skeleton in white."""
    elapsed, (w, h) = video['elapsed'], (video['width'], video['height'])
    boxes = []
    for _, masks, _ in tracks:
        for f in picks:
            if f in masks and masks[f].any():
                ys, xs = np.nonzero(masks[f]); boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
    if boxes:
        x0, y0 = max(0, int(min(b[0] for b in boxes)) - 30), max(0, int(min(b[1] for b in boxes)) - 30)
        x1, y1 = min(w, int(max(b[2] for b in boxes)) + 30), min(h, int(max(b[3] for b in boxes)) + 30)
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    scale = tile / max(x1 - x0, y1 - y0)
    tw, th = max(1, int((x1 - x0) * scale)), max(1, int((y1 - y0) * scale))
    frames = _decode(video['decode_path'], picks)
    columns = 6 if tw <= th * 1.3 else 4
    page = Image.new('RGB', (columns * (tw + 6), math.ceil(len(picks) / columns) * (th + 20)), '#161616')
    draw = ImageDraw.Draw(page)
    from prediction_overlay import COCO17_EDGES
    mapping = []
    for n, f in enumerate(picks):
        pixels = frames[f].astype(np.float32)
        for _, masks, colour in tracks:
            if f in masks: pixels[masks[f]] = pixels[masks[f]] * 0.55 + np.array(colour) * 0.45
        image = Image.fromarray(pixels.astype(np.uint8)).crop((x0, y0, x1, y1)).resize((tw, th), Image.Resampling.LANCZOS)
        tile_draw = ImageDraw.Draw(image)
        at = lambda p: ((p[0] - x0) * scale, (p[1] - y0) * scale)
        for points in skeletons.get(f, []):
            for i, j in COCO17_EDGES:
                if points[i] is not None and points[j] is not None:
                    tile_draw.line([at(points[i]), at(points[j])], fill='white', width=2)
            for k in WRISTS:
                if points[k] is not None:
                    x, y = at(points[k]); tile_draw.ellipse([x - 4, y - 4, x + 4, y + 4], outline='white', width=2)
        for name, masks, colour in tracks:
            if f in masks and masks[f].any():
                ys, xs = np.nonzero(masks[f])
                tile_draw.text(((xs.min() - x0) * scale + 2, max(0, (ys.min() - y0) * scale - 11)), name[:16], fill=colour)
        x, y = (n % columns) * (tw + 6), (n // columns) * (th + 20)
        draw.text((x + 2, y + 2), f"f{f} {elapsed[f]:.2f}s{label(f)}", fill='#ff0' if f in marked else '#ddd')
        page.paste(image, (x, y + 18))
        if f in marked:
            draw.rectangle([x, y + 18, x + tw - 1, y + 17 + th], outline='#ff0', width=2)
        mapping.append(dict(frame_index=f, seconds=elapsed[f], roi=[x0, y0, x1, y1], sheet_image_box=[x, y + 18, x + tw, y + 18 + th]))
    buffer = io.BytesIO()
    page.save(buffer, format='JPEG', quality=90)
    return mapping, buffer.getvalue(), [x0, y0, x1, y1]


def _other_tracks(workspace, others, frame_count, target=None):
    """Tracks to tint besides the target: the ones named, else other completed SAM3 tracks of this
    session (at most 3), skipping any that overlap the target's mask (the same person tracked twice)."""
    named = list(others or [])
    if not named:
        for manifest in sorted((workspace / 'sam3_results').glob('*/manifest.json')):
            try:
                value = json.loads(manifest.read_text())
            except (OSError, ValueError):
                continue
            if value.get('status') != 'complete':
                continue
            for track in value.get('tracks', []):
                if track.get('track_id'):
                    named.append(dict(results_path=str(manifest.parent.relative_to(workspace)), track_id=track['track_id']))
    tracks, colours = [], iter(COOL * 4)
    for item in named:
        if len(tracks) == 3:
            break
        if not isinstance(item, dict) or not item.get('results_path') or not item.get('track_id'):
            raise ValueError('Each other track needs results_path and track_id')
        if target and (item['results_path'], item['track_id']) == target[:2]:
            continue
        try:
            masks = _masks(workspace, item['results_path'], item['track_id'], frame_count)
        except ValueError:
            if others: raise
            continue
        if target:
            common = [f for f in masks if f in target[2]]
            if common:
                f = common[len(common) // 2]
                a, b = masks[f], target[2][f]
                if (a & b).sum() > 0.5 * min(a.sum(), b.sum()):
                    continue
        tracks.append((str(item.get('label') or item['track_id']), masks, next(colours)))
    return tracks


def sheet(inspector, video_path, analysis_id, candidate_id, skeletons, other_tracks=None, tile=210):
    """The candidate's window at about 20 fps in the identity view: the person tinted warm,
    other tracked people cool, every pose skeleton white."""
    analysis = _load(inspector.workspace, analysis_id)
    video = inspector._load(video_path)
    if video['path'] != analysis['video_path']:
        raise ValueError('This analysis belongs to another video')
    candidate = next((c for c in analysis['candidates'] if c['candidate_id'] == candidate_id), None)
    if candidate is None:
        raise ValueError('Unknown candidate_id for this analysis')
    elapsed = video['elapsed']
    lo = next(i for i, t in enumerate(elapsed) if t >= max(0, elapsed[candidate['start_frame']] - 0.15))
    hi = max(i for i, t in enumerate(elapsed) if t <= elapsed[candidate['end_frame']] + 0.15)
    peaks = set(candidate['peak_frames'])
    picks, rate = _picks(elapsed, lo, hi, SHEET_FPS, peaks)
    target_masks = _masks(inspector.workspace, analysis['results_path'], analysis['track_id'], video['frame_count'])
    tracks = [('person', target_masks, WARM)] + _other_tracks(inspector.workspace, other_tracks, video['frame_count'],
        (analysis['results_path'], analysis['track_id'], target_masks))
    rows = {r['frame']: r for r in analysis['rows']}
    reach = lambda f: (f" r{rows[f]['reach']:.2f}" if rows.get(f, {}).get('reach') is not None else ' no wrist')
    mapping, jpeg, roi = _tiles(video, picks, tracks, skeletons, tile, reach, peaks)
    for item in mapping:
        item.update(analysis_id=analysis_id, candidate_id=candidate_id)
    summary = dict(analysis_id=analysis_id, candidate=candidate, tiles=len(picks), tile_rate_fps=round(rate, 1), roi=roi,
                   tinted=[name for name, _, _ in tracks],
                   note=('Tiles in time order at the rate shown. The tracked person is tinted orange; other people '
                         'with SAM3 tracks in this session (or other_tracks) are tinted in cool colours; every pose skeleton is white, so whose '
                         'limb moves is read from the tint under it. Yellow = reach peaks. Judge each action from its '
                         'whole motion (out and back), not from one pose; another person acting at the same moment '
                         'does not rule out this person\'s action. Record the verdict with external_model_actor_review.'))
    metadata = dict(video_path=video['path'], analysis_id=analysis_id, results_path=analysis['results_path'],
                    track_id=analysis['track_id'], frames=mapping)
    return summary, metadata, jpeg


def identity_view(inspector, video_path, tracks, skeletons, start_frame, end_frame, fps=15, tile=240):
    """Any window in the identity view: SAM3 tracks tinted and labelled, all pose skeletons white."""
    video = inspector._load(video_path)
    if not tracks or len(tracks) > 4:
        raise ValueError('Give 1..4 SAM3 tracks as {results_path, track_id, label}')
    if not (0 <= start_frame <= end_frame < video['frame_count']):
        raise ValueError('Invalid source-frame interval')
    if not 2 <= fps <= 30:
        raise ValueError('fps must be 2..30')
    picks, rate = _picks(video['elapsed'], start_frame, end_frame, fps)
    named = []
    for n, item in enumerate(tracks):
        if not isinstance(item, dict) or not item.get('results_path') or not item.get('track_id'):
            raise ValueError('Each track needs results_path and track_id')
        colour = WARM if n == 0 else COOL[(n - 1) % len(COOL)]
        named.append((str(item.get('label') or item['track_id']),
                      _masks(inspector.workspace, item['results_path'], item['track_id'], video['frame_count']), colour))
    given = {(t['results_path'], t['track_id']) for t in tracks}
    for extra in _other_tracks(inspector.workspace, None, video['frame_count'],
                               (tracks[0]['results_path'], tracks[0]['track_id'], named[0][1])):
        if len(named) < 4 and extra[0] not in {n for n, _, _ in named} and not any(extra[0] == tid for _, tid in given):
            named.append((extra[0], extra[1], COOL[(len(named) - 1) % len(COOL)]))
    mapping, jpeg, roi = _tiles(video, picks, named, skeletons, tile)
    summary = dict(tiles=len(picks), tile_rate_fps=round(rate, 1), roi=roi,
                   colours={name: ('orange' if n == 0 else ['blue', 'green', 'purple', 'yellow'][(n - 1) % 4])
                            for n, (name, _, _) in enumerate(named)},
                   note=('Each listed SAM3 track is tinted in its colour and labelled; every pose skeleton is white. '
                         'Read whose limb moves from the tint under it; a skeleton on no tint is someone untracked or '
                         'a false detection. At most 24 tiles: for longer windows lower fps or split the window.'))
    metadata = dict(video_path=video['path'], frames=mapping,
                    track_ids=[t['track_id'] for t in tracks], results_path=tracks[0]['results_path'])
    return summary, metadata, jpeg


def review(events_ledger, video_path, analysis_id, inspection_id, verdicts, actor, action, revision_reason=''):
    """One verdict per viewed candidate, recorded as an observation plus event rows."""
    workspace = events_ledger.workspace
    analysis = _load(workspace, analysis_id)
    candidates = {c['candidate_id']: c for c in analysis['candidates']}
    with events_ledger.evidence.transaction() as data:
        inspection = data['inspections'].get(inspection_id)
    shown = {f.get('candidate_id') for f in (inspection or {}).get('frames', []) if f.get('analysis_id') == analysis_id}
    if not inspection or inspection['tool'] != 'external_model_actor_sheet' or not shown:
        raise ValueError('Cite the inspection_id of the external_model_actor_sheet showing this candidate')
    if not verdicts:
        raise ValueError('Give a verdict for the candidate shown')
    state_path = workspace / 'actor_actions' / f'{analysis_id}.review.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    prefix, errors = analysis_id[:6], []
    for item in verdicts:
        cid = item.get('candidate_id')
        try:
            if cid not in candidates:
                raise ValueError('not a candidate of this analysis')
            if cid not in shown:
                raise ValueError(f'not shown on {inspection_id}; view its sheet first')
            verdict, note = item.get('verdict'), str(item.get('note') or '').strip()
            if verdict not in VERDICTS:
                raise ValueError('verdict must be one of ' + ', '.join(VERDICTS))
            if not note:
                raise ValueError('say what the person does in this window')
            count = 0
            if verdict == 'actions':
                count = item.get('count')
                if type(count) is not int or not 1 <= count <= 10:
                    raise ValueError('actions needs count = 1..10')
            previous = state.get(cid)
            if previous and (previous['verdict'], previous['count'], previous['note']) == (verdict, count, note):
                continue
            if previous and not revision_reason.strip():
                raise ValueError('already reviewed; give revision_reason to change the verdict')
            c = candidates[cid]
            observed = events_ledger.observe(video_path, c['start_frame'], c['end_frame'],
                f"{cid} ({analysis_id}) {c['kind']} window f{c['start_frame']}-f{c['end_frame']}: {note}",
                interpretation=verdict, inspection_ids=[inspection_id],
                uncertainty='Judged unclear from the sheet.' if verdict == 'unclear' else '',
                observation_id=previous['observation_id'] if previous else None,
                revision_reason=revision_reason if previous else '')
            rows = [f'{prefix}-{cid}'] + [f'{prefix}-{cid}.{k}' for k in range(2, max(count, 1) + 1)]
            for row in rows:
                events_ledger.resolve(video_path, row, c['start_frame'], c['end_frame'], actor, action,
                    [observed['observation_id']], VERDICTS[verdict], note, ALTERNATIVES[verdict],
                    f'Dense sheet of {cid} on {inspection_id}', f'Verdict: {verdict}',
                    next_check='Inspect the window frame by frame with video_frames' if verdict == 'unclear' else '',
                    revision_reason=revision_reason if previous else '')
            for row in (previous or {}).get('rows', []):
                if row not in rows:
                    events_ledger.resolve(video_path, row, c['start_frame'], c['end_frame'], actor, action,
                        [observed['observation_id']], 'exclude', 'Revised: fewer actions', ALTERNATIVES[verdict],
                        'Revised verdict', f'Verdict: {verdict}', revision_reason=revision_reason)
            state[cid] = dict(verdict=verdict, count=count, note=note, rows=rows, observation_id=observed['observation_id'])
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(dict(candidate_id=cid, error=str(exc)))
    state_path.write_text(json.dumps(state, indent=1))
    unreviewed = [c for c in candidates if c not in state]
    return dict(analysis_id=analysis_id, reviewed=len(state), candidates=len(candidates),
                counted_actions=sum(v['count'] for v in state.values() if v['verdict'] == 'actions'),
                unclear=[c for c, v in state.items() if v['verdict'] == 'unclear'],
                unreviewed=unreviewed, errors=errors,
                note=('Each verdict is an observation plus event rows in the event ledger, so submit_evidence_answer '
                      'counts them. The count covers the interval when every candidate is reviewed, unclear ones are '
                      'resolved, and untracked spans were inspected separately.'))


def unreviewed(workspace):
    """Actor-series candidates without a verdict, per analysis, for the evidence check."""
    root = Path(workspace) / 'actor_actions'
    missing = {}
    for path in sorted(root.glob('*.json')) if root.is_dir() else []:
        if path.name.endswith('.review.json'):
            continue
        analysis = json.loads(path.read_text())
        review = root / f'{path.stem}.review.json'
        done = json.loads(review.read_text()) if review.is_file() else {}
        left = [c['candidate_id'] for c in analysis['candidates'] if c['candidate_id'] not in done]
        if left:
            missing[path.stem] = left
    return missing
