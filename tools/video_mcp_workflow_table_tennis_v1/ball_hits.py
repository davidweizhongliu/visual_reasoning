"""Table-tennis shots measured from a ball track (variant table_tennis_v1 of the tennis_v3 hit tool).

On a table-tennis table the ball is always within a player-height of somebody, so nearness to a player
does not mark a hit (tennis_v3's rule). A shot reverses the ball's travel along the table; bounces only
change its vertical motion. So shots() splits the confident detections into flights along the table's
long axis (taken from the ball's own motion) and puts a shot at the start of every flight: the first
visible flight (a serve or a shot before the clip) and every reversal. The hitter is the player nearest
the point where the flight starts. The last flight's end is reported, not judged (net, long, wide).
The tennis_v3 description of the models and the per-hit fields follows.

Hits measured from a ball track: when, by whom, serve-or-return evidence, and contact side.

A ball tracker (WASB-SBDT tennis checkpoint, nttcom/WASB-SBDT, MIT) gives a per-frame ball position
and confidence; a person detector + pose (RTMDet-m + RTMPose-m, open-mmlab/mmpose, Apache-2.0) gives
player boxes and torsos. Both run once per video and are cached in the workspace.

A hit is a cluster of confident ball detections next to one player (the ball is fastest and faintest
in flight, densest at the racket). For each hit:
  hitter     the nearest player's box, court half (relative to the net line) and upper-body colours
  incoming   whether the ball was seen in the OPPONENT's half shortly before (a return answers an
             incoming ball; the first stroke of a point does not), never looking back across a cut
  side       the ball's horizontal offset from the hitter's torso at contact (the point of the cluster
             farthest to one side), in IMAGE terms; the actor's own side depends on which way they face
Everything is a measurement to be confirmed in frames; nothing here decides a label.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
BALL_BUILD = Path(os.environ.get('VR_BALL_BUILD', '/scratch/gpfs/KARTHIKN/dl3533/visual_reasoning/tools/video_mcp_inference/'
                                 'jobs/135214280d9f63d751e7c53af5395900dc45d9d95a24cb2a577e976393b74f23/build'))
BALL_ROOT = Path(os.environ.get('VR_BALL_MODEL_ROOT', str(HERE / 'ball_model_root')))
CONFIDENT = 0.3        # ball heatmap score counted as a detection
NEAR = 0.6             # ball within this many player heights of the player's box
GAP = 0.24             # seconds between detections of one cluster
MIN_POINTS = 3         # detections for a hit
LOOKBACK = 2.0         # seconds searched for an incoming ball
MIN_SIDE_PX = 6        # contact offsets smaller than this are reported as unclear
MIN_INCOMING = 2       # ball detections at a player on the other end needed to call a hit a response
FLIGHT_GAP = 0.25     # seconds without a confident detection that end a flight
MIN_FLIGHT_POINTS = 3  # confident detections for a flight
PLAYER_SIZE = 0.5      # a hitter's box is at least this fraction of the tallest person's in the frame
MIN_TRAVEL = 0.06      # a flight travels at least this fraction of the frame width along the table axis
CUT_MIN, CUT_FACTOR = 5.0, 8.0    # a cut: mean grey change (64x36) >= CUT_MIN and >= CUT_FACTOR x its neighbours and the median
COLOURS = (('white', None), ('black', None), ('red', (0, 8)), ('orange', (8, 20)), ('yellow', (20, 35)),
           ('green', (35, 85)), ('cyan', (85, 98)), ('blue', (98, 128)), ('purple', (128, 150)), ('pink', (150, 172)))


def _env():
    return dict(PATH='/usr/bin:/bin', HOME=os.environ.get('HOME', '/tmp'),
                CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '0'))


def _python(build):
    found = sorted((build / 'python').glob('cpython-3.10*/bin/python3.10'))
    if not found:
        raise RuntimeError(f'model build python not found under {build}/python')
    return str(found[0])


def _adapter(build, root, video, out, timeout):
    env = dict(_env(), PYTHONPATH=str(build / 'venv/lib/python3.10/site-packages'))
    proc = subprocess.run([_python(build), str(root / 'adapter.py'), '--video', str(video), '--output', str(out),
                           '--model-root', str(root)], env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError('model run failed: ' + (proc.stderr or proc.stdout)[-600:])
    return json.loads((Path(out) / 'predictions.json').read_text())['records']


def colour_names(rgb_patch):
    """Fractions of named colours in an RGB patch (upper body), largest first."""
    import cv2
    if rgb_patch.size == 0:
        return []
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    masks = {'white': (s < 45) & (v > 170), 'black': v < 55}
    chromatic = (s >= 70) & (v >= 70)
    for name, rng in COLOURS[2:]:
        masks[name] = chromatic & (h >= rng[0]) & (h < rng[1])
    masks['red'] |= chromatic & (h >= 172)
    out = sorted(((name, float(m.mean())) for name, m in masks.items()), key=lambda x: -x[1])
    return [(n, round(f, 2)) for n, f in out if f >= 0.08][:3]


def tracks(inspector, video_path, timeout=1800):
    """Ball and person tracks for the whole video, cached: {fps, ball: {frame: [x, y, score]},
    persons: {frame: [{box, torso, height, colours}]}} in source pixels."""
    import cv2
    video = inspector._load(video_path)
    source = Path(video.get('decode_path') or video['path'])
    key = hashlib.sha256(f'{source}:{source.stat().st_size}'.encode()).hexdigest()[:16]
    cache = inspector.workspace / 'workflow' / 'ball_cache' / f'{key}.json'
    if cache.is_file():
        return json.loads(cache.read_text())
    from pose_side import BUILD as POSE_BUILD, MODEL_ROOT as POSE_ROOT
    with tempfile.TemporaryDirectory(prefix='ballhits_') as tmp:
        tmp = Path(tmp)
        ball_records = _adapter(BALL_BUILD, BALL_ROOT, source, tmp / 'ball', timeout)
        # People are small in broadcast views: detect on a 2x upscale, map back to source pixels.
        up = tmp / 'up2x.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(source), '-vf',
                        f'scale={2 * video["width"]}:{2 * video["height"]}:flags=lanczos', '-fps_mode', 'passthrough',
                        '-c:v', 'libx264', '-crf', '14', '-an', str(up)], check=True, timeout=timeout)
        pose_records = _adapter(POSE_BUILD, POSE_ROOT, up, tmp / 'pose', timeout)
    ball = {}
    for r in ball_records:
        peak = (r.get('data') or {}).get('heatmap_peak')
        if peak:
            ball[str(r['frame_index'])] = [round(peak['x'], 1), round(peak['y'], 1), round(peak['score'], 3)]
    cap = cv2.VideoCapture(str(source))
    persons, index, diffs, previous = {}, 0, [], None
    by_frame = {r['frame_index']: (r.get('data') or {}).get('persons', []) for r in pose_records}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = frame[:, :, ::-1]
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        diffs.append(0.0 if previous is None else float(np.abs(small - previous).mean()))
        previous = small
        rows = []
        for p in by_frame.get(index, []):
            x0, y0, x1, y1 = [v / 2 for v in p['bbox_xyxy']]
            k = np.asarray(p['keypoints'], float) / 2
            torso = k[[5, 6, 11, 12]].mean(0)
            # Colour from the torso only (between shoulders and hips), so the court around a small player
            # does not dominate; fall back to the upper box if the keypoints are degenerate.
            tx0, ty0 = k[[5, 6, 11, 12]].min(0); tx1, ty1 = k[[5, 6, 11, 12]].max(0)
            if tx1 - tx0 < 2 or ty1 - ty0 < 3:
                tx0, ty0, tx1, ty1 = x0, y0, x1, y0 + 0.55 * (y1 - y0)
            top = rgb[int(max(0, ty0)):int(max(ty0 + 1, ty1)), int(max(0, tx0)):int(max(tx0 + 1, tx1))]
            rows.append(dict(box=[round(v, 1) for v in (x0, y0, x1, y1)], torso=[round(float(torso[0]), 1),
                             round(float(torso[1]), 1)], height=round(y1 - y0, 1), colours=colour_names(np.ascontiguousarray(top))))
        persons[str(index)] = rows
        index += 1
    fps = len(video['elapsed']) / max(video['duration_seconds'], 1e-6)
    base = float(np.median(diffs)) if diffs else 0.0
    # Scene cuts: a whole-frame change far above the video's typical frame-to-frame change.
    # An isolated spike: much larger than the frames either side (so fast pans and motion are not cuts).
    cuts = [round(i / fps, 3) for i, d in enumerate(diffs)
            if d >= CUT_MIN and d >= CUT_FACTOR * max(base, diffs[i - 1] if i else 0.0,
                                                    diffs[i + 1] if i + 1 < len(diffs) else 0.0)]
    result = dict(fps=fps, frames=index, ball=ball, frame_height=video['height'], detected_cuts_seconds=cuts,
                  persons=persons, models=dict(ball='nttcom/WASB-SBDT wasb_tennis_best (MIT)',
                                               persons='RTMDet-m + RTMPose-m, open-mmlab/mmpose (Apache-2.0)'))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result))
    return result


def _edge_distance(x, y, box):
    x0, y0, x1, y1 = box
    dx = max(x0 - x, 0, x - x1)
    dy = max(y0 - y, 0, y - y1)
    return (dx * dx + dy * dy) ** 0.5


def _other_end(person, others):
    """Players at the other end of the court from person: feet well above or below theirs."""
    return [o for o in others if abs(o['box'][3] - person['box'][3]) > max(person['height'], o['height'])]


def analyse(track, net_y=None, cuts_seconds=(), min_height=10):
    """Hits from cached tracks (pure function: no models). Incoming = the ball was at a player on the
    OTHER end of the court in the LOOKBACK seconds before (the opponent's shot), never across a cut;
    net_y, if given, only names the hitter's half."""
    fps = track['fps']
    cuts = sorted(float(c) for c in cuts_seconds)
    near = []  # (frame, ball_x, ball_y, score, person)
    for f, (bx, by, score) in sorted(((int(k), v) for k, v in track['ball'].items()), key=lambda x: x[0]):
        if score < CONFIDENT:
            continue
        best = None
        for p in track['persons'].get(str(f), []):
            if p['height'] < min_height:
                continue
            d = _edge_distance(bx, by, p['box']) / p['height']
            if d <= NEAR and (best is None or d < best[0]):
                best = (d, p)
        if best:
            near.append((f, bx, by, score, best[1]))
    clusters = []
    for item in near:
        f, _, _, _, p = item
        if clusters:
            last = clusters[-1][-1]
            same_player = abs(p['torso'][0] - last[4]['torso'][0]) < 1.5 * p['height'] and \
                abs(p['box'][3] - last[4]['box'][3]) < p['height']
            crossed = any(last[0] / fps < c <= f / fps for c in cuts)
            if (f - last[0]) / fps <= GAP and same_player and not crossed:
                clusters[-1].append(item)
                continue
        clusters.append([item])
    hits = []
    for cluster in clusters:
        if len(cluster) < MIN_POINTS:
            continue
        offsets = [(b[1] - b[4]['torso'][0], b) for b in cluster]
        contact_offset, contact = max(offsets, key=lambda o: abs(o[0]))
        person = contact[4]
        # Halves: from the net line when given, else from where the hitter stands in the frame.
        divide = net_y if net_y is not None else track.get('frame_height', 2 * person['box'][3]) * 0.45
        half = 'far' if person['box'][3] < divide else 'near'
        t0, t1 = cluster[0][0] / fps, cluster[-1][0] / fps
        start = max([c for c in cuts if c <= t0], default=-1e9)
        before = [(int(k), v) for k, v in track['ball'].items()
                  if max(t0 - LOOKBACK, start) <= int(k) / fps < t0 and v[2] >= CONFIDENT]
        opponent = []
        for k, (bx, by, _) in before:
            people = [p for p in track['persons'].get(str(k), []) if p['height'] >= min_height]
            for o in _other_end(person, people):
                if _edge_distance(bx, by, o['box']) / o['height'] <= NEAR:
                    opponent.append(k)
                    break
        same_sign = sum(np.sign(o) == np.sign(contact_offset) for o, _ in offsets) / len(offsets)
        side = ('unclear' if abs(contact_offset) < MIN_SIDE_PX else
                'image-right' if contact_offset > 0 else 'image-left')
        hits.append(dict(
            contact_seconds=round(contact[0] / fps, 3), contact_frame=contact[0],
            window_seconds=[round(t0, 3), round(t1, 3)], points=len(cluster),
            hitter=dict(box=person['box'], half=half, colours=person['colours']),
            incoming=dict(from_opponent=len(opponent) >= MIN_INCOMING, points_at_opponent=len(opponent),
                          latest_seconds=round(max(opponent) / fps, 3) if opponent else None,
                          points_seen_before=len(before)),
            side=dict(image_side=side, offset_px=round(contact_offset, 1),
                      offset_heights=round(contact_offset / person['height'], 2),
                      share_same_side=round(float(same_sign), 2))))
    for n, h in enumerate(hits):
        h['hit_id'] = f'B{n + 1:02d}'
    return hits


def _flights(points, axis, fps, width):
    """Runs of confident detections moving one way along the axis; a run that turns back is split."""
    runs, current = [], []
    for item in points:
        if current and (item[0] - current[-1][0]) / fps > FLIGHT_GAP:
            runs.append(current); current = []
        current.append(item)
    if current:
        runs.append(current)
    flights = []
    for run in runs:
        along = [x * axis[0] + y * axis[1] for _, x, y in run]
        start = 0
        for i in range(2, len(run)):
            # A turn: the last two steps both go against the direction so far, by a visible distance.
            so_far = along[i - 2] - along[start]
            if (start < i - 2 and np.sign(along[i] - along[i - 1]) == np.sign(along[i - 1] - along[i - 2]) == -np.sign(so_far)
                    and abs(along[i] - along[i - 2]) > 4):
                flights.append(run[start:i - 1]); start = i - 1
        flights.append(run[start:])
    out = []
    for f in flights:
        along = [x * axis[0] + y * axis[1] for _, x, y in f]
        if len(f) >= MIN_FLIGHT_POINTS and abs(along[-1] - along[0]) >= MIN_TRAVEL * width:
            out.append(dict(points=f, direction=int(np.sign(along[-1] - along[0]))))
    merged = []
    for f in out:  # an occluded stretch of one flight (same direction) is still one flight
        if merged and merged[-1]['direction'] == f['direction']:
            merged[-1]['points'] = merged[-1]['points'] + f['points']
        else:
            merged.append(f)
    return merged


def shots(track, cuts_seconds=(), min_height=10):
    """Shots from flight starts (pure function: no models), in the hits schema of analyse()."""
    fps = track['fps']
    width = track.get('frame_width') or 2 * max([p['box'][2] for ps in track['persons'].values() for p in ps] or [320])
    points = sorted((int(k), v[0], v[1]) for k, v in track['ball'].items() if v[2] >= CONFIDENT)
    if len(points) < MIN_FLIGHT_POINTS:
        return [], dict(axis=None, flights=[])
    xy = np.array([[x, y] for _, x, y in points], float)
    _, _, vt = np.linalg.svd(xy - xy.mean(0))
    axis = vt[0] if vt[0][0] >= 0 else -vt[0]  # +1 travels toward image-right
    cuts = sorted(float(c) for c in cuts_seconds)
    segments, current = [], []
    for item in points:  # never join detections across a scene cut
        if current and any(current[-1][0] / fps < c <= item[0] / fps for c in cuts):
            segments.append(current); current = []
        current.append(item)
    segments.append(current)
    flights = [f for seg in segments for f in _flights(seg, axis, fps, width)]
    hits, summary = [], []
    for n, f in enumerate(flights):
        f0, x0, y0 = f['points'][0]
        f1, x1, y1 = f['points'][-1]
        reversal = n > 0 and flights[n - 1]['direction'] == -f['direction'] and \
            not any(flights[n - 1]['points'][-1][0] / fps < c <= f0 / fps for c in cuts)
        # The stroke happened between the previous flight's last detection and this flight's first.
        contact = (flights[n - 1]['points'][-1][0] + f0) // 2 if reversal else f0
        people = [p for p in track['persons'].get(str(contact), track['persons'].get(str(f0), [])) if p['height'] >= min_height]
        # The hitter is player-sized (seated officials and spectators are much smaller in the frame) and
        # stands behind the ball relative to where it heads: the ball leaves the hitter.
        tallest = max([p['height'] for p in people] or [0])
        players = [p for p in people if p['height'] >= PLAYER_SIZE * tallest]
        behind = [p for p in players if ((p['torso'][0] - x0) * axis[0] + (p['torso'][1] - y0) * axis[1]) * f['direction'] < 0]
        ranked = sorted(behind or players, key=lambda p: _edge_distance(x0, y0, p['box']) / p['height'])
        ranked += sorted((p for p in people if p not in ranked), key=lambda p: _edge_distance(x0, y0, p['box']) / p['height'])
        person = ranked[0] if ranked else dict(box=[x0, y0, x0, y0], colours=[], height=1, torso=[x0, y0])
        heading = 'image-right' if f['direction'] > 0 else 'image-left'
        flight = dict(frames=[f0, f1], start_xy=[x0, y0], end_xy=[x1, y1], heading=heading, points=len(f['points']),
                      last_detection_seconds=round(f1 / fps, 3))
        summary.append(flight)
        hits.append(dict(
            contact_seconds=round(contact / fps, 3), contact_frame=int(contact),
            window_seconds=[round((flights[n - 1]['points'][-1][0] if reversal else max(0, f0 - 3)) / fps, 3),
                            round(min(f1, f0 + 6) / fps, 3)],
            points=len(f['points']), kind='reversal' if reversal else 'first flight',
            hitter=dict(box=person['box'], half='-', colours=person['colours'],
                        distance_heights=round(_edge_distance(x0, y0, person['box']) / person['height'], 2),
                        next_nearest=[dict(box=p['box'], colours=p['colours'][:2],
                                           distance_heights=round(_edge_distance(x0, y0, p['box']) / p['height'], 2))
                                      for p in ranked[1:3]]),
            incoming=dict(from_opponent=bool(reversal), points_at_opponent=len(flights[n - 1]['points']) if reversal else 0,
                          latest_seconds=round(flights[n - 1]['points'][-1][0] / fps, 3) if reversal else None,
                          points_seen_before=len(flights[n - 1]['points']) if n else 0),
            side=dict(image_side='unclear', offset_px=0.0, offset_heights=0.0, share_same_side=0.0),
            flight_after=flight))
    for n, h in enumerate(hits):
        h['hit_id'] = f'S{n + 1:02d}'
    if hits:
        last = hits[-1]
        last['last_shot'] = dict(note='No later flight starts in the ball track: the rally ends with this shot (or '
                                      'the ball was lost). Where the flight ends is measured, not judged: check the '
                                      'frames after it for net, long, wide or a missed return.')
    return hits, dict(axis=[round(float(a), 3) for a in axis], flights=summary)


def hits_report(inspector, video_path, net_y, cuts_seconds=(), timeout=1800):
    """Run (or reuse) the tracks, find hits, and write them as a candidates report for workflow_candidates."""
    video = inspector._load(video_path)
    if net_y is not None and not 0 < float(net_y) < video['height']:
        raise ValueError('net_y (optional): the y (source pixels) of the net line where it crosses the court')
    track = tracks(inspector, video_path, timeout)
    track.setdefault('frame_height', video['height'])
    # Detected cuts are always used; the agent's may add ones the detector missed (e.g. a dissolve).
    cuts_seconds = sorted(set(track.get('detected_cuts_seconds', [])) | set(float(c) for c in (cuts_seconds or ())))
    track.setdefault('frame_width', video['width'])
    hits, rally = shots(track, cuts_seconds)
    track['rally'] = rally
    elapsed = video['elapsed']
    events = []
    for h in hits:
        c = h['contact_seconds']
        events.append(dict(event_id=h['hit_id'], peak_seconds=c, peak_frame=h['contact_frame'],
                           before_seconds=round(max(0.0, min(h['window_seconds'][0], c - 0.3)), 3),
                           after_seconds=round(min(elapsed[-1], max(h['window_seconds'][1], c + 0.3)), 3), hit=h))
    analysis_id = 'b' + hashlib.sha256(json.dumps(dict(v=video['path'], n=net_y, c=list(cuts_seconds or ())),
                                                  sort_keys=True).encode()).hexdigest()[:11]
    report = dict(video_path=video['path'], interval_seconds=[0.0, round(elapsed[-1], 3)], region='ball_hits',
                  net_y=net_y, cuts_seconds=list(cuts_seconds or ()), events=events, models=track['models'])
    path = inspector.workspace / 'change_event_reports' / f'{analysis_id}.candidates.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report))
    return analysis_id, hits, track


def sheet(inspector, video_path, hits, track, page=0, per_page=8, tile_width=260):
    """One tile per hit: a crop around the hitter at contact with the cluster's ball points drawn."""
    from PIL import Image, ImageDraw
    from change_events import _decode
    video = inspector._load(video_path)
    chosen = hits[page * per_page:(page + 1) * per_page]
    if not chosen:
        raise ValueError('no hits on this page')
    frames = _decode(video, sorted({h['contact_frame'] for h in chosen}), 300)
    fps = track['fps']
    tiles, mapping = [], []
    for h in chosen:
        img = frames[h['contact_frame']].copy()
        draw = ImageDraw.Draw(img)
        x0, y0, x1, y1 = h['hitter']['box']
        draw.rectangle([x0, y0, x1, y1], outline=(0, 140, 255), width=1)
        lo, hi = h['window_seconds']
        for k, (bx, by, s) in track['ball'].items():
            t = int(k) / fps
            if lo - 0.3 <= t <= hi + 0.3 and s >= CONFIDENT:
                r = 3 if t != h['contact_seconds'] else 6
                draw.ellipse([bx - r, by - r, bx + r, by + r], outline=(255, 40, 40) if t <= h['contact_seconds'] else (255, 200, 0), width=2)
        hgt = max(y1 - y0, 20)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        crop = (int(max(0, cx - 2.2 * hgt)), int(max(0, cy - 1.6 * hgt)), int(min(video['width'], cx + 2.2 * hgt)),
                int(min(video['height'], cy + 1.6 * hgt)))
        tile = img.crop(crop)
        tile = tile.resize((tile_width, max(40, int(tile_width * tile.height / max(tile.width, 1)))), Image.Resampling.LANCZOS)
        labelled = Image.new('RGB', (tile_width, tile.height + 30), (16, 16, 16))
        labelled.paste(tile, (0, 30))
        d = ImageDraw.Draw(labelled)
        d.text((3, 2), f"{h['hit_id']} {h['contact_seconds']:.2f}s {h['hitter']['half']} "
                       f"{'/'.join(c for c, _ in h['hitter']['colours'][:2])}", fill=(255, 220, 80))
        d.text((3, 15), f"{h['kind']}, then ball heads {h['flight_after']['heading']}"
                        + ('  LAST' if 'last_shot' in h else ''), fill=(200, 230, 255))
        tiles.append((h, crop, labelled))
    width = sum(t.width + 4 for _, _, t in tiles)
    height = max(t.height for _, _, t in tiles)
    out = Image.new('RGB', (width, height), (16, 16, 16))
    x = 0
    for h, crop, t in tiles:
        out.paste(t, (x, 0))
        mapping.append(dict(frame_index=h['contact_frame'], seconds=video['elapsed'][h['contact_frame']], roi=list(crop),
                            event=h['hit_id'], sheet_image_box=[x, 30, x + t.width, t.height]))
        x += t.width + 4
    buffer = io.BytesIO()
    out.save(buffer, format='JPEG', quality=90)
    return buffer.getvalue(), mapping
