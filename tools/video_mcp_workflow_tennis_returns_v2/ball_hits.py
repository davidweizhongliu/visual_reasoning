"""Hits measured from a ball track: when, by whom, serve-or-return evidence, and contact side.

tennis_v7 adds the rally's structure: hits alternate between the two ends of the court, so two consecutive
real hits (static ones ignored) from the same end, between IMPLIED_MIN and IMPLIED_MAX seconds apart in one
point, mean the other player hit the ball in between (the point continued) - an implied hit I01.. is added
there even though the tracker missed the contact.

tennis_v6 adds contact_motion per hit: the ball's largest step between detections of the hit's cluster.
A ball that does not move at "contact" (static) is usually the tracker locked onto a still player's kit or racket,
not a hit.

tennis_v5 adds start_of_play per hit: whether any hit was measured since the last scene cut (or the start
of the video) - a return needs the opponent's hit before it - and the toss shape (the ball held nearly
still above the hitter just before contact, as in a serve, rather than travelling in from the far end).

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
IMPLIED_MIN, IMPLIED_MAX = 1.0, 4.0  # seconds between same-end hits that leave room for one return in between
STATIC_STEP_PX = 3.0  # largest step of the ball within a hit's cluster at or below which the ball is "static"
TOSS_SECONDS = 0.8     # window before contact searched for a toss
TOSS_MIN_POINTS = 6    # confident detections in that window needed to call a toss
TOSS_ABOVE = 0.9       # share of them above the hitter's head (within one box width of the hitter)
TOSS_SPREAD = 1.0      # their x and y spread, in hitter heights, at most (a ball arriving travels further)
TOSS_START = 2.0       # the earliest of them lies within this many hitter heights of the hitter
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
    """Ball and person tracks for the whole video, computed once per video CONTENT and shared by every
    workspace and run (VR_BALL_SHARED_CACHE, default shared_track_cache/ here): several questions on one video
    then cost one track, and concurrent callers wait on a lock instead of each running the models."""
    import fcntl
    video = inspector._load(video_path)
    source = Path(video.get('decode_path') or video['path'])
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    shared_dir = Path(os.environ.get('VR_BALL_SHARED_CACHE') or HERE / 'shared_track_cache')
    shared_dir.mkdir(exist_ok=True)
    shared = shared_dir / f'{digest.hexdigest()}.json'
    with (shared_dir / f'{digest.hexdigest()}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if shared.is_file():
            return json.loads(shared.read_text())
        result = _tracks_local(inspector, video_path, timeout)
        temporary = shared.with_suffix('.tmp')
        temporary.write_text(json.dumps(result))
        temporary.replace(shared)
        return result


def _tracks_local(inspector, video_path, timeout=1800):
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
        since = max([c for c in cuts if c <= h['contact_seconds']], default=0.0)
        a, b = [int(round(x * fps)) for x in h['window_seconds']]
        points = [track['ball'][str(f)][:2] for f in range(a, b + 1)
                  if str(f) in track['ball'] and track['ball'][str(f)][2] >= CONFIDENT]
        steps = [float(np.hypot(q[0] - p[0], q[1] - p[1])) for p, q in zip(points, points[1:])]
        h['contact_motion'] = dict(points=len(points), max_step_px=round(max(steps, default=0.0), 1),
                                   static=max(steps, default=0.0) <= STATIC_STEP_PX)
        h['start_of_play'] = dict(
            # Nobody's hit was measured since the last cut (or the start): nothing could have been returned.
            first_hit_since_cut=not any(k['contact_seconds'] > since for k in hits[:n]),
            since_seconds=round(since, 3), toss=_toss(track, h, since))
    return hits + implied_hits(track, hits, cuts)


def implied_hits(track, hits, cuts):
    """Hits the rally implies but the tracker missed: between two consecutive real (non-static) hits from the
    same end of the court, in one point, the other player must have hit the ball."""
    fps = track['fps']
    real = [h for h in hits if not h['contact_motion']['static'] or h['start_of_play']['first_hit_since_cut']]
    out = []
    for a, b in zip(real, real[1:]):
        gap = b['contact_seconds'] - a['contact_seconds']
        if (a['hitter']['half'] != b['hitter']['half'] or not IMPLIED_MIN <= gap <= IMPLIED_MAX
                or any(a['contact_seconds'] < c <= b['contact_seconds'] for c in cuts)):
            continue
        mid = (a['contact_seconds'] + b['contact_seconds']) / 2
        frame = int(round(mid * fps))
        people = [p for p in track['persons'].get(str(frame), []) if p['height'] >= 10]
        other = 'near' if a['hitter']['half'] == 'far' else 'far'
        divide = track.get('frame_height', 360) * 0.45
        ends = [p for p in people if (p['box'][3] < divide) == (other == 'far')]
        person = max(ends, key=lambda p: p['height']) if ends else dict(box=[0, 0, 0, 0], colours=[])
        out.append(dict(
            contact_seconds=round(mid, 3), contact_frame=frame,
            window_seconds=[round(a['contact_seconds'] + 0.3, 3), round(b['contact_seconds'] - 0.3, 3)], points=0,
            hitter=dict(box=person['box'], half=other, colours=person['colours']),
            incoming=dict(from_opponent=True, points_at_opponent=0, latest_seconds=a['contact_seconds'], points_seen_before=0),
            side=dict(image_side='unclear', offset_px=0.0, offset_heights=0.0, share_same_side=0.0),
            contact_motion=dict(points=0, max_step_px=None, static=False),
            start_of_play=dict(first_hit_since_cut=False, since_seconds=None, toss=dict(detected=False, points=0)),
            implied=dict(between=[a['hit_id'], b['hit_id']], note=(
                f'{a["hit_id"]} ({a["contact_seconds"]}s) and {b["hit_id"]} ({b["contact_seconds"]}s) are both at the '
                f'{a["hitter"]["half"]} end and the point continued, so the {other} player hit the ball in between; '
                'the tracker did not see that contact. Find it in the frames.'))))
    for n, h in enumerate(out):
        h['hit_id'] = f'I{n + 1:02d}'
    return out


def _toss(track, hit, since):
    """The ball in the TOSS_SECONDS before contact: held nearly still above the hitter's head (a toss), or
    not. In a high broadcast view a ball arriving from the far end also appears above a near player, but
    it travels in from far away; a toss stays at the hitter."""
    fps = track['fps']
    x0, y0, x1, y1 = hit['hitter']['box']
    height, width, cx, cy = max(y1 - y0, 1), x1 - x0, (x0 + x1) / 2, (y0 + y1) / 2
    first = max(int(since * fps) + 1, hit['contact_frame'] - int(TOSS_SECONDS * fps))
    points = [track['ball'][str(f)][:2] for f in range(first, hit['contact_frame'])
              if str(f) in track['ball'] and track['ball'][str(f)][2] >= CONFIDENT]
    if not points:
        return dict(detected=False, points=0)
    xy = np.asarray(points, float)
    above = int(sum(y < y0 + 0.15 * height and abs(x - cx) <= width for x, y in xy))
    spread = [round(float(np.ptp(xy[:, 0])) / height, 2), round(float(np.ptp(xy[:, 1])) / height, 2)]
    start = round(float(np.hypot(xy[0, 0] - cx, xy[0, 1] - cy)) / height, 2)
    detected = (len(xy) >= TOSS_MIN_POINTS and above >= TOSS_ABOVE * len(xy)
                and max(spread) <= TOSS_SPREAD and start <= TOSS_START)
    return dict(detected=bool(detected), points=len(xy), above_head=above, spread_heights=spread,
                start_distance_heights=start)


def hits_report(inspector, video_path, net_y, cuts_seconds=(), timeout=1800):
    """Run (or reuse) the tracks, find hits, and write them as a candidates report for workflow_candidates."""
    video = inspector._load(video_path)
    if net_y is not None and not 0 < float(net_y) < video['height']:
        raise ValueError('net_y (optional): the y (source pixels) of the net line where it crosses the court')
    track = tracks(inspector, video_path, timeout)
    track.setdefault('frame_height', video['height'])
    # Detected cuts are always used; the agent's may add ones the detector missed (e.g. a dissolve).
    cuts_seconds = sorted(set(track.get('detected_cuts_seconds', [])) | set(float(c) for c in (cuts_seconds or ())))
    hits = analyse(track, None if net_y is None else float(net_y), cuts_seconds)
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
        d.text((3, 15), f"side {h['side']['image_side']} {h['side']['offset_px']:+.0f}px  incoming "
                        f"{'yes' if h['incoming']['from_opponent'] else 'NO'}", fill=(200, 230, 255))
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
