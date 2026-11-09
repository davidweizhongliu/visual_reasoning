"""Ball contact CANDIDATES in a volleyball rally from a ball tracker (volleyball_contact_v4, contact_ledger).

The ball is a few pixels wide in broadcast footage, so it is found by the WASB-SBDT ResTrackNetV2 volleyball
checkpoint (nttcom/WASB-SBDT, MIT; volleyball_ball_root/adapter.py), run once per video CONTENT and cached. It is
detected on only part of the frames, and the camera pans.

Camera pan: between consecutive frames, background corners are tracked (Lucas-Kanade) and a similarity transform
(shift, rotation, zoom) is fitted with RANSAC, so players and the ball moving against the background are outliers.
Chaining these maps every frame into the coordinates of the first frame of its shot (a scene cut, or a frame where
the fit fails, starts a new shot). Ball positions are compared in those compensated coordinates, so a pan does
not look like a change of the ball's direction.

Candidates (they over-include; the agent decides every one from frames):
  direction   at every junction between two consecutive detections, a quadratic in time is fitted to the
              detections just before it and to those just after it (a ball in free flight follows a smooth,
              locally parabolic path), and the two velocities at the junction are compared. Under free flight
              their difference is noise only; its variance follows from the fits and from the measured scatter
              of the track (below), so the squared difference over that variance is chi-square with 2 degrees of
              freedom. A junction is a candidate when it exceeds the 3-sigma level of that distribution
              (tail probability 0.27%): a bound set by the measured noise, not tuned.
  gap         every stretch of two or more frames without a detection between detections (a contact can hide in
              it: the ball is often lost at the moment it meets a player), every single missed frame whose
              junction could not be tested, and the undetected stretch before the first / after the last
              detection of a shot. No person detector is run, so gaps are not filtered by player proximity:
              every gap is listed (a superset of the gaps near or between players).
Measured scatter: over every run of WINDOW consecutive detections a quadratic per axis is fitted; the residual
variance per degree of freedom of each window is a noise estimate, and their MEDIAN (free flight dominates a
rally; a window spanning a contact is an outlier) divided by the median of chi-square/dof gives sigma. It never
goes below the detector's quantisation (one heatmap pixel in source pixels / sqrt(12)).
Strongest junction (volleyball_contact_v4): every candidate reports the junction inside it with the largest
statistic (strongest_junction: frames, seconds, over_bound, turn) and measured_turn = that junction exceeds the bound.
A measured turn is a measured change of the ball's velocity: workflow.py lets it be dismissed only with
unchanged_evidence. frame_transforms() keeps every frame's map into its shot's reference coordinates so that person
boxes can be compared with the compensated ball (the close-touch check).
ball_path() gives the ball's position in any frame (detected, interpolated or held) for the contact frames, the
reach checks and the touch views (people.py).
Nothing here knows any answer.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
BALL_BUILD = Path(os.environ.get('VR_BALL_BUILD', '/scratch/gpfs/KARTHIKN/dl3533/visual_reasoning/tools/video_mcp_inference/'
                                 'jobs/135214280d9f63d751e7c53af5395900dc45d9d95a24cb2a577e976393b74f23/build'))
VBALL_ROOT = HERE / 'volleyball_ball_root'
VBALL_REPO = Path(os.environ.get('VR_VBALL_REPO', str(HERE.parent.parent / 'models' / 'WASB-SBDT')))
MODEL = 'nttcom/WASB-SBDT restracknetv2_volleyball_best (MIT)'
# Structural choices (fixed a priori, not fitted to any clip):
WINDOW = 5             # detections per noise window (a quadratic per axis leaves 2 x (5 - 3) = 4 dof)
SIDE = 4               # at most this many detections on each side of a junction
SIDE_SPAN = 2 * SIDE   # ... within this many frames of the junction's own detection
MIN_SIDE = 3           # a quadratic needs 3 points; fewer = the junction cannot be tested
GAP_FRAMES = 2         # undetected frames that make a gap candidate on their own
P_TAIL = 0.0027        # two-sided 3-sigma tail probability
BOUND = -2.0 * math.log(P_TAIL)  # chi-square(2) survival is exp(-x/2): the 3-sigma level, about 11.8
MIN_INLIERS = 8        # background points a pan fit needs; fewer = the shot is broken there
CUT_MIN, CUT_FACTOR = 5.0, 8.0   # scene cut rule shared with ball_hits.py (whole-frame grey change spike)


def _chi2_median_per_dof(k):
    """Median of chi-square(k) / k (Wilson-Hilferty)."""
    return (1 - 2 / (9 * k)) ** 3


# -- measurement -------------------------------------------------------------------------------
def _python(build):
    found = sorted((build / 'python').glob('cpython-3.10*/bin/python3.10'))
    if not found:
        raise RuntimeError(f'model build python not found under {build}/python')
    return str(found[0])


def run_detector(source, out_dir, timeout=1800):
    """Run the adapter (CPU unless VR_VBALL_DEVICE=cuda); returns its predictions.json payload."""
    env = dict(PATH='/usr/bin:/bin', HOME=os.environ.get('HOME', '/tmp'),
               PYTHONPATH=str(BALL_BUILD / 'venv/lib/python3.10/site-packages'),
               CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '') if
               os.environ.get('VR_VBALL_DEVICE') == 'cuda' else '')
    device = 'cuda' if os.environ.get('VR_VBALL_DEVICE') == 'cuda' else 'cpu'
    proc = subprocess.run([_python(BALL_BUILD), str(VBALL_ROOT / 'adapter.py'), '--video', str(source), '--output',
                           str(out_dir), '--repo', str(VBALL_REPO), '--device', device],
                          env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError('ball model run failed: ' + (proc.stderr or proc.stdout)[-600:])
    return json.loads((Path(out_dir) / 'predictions.json').read_text())


def camera_motion(source):
    """Per frame k >= 1: the similarity [a, b, tx, ty] (x' = a x - b y + tx, y' = b x + a y + ty) taking frame k-1
    coordinates to frame k, fitted on tracked background corners with RANSAC, and its inlier count; plus the
    whole-frame grey change used for scene cuts."""
    import cv2
    cap = cv2.VideoCapture(str(source))
    motion, inliers, diffs = [None], [0], [0.0]
    previous, prev_small = None, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(grey, (64, 36)).astype(np.float32)
        if previous is not None:
            diffs.append(float(np.abs(small - prev_small).mean()))
            pts = cv2.goodFeaturesToTrack(previous, maxCorners=400, qualityLevel=0.01, minDistance=8)
            fit, count = None, 0
            if pts is not None and len(pts) >= MIN_INLIERS:
                nxt, status, _ = cv2.calcOpticalFlowPyrLK(previous, grey, pts, None)
                good = status.ravel() == 1
                if good.sum() >= MIN_INLIERS:
                    matrix, mask = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC)
                    count = int(mask.sum()) if mask is not None else 0
                    if matrix is not None and count >= MIN_INLIERS:
                        fit = [float(matrix[0, 0]), float(matrix[1, 0]), float(matrix[0, 2]), float(matrix[1, 2])]
            motion.append(fit)
            inliers.append(count)
        previous, prev_small = grey, small
    cap.release()
    return motion, inliers, diffs


def tracks(inspector, video_path, timeout=1800):
    """Ball detections and camera motion for the whole video, computed once per video CONTENT and shared by every
    workspace and run (VR_VBALL_SHARED_CACHE, default volleyball_track_cache/ here); concurrent callers wait on a
    lock instead of each running the model."""
    import fcntl
    video = inspector._load(video_path)
    source = Path(video.get('decode_path') or video['path'])
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    shared_dir = Path(os.environ.get('VR_VBALL_SHARED_CACHE') or HERE / 'volleyball_track_cache')
    shared_dir.mkdir(exist_ok=True)
    shared = shared_dir / f'{digest.hexdigest()}.json'
    with (shared_dir / f'{digest.hexdigest()}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if shared.is_file():
            return json.loads(shared.read_text())
        with tempfile.TemporaryDirectory(prefix='vball_') as tmp:
            payload = run_detector(source, Path(tmp) / 'ball', timeout)
        result = build_track(payload, *camera_motion(source), seconds=video['elapsed'])
        temporary = shared.with_suffix('.tmp')
        temporary.write_text(json.dumps(result))
        temporary.replace(shared)
        return result


def build_track(payload, motion, inliers, diffs, seconds):
    """The cached track: {frames, seconds, width, height, heatmap_px, ball: {frame: [x, y, mass]}, motion, inliers,
    breaks (frames that start a new shot), models}."""
    n = min(len(payload['records']), len(motion), len(seconds))
    ball = {str(r['frame_index']): [r['ball']['x'], r['ball']['y'], r['ball']['mass']]
            for r in payload['records'][:n] if r.get('ball')}
    base = float(np.median(diffs[:n])) if n else 0.0
    breaks = []
    for i in range(1, n):
        d = diffs[i]
        spike = d >= CUT_MIN and d >= CUT_FACTOR * max(base, diffs[i - 1], diffs[i + 1] if i + 1 < n else 0.0)
        if spike or motion[i] is None:
            breaks.append(i)
    return dict(frames=n, seconds=[round(float(s), 4) for s in seconds[:n]], width=payload['width'],
                height=payload['height'], heatmap_px=payload['heatmap_px'], ball=ball, motion=motion[:n],
                inliers=inliers[:n], breaks=breaks, models=dict(ball=MODEL, camera='LK corners + RANSAC similarity'))


# -- analysis (pure) ---------------------------------------------------------------------------
def _matrix(p):
    a, b, tx, ty = p
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1.0]])


def shots(track):
    """[(first, last)] frame ranges without a scene cut or failed pan fit inside."""
    edges = [0] + [b for b in track.get('breaks', []) if 0 < b < track['frames']] + [track['frames']]
    return [(a, b - 1) for a, b in zip(edges, edges[1:]) if b - 1 >= a]


def to_reference(track):
    """{frame: 3x3 matrix} taking frame coordinates to the coordinates of the first frame of its shot."""
    out = {}
    for first, last in shots(track):
        current = np.eye(3)
        out[first] = current
        for k in range(first + 1, last + 1):
            step = track['motion'][k]
            current = current @ (np.linalg.inv(_matrix(step)) if step else np.eye(3))
            out[k] = current
    return out


def _apply(m, xy):
    v = m @ np.array([xy[0], xy[1], 1.0])
    return v[:2] / v[2]


def _fit(ts, ps, t_at):
    """Quadratic per axis through (ts, ps) centred at t_at: position, velocity at t_at, the velocity's variance
    factor (multiply by sigma^2), and the residual sum of squares."""
    ts = np.asarray(ts, float) - t_at
    X = np.stack([np.ones_like(ts), ts, ts ** 2], 1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    coef = XtX_inv @ X.T @ np.asarray(ps, float)
    rss = float(((X @ coef - ps) ** 2).sum())
    return coef[0], coef[1], float(XtX_inv[1, 1]), rss


def noise(points, quantum):
    """sigma (source px, compensated) from the scatter of every WINDOW-detection run about its own quadratic."""
    per_dof = []
    for run in points:
        for s in range(0, len(run) - WINDOW + 1):
            win = run[s:s + WINDOW]
            if win[-1][0] - win[0][0] > 2 * (WINDOW - 1):
                continue
            ts = [w[1] for w in win]
            ps = np.array([w[2] for w in win])
            _, _, _, rss = _fit(ts, ps, float(np.mean(ts)))
            per_dof.append(rss / (2 * (WINDOW - 3)))
    floor = quantum / math.sqrt(12)
    if len(per_dof) < 3:
        return dict(sigma_px=round(floor, 3), windows=len(per_dof), source='quantisation floor only (fewer than 3 '
                    'free-flight windows to measure)')
    measured = math.sqrt(float(np.median(per_dof)) / _chi2_median_per_dof(2 * (WINDOW - 3)))
    return dict(sigma_px=round(max(measured, floor), 3), measured_px=round(measured, 3), floor_px=round(floor, 3),
                windows=len(per_dof), source=f'median residual of {len(per_dof)} {WINDOW}-detection quadratic fits')


def analyse(track):
    """Candidates from the cached track (no models). Returns dict(candidates, junctions, noise, bound, pan)."""
    ref = to_reference(track)
    secs = track['seconds']
    ball = {int(k): v for k, v in track['ball'].items()}
    runs, all_points = [], []
    for first, last in shots(track):
        run = [(f, secs[f], _apply(ref[f], ball[f][:2])) for f in range(first, last + 1) if f in ball]
        runs.append((first, last, run))
        all_points.append(run)
    noise_ = noise(all_points, track.get('heatmap_px', 1.0))
    sigma2 = noise_['sigma_px'] ** 2
    fps = (len(secs) - 1) / max(secs[-1] - secs[0], 1e-6) if len(secs) > 1 else 25.0
    junctions, spans = [], []
    for first, last, run in runs:
        if not run:
            if last - first + 1 >= GAP_FRAMES:
                spans.append(dict(start=first, end=last, kind='gap', why=f'no ball detected in this shot '
                                  f'({last - first + 1} frames)'))
            continue
        if run[0][0] - first >= GAP_FRAMES:
            spans.append(dict(start=first, end=run[0][0], kind='gap',
                              why=f'before the first detection of the shot ({run[0][0] - first} frames)'))
        if last - run[-1][0] >= GAP_FRAMES:
            spans.append(dict(start=run[-1][0], end=last, kind='gap',
                              why=f'after the last detection of the shot ({last - run[-1][0]} frames)'))
        for i in range(len(run) - 1):
            fa, fb = run[i][0], run[i + 1][0]
            left = [p for p in run[max(0, i - SIDE + 1):i + 1] if fa - p[0] <= SIDE_SPAN]
            right = [p for p in run[i + 1:i + 1 + SIDE] if p[0] - fb <= SIDE_SPAN]
            t_at = (run[i][1] + run[i + 1][1]) / 2
            missing = fb - fa - 1
            item = dict(frames=[fa, fb], seconds=[round(run[i][1], 3), round(run[i + 1][1], 3)], missing=missing)
            if len(left) >= MIN_SIDE and len(right) >= MIN_SIDE:
                _, vl, gl, _ = _fit([p[1] for p in left], np.array([p[2] for p in left]), t_at)
                _, vr, gr, _ = _fit([p[1] for p in right], np.array([p[2] for p in right]), t_at)
                dv = vr - vl
                stat = float(dv @ dv / (sigma2 * (gl + gr)))
                cos = float(vl @ vr / max(np.linalg.norm(vl) * np.linalg.norm(vr), 1e-9))
                item.update(statistic=round(stat, 2), over_bound=round(stat / BOUND, 2),
                            turn_deg=round(math.degrees(math.acos(max(-1.0, min(1.0, cos)))), 1),
                            speed_before_px_per_frame=round(float(np.linalg.norm(vl)) / fps, 2),
                            speed_after_px_per_frame=round(float(np.linalg.norm(vr)) / fps, 2))
                if stat > BOUND:
                    spans.append(dict(start=fa, end=fb, kind='direction',
                                      why=f'velocity change {item["turn_deg"]} deg, {item["speed_before_px_per_frame"]}'
                                          f' -> {item["speed_after_px_per_frame"]} px/frame ({item["over_bound"]}x '
                                          'the noise bound)', stat=stat))
            else:
                item['statistic'] = None
                if missing >= 1:
                    spans.append(dict(start=fa, end=fb, kind='gap',
                                      why=f'{missing} undetected frame(s); too few detections around it to test '
                                          'the direction'))
            if missing >= GAP_FRAMES and not any(s['start'] == fa and s['end'] == fb and s['kind'] == 'gap' for s in spans):
                spans.append(dict(start=fa, end=fb, kind='gap', why=f'ball not detected for {missing} frames'))
            junctions.append(item)
    spans.sort(key=lambda s: (s['start'], s['end']))
    merged = []
    for s in spans:
        if merged and s['start'] <= merged[-1]['end']:
            m = merged[-1]
            m['end'] = max(m['end'], s['end'])
            m['kinds'].add(s['kind'])
            m['why'].append(s['why'])
            m['stat'] = max(m['stat'], s.get('stat', 0.0))
        else:
            merged.append(dict(start=s['start'], end=s['end'], kinds={s['kind']}, why=[s['why']], stat=s.get('stat', 0.0)))
    candidates = []
    for n, m in enumerate(merged):
        ends = {}
        for name, f in (('ball_at_start_xy', m['start']), ('ball_at_end_xy', m['end'])):
            if f in ball:
                ends[name] = [round(ball[f][0], 1), round(ball[f][1], 1)]
        inside = [j for j in junctions if j.get('statistic') is not None
                  and m['start'] <= j['frames'][0] and j['frames'][1] <= m['end']]
        strongest = max(inside, key=lambda j: j['statistic']) if inside else None
        extra = {}
        if strongest is not None:
            extra = dict(strongest_junction=dict(frames=strongest['frames'], seconds=strongest['seconds'],
                                                 over_bound=strongest['over_bound'], turn_deg=strongest['turn_deg']),
                         measured_turn=strongest['statistic'] > BOUND)
        else:
            extra = dict(measured_turn=False)
        candidates.append(dict(candidate=f'C{n + 1}', start_frame=m['start'], end_frame=m['end'],
                               start_seconds=round(secs[m['start']], 3), end_seconds=round(secs[m['end']], 3),
                               kinds=sorted(m['kinds']), why=m['why'],
                               **({'over_bound': round(m['stat'] / BOUND, 2)} if m['stat'] else {}), **ends, **extra))
    moved = [math.hypot(p[2], p[3]) for p in track['motion'] if p]
    pan = dict(compensated=True, method=track.get('models', {}).get('camera', 'similarity fit'),
               shots=len(shots(track)), breaks_frames=track.get('breaks', []),
               median_shift_px_per_frame=round(float(np.median(moved)), 2) if moved else None,
               max_shift_px_per_frame=round(float(max(moved)), 2) if moved else None)
    return dict(candidates=candidates, junctions=junctions, noise=noise_, bound=dict(
        chi2_dof=2, tail_probability=P_TAIL, value=round(BOUND, 2)), pan=pan,
        detected_frames=len(ball), frames=track['frames'])


def ball_path(track, frames):
    """{frame: (x, y, how)} in that frame's own pixels for the given frames: detected, interpolated between the
    nearest detections of the shot in compensated coordinates (then mapped back into the frame), or held from the
    nearest detection at the ends of a shot; None when the shot has no detection."""
    ref = to_reference(track)
    ball = {int(k): v for k, v in track['ball'].items()}
    shot_of = {}
    for first, last in shots(track):
        for f in range(first, last + 1):
            shot_of[f] = (first, last)
    import bisect
    detected = sorted(ball)
    out = {}
    for f in frames:
        if f in ball:
            out[f] = (ball[f][0], ball[f][1], 'detected')
            continue
        first, last = shot_of.get(f, (f, f))
        k = bisect.bisect_left(detected, f)
        before = [detected[k - 1]] if k > 0 and detected[k - 1] >= first else []
        after = [detected[k]] if k < len(detected) and detected[k] <= last else []
        if before and after:
            a, b = before[0], after[0]
            pa, pb = _apply(ref[a], ball[a][:2]), _apply(ref[b], ball[b][:2])
            w = (f - a) / (b - a)
            how = 'interpolated'
            p = (1 - w) * pa + w * pb
        elif before or after:
            g = (before or after)[0]
            p, how = _apply(ref[g], ball[g][:2]), 'held'
        else:
            out[f] = None
            continue
        x, y = _apply(np.linalg.inv(ref[f]), p)
        out[f] = (float(x), float(y), how)
    return out


def plot(track, result, width=1400, height=520):
    """BGR image: compensated ball x and y against time (dots = detections), the direction statistic per junction
    against its bound, candidates shaded and labelled, shot breaks as vertical lines."""
    import cv2
    img = np.full((height, width, 3), 255, np.uint8)
    secs = track['seconds']
    t0, t1 = secs[0], max(secs[-1], secs[0] + 1e-3)
    X = lambda t: int(50 + (width - 70) * (t - t0) / (t1 - t0))
    for c in result['candidates']:
        a, b = X(c['start_seconds']), X(c['end_seconds'])
        colour = (200, 225, 255) if 'direction' in c['kinds'] else (225, 235, 210)
        cv2.rectangle(img, (a, 0), (max(b, a + 2), height - 30), colour, -1)
        cv2.putText(img, c['candidate'], (a, 12 + 12 * (int(c['candidate'][1:]) % 2)), 0, 0.38, (0, 60, 160), 1)
    for f in track.get('breaks', []):
        cv2.line(img, (X(secs[f]), 0), (X(secs[f]), height - 30), (0, 0, 0), 1)
    ref = to_reference(track)
    pts = sorted((int(k), _apply(ref[int(k)], v[:2])) for k, v in track['ball'].items())
    lanes = [('x (compensated px, right = up)', 0), ('y (compensated px, drawn as in the image: up = up)', 1)]
    lane_h = (height - 60) // 3
    for k, (label, axis) in enumerate(lanes):
        top = 28 + k * lane_h
        vs = [p[axis] for _, p in pts] or [0.0]
        lo, hi = min(vs), max(vs)
        span = (hi - lo) or 1.0
        Y = ((lambda v: int(top + lane_h - 6 - (lane_h - 14) * (v - lo) / span)) if axis == 0 else
             (lambda v: int(top + 14 + (lane_h - 20) * (v - lo) / span)))
        for (fa, pa), (fb, pb) in zip(pts, pts[1:]):
            colour = (120, 40, 0) if fb == fa + 1 else (180, 180, 180)
            cv2.line(img, (X(secs[fa]), Y(pa[axis])), (X(secs[fb]), Y(pb[axis])), colour, 1)
        for f, p in pts:
            cv2.circle(img, (X(secs[f]), Y(p[axis])), 2, (120, 40, 0), -1)
        cv2.putText(img, label, (54, top + 10), 0, 0.42, (0, 0, 0), 1)
    top = 28 + 2 * lane_h
    Y = lambda v: int(top + lane_h - 6 - (lane_h - 14) * min(v, 3.0) / 3.0)
    cv2.line(img, (50, Y(1.0)), (width - 20, Y(1.0)), (0, 0, 220), 1)
    for j in result['junctions']:
        if j.get('statistic') is not None:
            x = X((j['seconds'][0] + j['seconds'][1]) / 2)
            cv2.line(img, (x, Y(0)), (x, Y(j['over_bound'])), (40, 120, 40), 2)
    cv2.putText(img, 'velocity change / noise bound (red line = bound, capped at 3)', (54, top + 10), 0, 0.42, (0, 0, 0), 1)
    step = max(1, int(round((t1 - t0) / 20)))
    for t in range(int(math.ceil(t0)), int(t1) + 1, step):
        cv2.line(img, (X(t), height - 30), (X(t), height - 24), (0, 0, 0), 1)
        cv2.putText(img, f'{t}s', (X(t) - 8, height - 10), 0, 0.38, (0, 0, 0), 1)
    return img


# -- volleyball_contact_v3: the compensated path for the block and ball-side checks ---------------------------
def reference_points(track):
    """{frame: [x_ref, y_ref, shot_first, up_x, up_y, scale]} for every detected frame: the ball in the coordinates
    of the first frame of its shot (pan compensated), the image's 'up' direction (0, -1) of that frame mapped into
    the same coordinates (unit vector), and the frame's scale relative to the reference (a zoom changes it)."""
    ref = to_reference(track)
    shot_of = {}
    for first, last in shots(track):
        for f in range(first, last + 1):
            shot_of[f] = first
    out = {}
    for k, v in track['ball'].items():
        f = int(k)
        if f not in ref:
            continue
        p = _apply(ref[f], v[:2])
        q = _apply(ref[f], (v[0], v[1] - 1.0))
        d = q - p
        n = float(np.hypot(*d)) or 1.0
        out[f] = [round(float(p[0]), 2), round(float(p[1]), 2), shot_of[f], round(float(d[0] / n), 4),
                  round(float(d[1] / n), 4), round(n, 4)]
    return out


def to_reference_xy(track, frame, xy):
    """A point of frame `frame` (its own pixels) in the coordinates of its shot's first frame, and that shot."""
    ref = to_reference(track)
    first = max(a for a, b in shots(track) if a <= frame)
    return [float(v) for v in _apply(ref[frame], xy)], first


def turn_at(points, frame, sigma, slack=2):
    """Did the ball's velocity change around `frame`? points: {frame: [x_ref, y_ref, shot, ...]} (detections,
    compensated). Every junction between consecutive detections of one shot that lies within `slack` frames of
    `frame` (or spans it) is tested as in analyse(): a quadratic before and one after, velocities compared against
    the measured noise (chi-square, 2 dof, 3-sigma bound). Returns dict(tested, statistic (max), over_bound,
    changed, frames) - tested False when no junction there has MIN_SIDE detections on both sides."""
    frames = sorted(points)
    shot = points[min(frames, key=lambda g: abs(g - frame))][2] if frames else None
    before = [g for g in frames if frame - SIDE_SPAN <= g < frame and points[g][2] == shot]
    after = [g for g in frames if frame < g <= frame + SIDE_SPAN and points[g][2] == shot]
    if len(before) < MIN_SIDE or len(after) < MIN_SIDE:   # the ball is not measured on both sides of the touch
        return dict(tested=False, statistic=None, over_bound=None, changed=None, frames=[])
    best, tested_at = None, []
    for i in range(len(frames) - 1):
        fa, fb = frames[i], frames[i + 1]
        if points[fa][2] != points[fb][2]:
            continue
        if not (fa - slack <= frame <= fb + slack):
            continue
        if fb < frame - slack or fa > frame + slack:
            continue
        shot = points[fa][2]
        run = [g for g in frames if points[g][2] == shot]
        j = run.index(fa)
        left = [g for g in run[max(0, j - SIDE + 1):j + 1] if fa - g <= SIDE_SPAN]
        right = [g for g in run[j + 1:j + 1 + SIDE] if g - fb <= SIDE_SPAN]
        if len(left) < MIN_SIDE or len(right) < MIN_SIDE:
            continue
        t_at = (fa + fb) / 2.0
        _, vl, gl, _ = _fit([float(g) for g in left], np.array([points[g][:2] for g in left], float), t_at)
        _, vr, gr, _ = _fit([float(g) for g in right], np.array([points[g][:2] for g in right], float), t_at)
        dv = vr - vl
        stat = float(dv @ dv / (max(sigma, 1e-6) ** 2 * (gl + gr)))
        tested_at.append([fa, fb])
        if best is None or stat > best:
            best = stat
    if best is None:
        return dict(tested=False, statistic=None, over_bound=None, changed=None, frames=[])
    return dict(tested=True, statistic=round(best, 2), over_bound=round(best / BOUND, 2), changed=best > BOUND,
                frames=tested_at)


def side_of(point, net, height_px):
    """Which side of the net a detected ball is on (see workflow.py, ball side). point: [x_ref, y_ref, shot, up_x,
    up_y, scale]; net: {a, b (two floor points under the net, reference coordinates), sign {team: +1/-1}, margin}.
    Returns (signed distance, set of teams the ball's GROUND point can be on). The ball's image point lies its
    height above its ground point along the image's up direction, so its ground point is at distance d - h*lean for
    some h in [0, height_px * scale] (lean = the up direction's component across the line): on the side the up
    direction points away from, a ball is certainly on that side; on the other side it is certain only when even a
    ball as high as the whole frame could not have been lifted there from the far side."""
    a, b = np.asarray(net['a'], float), np.asarray(net['b'], float)
    d_ab = b - a
    n = np.array([-d_ab[1], d_ab[0]]) / max(float(np.hypot(*d_ab)), 1e-9)
    p = np.asarray(point[:2], float)
    d = float(n @ (p - a))
    lean = float(n @ np.asarray(point[3:5], float))
    h = float(height_px) * float(point[5] if len(point) > 5 else 1.0)
    lo, hi = sorted((d, d - h * lean))
    m = float(net['margin'])
    teams = set()
    for team, sign in net['sign'].items():
        if sign > 0 and hi > -m:
            teams.add(team)
        if sign < 0 and lo < m:
            teams.add(team)
    return d, teams


# -- volleyball_contact_v4: frame maps for comparing person boxes with the compensated ball ---------------------
def frame_transforms(track):
    """{frame: [m00, m01, m02, m10, m11, m12, shot_first]}: the similarity taking that frame's pixels into the
    coordinates of the first frame of its shot (the ones reference_points() uses)."""
    ref = to_reference(track)
    out = {}
    for first, last in shots(track):
        for f in range(first, last + 1):
            m = ref[f]
            out[f] = [round(float(v), 6) for v in (m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2])] + [first]
    return out
