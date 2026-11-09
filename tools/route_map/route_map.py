#!/usr/bin/env python3
"""route_map: the camera's walking route through a video, from classical visual odometry (no learned model).

For egocentric / handheld clips: where the camera walked, where it turned (left/right/around) and when, and how to get
from the end of the clip (or any time) back to where the camera was at an earlier time.

Method: frames are sampled at --fps (default 3) at 640 px width; consecutive frames are matched with SIFT; an
essential matrix (RANSAC, approximate intrinsics: horizontal field of view --hfov, default 70 deg) gives the camera's
rotation; its yaw is integrated into a heading. A pair counts as WALKING when the matches are not explained by a pure
rotation (homography inliers clearly below essential-matrix inliers, i.e. there is parallax) and the image is not
static. Turns are persistent heading changes while walking (median-smoothed over --smooth seconds), so a brief look to
the side and back is not a turn. Distances are in 'steps' (one per walking sample), not metres: relative lengths only.

Limits: heading drifts slowly (a few degrees per minute is typical); cuts, very dark or textureless frames and
fast whip-pans break the chain (reported as gaps); stairs/escalators/lifts are not modelled.

Usage:
  route_map VIDEO [--start S] [--end E] [--fps 3] [--back-to T] [--out DIR]
Prints a JSON summary; writes DIR/route_map.png (top-down path, time labels, turns) unless --out is '-'.
"""
import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height:format=duration', '-of', 'json', path],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d['streams'][0]
    return int(s['width']), int(s['height']), float(d['format']['duration'])


def frames(path, start, end, fps, width):
    w0, h0, _ = probe(path)
    w = width
    h = int(round(h0 * w / w0 / 2)) * 2
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-ss', f'{start:.3f}', '-to', f'{end:.3f}', '-i', path,
           '-vf', f'fps={fps},scale={w}:{h}', '-pix_fmt', 'gray', '-f', 'rawvideo', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h
    k = 0
    while True:
        buf = proc.stdout.read(n)
        if len(buf) < n:
            break
        yield start + k / fps, np.frombuffer(buf, np.uint8).reshape(h, w)
        k += 1
    proc.wait()


def pair_motion(sift, matcher, K, a, b):
    """yaw change in degrees (+ = turning right), walking flag, quality note."""
    ka, da = a
    kb, db = b
    if da is None or db is None or len(ka) < 40 or len(kb) < 40:
        return None, False, 'few features'
    good = []
    for m in matcher.knnMatch(da, db, k=2):
        if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
            good.append(m[0])
    if len(good) < 30:
        return None, False, 'few matches'
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    flow = np.median(np.linalg.norm(pb - pa, axis=1))
    # Rotation from the dominant homography: for a pure rotation (or a distant background while walking) image motion
    # is H = K R K^-1, so R ~ K^-1 H K. The essential matrix is degenerate for pure rotation, so it is used only to
    # decide whether there is parallax (walking), not for the heading.
    H, hmask = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)
    if H is None:
        return None, False, 'no homography'
    M = np.linalg.inv(K) @ H @ K
    d = np.linalg.det(M)
    if d <= 0:
        return None, False, 'bad rotation'
    M /= np.cbrt(d)
    # M ~ R mapping camera-1 rays to camera-2 rays (x right, y down, z forward). For a camera turning right by theta,
    # R = [[c,0,-s],[0,1,0],[s,0,c]] (scene moves left), so theta = atan2(M20 - M02, M00 + M22): + = turning right.
    # Checked with a true rotation homography in --selftest.
    yaw = math.degrees(math.atan2(M[2, 0] - M[0, 2], M[0, 0] + M[2, 2]))
    h_in = int(hmask.sum()) if hmask is not None else 0
    E, emask = cv2.findEssentialMat(pa, pb, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    e_in = int(emask.sum()) if (E is not None and emask is not None) else 0
    parallax = e_in > 0 and h_in < 0.85 * e_in
    walking = bool(parallax and flow > 1.0)
    return yaw, walking, ''


def analyse(path, start, end, fps, hfov, smooth):
    sift = cv2.SIFT_create(nfeatures=1500)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    times, yaws, walks, gaps = [], [], [], []
    prev = None
    K = None
    for t, img in frames(path, start, end, fps, 640):
        if K is None:
            h, w = img.shape
            f = (w / 2) / math.tan(math.radians(hfov) / 2)
            K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
        feats = sift.detectAndCompute(img, None)
        if prev is not None:
            yaw, walking, note = pair_motion(sift, matcher, K, prev[1], feats)
            if yaw is None:
                gaps.append(round(t, 2))
                yaw, walking = 0.0, False
            times.append(t)
            yaws.append(yaw)
            walks.append(walking)
        prev = (t, feats)
    if not times:
        raise SystemExit('No frames decoded in the requested window')
    times = np.array(times)
    heading = np.cumsum(yaws)                      # camera heading, deg, + = clockwise (right)
    walks = np.array(walks)
    # Travel heading: median-smoothed camera heading over walking samples only.
    win = max(1, int(round(smooth * fps)))
    travel = heading.copy()
    for i in range(len(heading)):
        sel = slice(max(0, i - win // 2), i + win // 2 + 1)
        hs = heading[sel][walks[sel]]
        travel[i] = np.median(hs) if len(hs) else (travel[i - 1] if i else heading[i])
    # Path: one unit step per walking sample along the travel heading (north = initial heading).
    xs, ys = [0.0], [0.0]
    for i in range(len(times)):
        step = 1.0 if walks[i] else 0.0
        a = math.radians(travel[i])
        xs.append(xs[-1] + step * math.sin(a))
        ys.append(ys[-1] + step * math.cos(a))
    xs, ys = np.array(xs[1:]), np.array(ys[1:])
    turns = find_turns(times, travel, walks)
    return dict(times=times, heading=heading, travel=travel, walks=walks, xs=xs, ys=ys, turns=turns, gaps=gaps)


def find_turns(times, travel, walks):
    """Persistent changes of travel heading of >= 40 deg, measured between walking stretches."""
    turns = []
    ref_i = 0
    i = 1
    while i < len(times):
        d = travel[i] - travel[ref_i]
        if abs(d) >= 40:
            j = i
            while j + 1 < len(times) and abs(travel[j + 1] - travel[ref_i]) > abs(travel[j] - travel[ref_i]) - 2:
                j += 1
            d = travel[j] - travel[ref_i]
            kind = 'turn around' if abs(d) >= 140 else ('right' if d > 0 else 'left')
            turns.append(dict(time_s=round(float(times[i]), 1), until_s=round(float(times[j]), 1),
                              angle_deg=int(round(d)), kind=kind))
            ref_i = j
            i = j + 1
            continue
        if walks[i] and abs(d) < 15:
            ref_i = i
        i += 1
    return turns


DPVO_PYTHON = os.environ.get('ROUTE_MAP_DPVO_PYTHON', '/scratch/gpfs/KARTHIKN/dl3533/conda/envs/dpvo/bin/python')


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def analyse_dpvo(path, start, end, fps, hfov, smooth):
    """Learned visual odometry (DPVO): 3D camera poses -> ground-plane path, walking direction from actual motion."""
    backend = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dpvo_backend.py')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('ROUTE_MAP_GPU', '0'))
    out = subprocess.run([DPVO_PYTHON, backend, path, str(start), str(end), str(fps), str(hfov)],
                         capture_output=True, text=True, env=env)
    if out.returncode:
        raise SystemExit('DPVO failed: ' + out.stderr[-800:])
    d = json.loads(out.stdout.strip().splitlines()[-1])
    times = np.array(d['times'], float)
    P = np.array(d['poses'], float)
    pos = P[:, :3]
    Rs = [quat_to_R(q) for q in P[:, 3:]]
    up = np.mean([R @ np.array([0.0, -1.0, 0.0]) for R in Rs], axis=0)       # camera held roughly upright
    up /= np.linalg.norm(up)
    f0 = Rs[0] @ np.array([0.0, 0.0, 1.0])
    north = f0 - up * (f0 @ up)
    north /= np.linalg.norm(north)
    east = np.cross(north, up)
    xs, ys = pos @ east, pos @ north
    cam = np.degrees(np.unwrap([math.atan2((R @ [0, 0, 1.0]) @ east, (R @ [0, 0, 1.0]) @ north) for R in Rs]))
    # Speed over ~1 s; walking when clearly above the clip's typical moving speed scale.
    lag = max(1, int(round(fps)))
    sp = np.zeros(len(times))
    for i in range(len(times)):
        j = min(len(times) - 1, i + lag)
        k = max(0, j - lag)
        sp[i] = math.hypot(xs[j] - xs[k], ys[j] - ys[k]) / max(times[j] - times[k], 1e-6)
    scale = np.percentile(sp, 75) if np.percentile(sp, 75) > 0 else 1.0
    walks = sp > 0.35 * scale
    # Travel heading: direction of displacement over ~smooth seconds while walking; camera heading otherwise.
    win = max(1, int(round(smooth * fps / 2)))
    travel = np.zeros(len(times))
    last = cam[0]
    for i in range(len(times)):
        a, b = max(0, i - win), min(len(times) - 1, i + win)
        dx, dy = xs[b] - xs[a], ys[b] - ys[a]
        if walks[i] and math.hypot(dx, dy) > 0.5 * scale * (times[b] - times[a]):
            ang = math.degrees(math.atan2(dx, dy))
            last = last + ((ang - last + 180) % 360 - 180)
        travel[i] = last
    unit = np.median(sp[walks]) / fps if walks.any() else 1.0            # distance per walking sample ~ 1 step
    xs, ys = (xs - xs[0]) / unit, (ys - ys[0]) / unit
    return dict(times=times, heading=cam, travel=travel, walks=walks, xs=xs, ys=ys,
                turns=find_turns(times, travel, walks), gaps=[])


def at(r, t):
    return int(np.argmin(np.abs(r['times'] - t)))


def back_route(r, t_back):
    """Directions from the end of the window back to where the camera was at t_back."""
    k = at(r, t_back)
    end = len(r['times']) - 1
    dx, dy = r['xs'][k] - r['xs'][end], r['ys'][k] - r['ys'][end]
    dist = math.hypot(dx, dy)
    facing = r['travel'][end]
    bearing = (math.degrees(math.atan2(dx, dy)) - facing + 540) % 360 - 180   # 0 ahead, + right, - left
    side = ('ahead' if abs(bearing) < 30 else 'behind' if abs(bearing) > 150 else
            ('ahead-right' if bearing > 0 else 'ahead-left') if abs(bearing) < 75 else
            ('right' if bearing > 0 else 'left') if abs(bearing) < 105 else
            ('behind-right' if bearing > 0 else 'behind-left'))
    walked = float(np.sum(r['walks'][k:]))
    later = [t for t in r['turns'] if t['time_s'] > r['times'][k]]
    retrace = ['turn around (to walk back the way you came)']
    for t in reversed(later):
        if t['kind'] == 'turn around':
            retrace.append(f"turn around (you turned around at {t['time_s']} s)")
        else:
            rev = 'left' if t['kind'] == 'right' else 'right'
            retrace.append(f"turn {rev} ~{abs(t['angle_deg'])} deg (you turned {t['kind']} at {t['time_s']} s)")
    retrace.append('arrive where you were at %.1f s; things that were on your left then are on your right now '
                   'as you approach from the other direction' % r['times'][k])
    return dict(back_to_s=round(float(r['times'][k]), 1), straight_line_bearing_deg=int(round(bearing)),
                straight_line_side=side, straight_line_distance_steps=round(dist, 1),
                walked_since_steps=round(walked, 1), retrace_steps=retrace)


def plot(r, out_png, back=None):
    xs, ys, times = r['xs'], r['ys'], r['times']
    S = 900
    pad = 70
    span = max(xs.max() - xs.min(), ys.max() - ys.min(), 1e-6)
    sc = (S - 2 * pad) / span
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    P = lambda x, y: (int(S / 2 + (x - cx) * sc), int(S / 2 - (y - cy) * sc))
    img = np.full((S, S, 3), 255, np.uint8)
    n = len(xs)
    for i in range(1, n):
        c = int(255 * i / n)
        cv2.line(img, P(xs[i - 1], ys[i - 1]), P(xs[i], ys[i]), (255 - c, 60, c), 3)
    step = max(1, int(round(30 / max(1e-6, (times[-1] - times[0]) / n))))
    for i in range(0, n, step):
        cv2.circle(img, P(xs[i], ys[i]), 4, (0, 0, 0), -1)
        cv2.putText(img, f'{times[i]:.0f}s', (P(xs[i], ys[i])[0] + 6, P(xs[i], ys[i])[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    for t in r['turns']:
        i = at(r, t['time_s'])
        cv2.circle(img, P(xs[i], ys[i]), 9, (0, 140, 255), 2)
        cv2.putText(img, f"{t['kind']} {t['time_s']:.0f}s", (P(xs[i], ys[i])[0] + 10, P(xs[i], ys[i])[1] + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 200), 1)
    cv2.circle(img, P(xs[0], ys[0]), 10, (0, 160, 0), -1)
    cv2.circle(img, P(xs[-1], ys[-1]), 10, (0, 0, 220), -1)
    a = math.radians(r['travel'][-1])
    e = P(xs[-1], ys[-1])
    cv2.arrowedLine(img, e, (int(e[0] + 40 * math.sin(a)), int(e[1] - 40 * math.cos(a))), (0, 0, 220), 2, tipLength=0.4)
    if back is not None:
        k = at(r, back)
        cv2.drawMarker(img, P(xs[k], ys[k]), (200, 0, 200), cv2.MARKER_STAR, 26, 2)
    cv2.putText(img, 'green = start, red = end (arrow = facing), orange = turns; blue->red = earlier->later',
                (10, S - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(out_png, img)


def selftest():
    """Synthetic pans: crops sliding right over a wide textured image = camera turning right."""
    rng = np.random.default_rng(0)
    wide = cv2.GaussianBlur((rng.random((480, 3000)) * 255).astype(np.uint8), (0, 0), 2)
    for k in range(40):
        cv2.circle(wide, (int(rng.integers(0, 3000)), int(rng.integers(0, 480))), int(rng.integers(5, 40)),
                   int(rng.integers(0, 255)), -1)
    sift = cv2.SIFT_create(nfeatures=1500)
    m = cv2.BFMatcher(cv2.NORM_L2)
    f = 320 / math.tan(math.radians(35))
    K = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1]], float)
    view = wide[:, 1000:1640].copy()
    ok = True
    for theta in (5.0, -12.0):
        s, c = math.sin(math.radians(theta)), math.cos(math.radians(theta))
        R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])       # camera turned right by theta (scene moves left)
        Hs = K @ R @ np.linalg.inv(K)
        turned = cv2.warpPerspective(view, Hs, (640, 480), borderMode=cv2.BORDER_REFLECT)
        yaw, _, _ = pair_motion(sift, m, K, sift.detectAndCompute(view, None), sift.detectAndCompute(turned, None))
        good = yaw is not None and abs(yaw - theta) < 1.0
        ok &= good
        print(json.dumps(dict(selftest=f'camera turned {theta:+} deg', yaw_deg=None if yaw is None else round(yaw, 2),
                              ok=good)))
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('video', nargs='?')
    p.add_argument('--start', type=float, default=0.0)
    p.add_argument('--end', type=float, default=None)
    p.add_argument('--fps', type=float, default=3.0)
    p.add_argument('--hfov', type=float, default=70.0)
    p.add_argument('--smooth', type=float, default=3.0, help='seconds of median smoothing for the travel heading')
    p.add_argument('--back-to', type=float, default=None, help='time (s) of the place to get back to')
    p.add_argument('--out', default='.', help="folder for route_map.png, or '-' for no image")
    p.add_argument('--backend', choices=['dpvo', 'classic'], default=os.environ.get('ROUTE_MAP_BACKEND', 'dpvo'),
                   help='dpvo: learned visual odometry on the GPU (default); classic: SIFT + homography on CPU')
    p.add_argument('--selftest', action='store_true')
    a = p.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.video:
        p.error('give a video')
    _, _, dur = probe(a.video)
    end = min(a.end if a.end is not None else dur, dur)
    if end - a.start > 1800:
        raise SystemExit('At most 1800 s per call; analyse the part of the clip you need')
    if a.backend == 'dpvo':
        r = analyse_dpvo(a.video, a.start, end, max(a.fps, 8.0), a.hfov, a.smooth)
        a.fps = max(a.fps, 8.0)
    else:
        r = analyse(a.video, a.start, end, a.fps, a.hfov, a.smooth)
    walk_s = float(np.sum(r['walks'])) / a.fps
    summary = dict(window_s=[round(a.start, 1), round(end, 1)], walking_s=round(walk_s, 1),
                   total_turned_deg=int(round(r['travel'][-1] - r['travel'][0])),
                   turns=r['turns'], unmatched_frame_times=r['gaps'][:40],
                   heading_every_10s=[dict(t=round(float(r['times'][i]), 1), heading_deg=int(round(r['travel'][i])),
                                           walking=bool(r['walks'][i]))
                                      for i in range(0, len(r['times']), max(1, int(10 * a.fps)))],
                   note='Headings in degrees relative to the start (+ = clockwise/right). Distances are steps, not '
                        'metres. Verify each turn and the landmark times on the frames.')
    if a.back_to is not None:
        summary['route_back'] = back_route(r, a.back_to)
    if a.out != '-':
        os.makedirs(a.out, exist_ok=True)
        png = os.path.join(a.out, 'route_map.png')
        plot(r, png, a.back_to)
        summary['image'] = png
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
