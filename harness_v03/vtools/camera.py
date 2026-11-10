"""vt camera: how the camera moves over the clip (pans, tilts, turns), measured, not guessed.

Whole-image shift between frames sampled at a few per second (phase correlation on small grey frames, as in vt timeline),
converted to degrees with an assumed horizontal field of view (VT_CAMERA_FOV, default 60 deg: a typical phone or
camcorder; a wide-angle camera turns more than reported, a telephoto less). Shot cuts reset the count. The output is a
list of segments: still, panning left/right, tilting up/down, with how many degrees and over which seconds, plus the
total turn per shot. It measures rotation of the view; moving forward/backward without turning shows as little shift.
"""
import os

import numpy as np

from . import media
from .timeline import _change

FOV = float(os.environ.get('VT_CAMERA_FOV', 60))
WIDTH = 192


def _frames(video, info, fps):
    return media.frames_at_rate(video, 0.0, info['duration'], fps, width=WIDTH, gray=True, info=info)


def _net_yaw(video, info, fps, band):
    """Net horizontal turn (deg) measured on one horizontal band (fractions of the height) - a cross-check."""
    prev, yaw = None, 0.0
    for _, arr in _frames(video, info, fps):
        h = arr.shape[0]
        cur = arr[int(band[0] * h):int(band[1] * h)].astype(np.float32)
        if prev is not None:
            c, (dy, dx) = _change(prev, cur)
            yaw += dx * FOV / WIDTH
        prev = cur
    return yaw


def motion(video, fps=None, roi=None):
    info = media.probe(video)
    dur = info['duration']
    fps = fps or (5.0 if dur <= 600 else max(1.0, 3000 / dur))
    deg_per_px = FOV / WIDTH
    raw, prev, prev_t = [], None, None
    box = None
    if roi:
        x0, y0, x1, y1, _ = media.parse_box(roi, info)
        k = WIDTH / info['width']
        box = (int(x0 * k), int(y0 * k), max(int(x0 * k) + 16, int(x1 * k)), max(int(y0 * k) + 16, int(y1 * k)))
    for t, arr in _frames(video, info, fps):
        cur = (arr[box[1]:box[3], box[0]:box[2]] if box else arr).astype(np.float32)
        if prev is not None:
            change, (dy, dx) = _change(prev, cur)          # difference after undoing the shift
            raw.append((prev_t, t, dx, dy, change))
        prev, prev_t = cur, t
    if not raw:
        raise SystemExit('Video too short')
    # a cut is a spike in change relative to this clip's own typical frame-to-frame change
    typical = float(np.median([r[4] for r in raw]))
    steps = []
    for t0, t1, dx, dy, change in raw:
        cut = change > max(25.0, 3.0 * typical)
        steps.append((t0, t1, 0.0 if cut else dx * deg_per_px, 0.0 if cut else dy * deg_per_px, cut))
    segs, shots, cur, shot = [], [], None, dict(start=0.0, yaw=0.0, pitch=0.0)
    rate = lambda yaw, pitch, dt: (abs(yaw) / dt, abs(pitch) / dt)

    def label(yaw, pitch, dt):
        ry, rp = rate(yaw, pitch, dt)
        if ry < 2 and rp < 2:
            return 'still'
        if ry >= rp:
            return 'pans right' if yaw > 0 else 'pans left'
        return 'tilts down' if pitch > 0 else 'tilts up'

    for t0, t1, yaw, pitch, cut in steps:
        if cut:
            if cur:
                segs.append(cur)
                cur = None
            shot.update(end=t0)
            shots.append(shot)
            shot = dict(start=t1, yaw=0.0, pitch=0.0)
            segs.append(dict(kind='cut', start=t1, end=t1, yaw=0.0, pitch=0.0))
            continue
        shot['yaw'] += yaw
        shot['pitch'] += pitch
        kind = label(yaw, pitch, t1 - t0)
        if cur and cur['kind'] == kind:
            cur['end'], cur['yaw'], cur['pitch'] = t1, cur['yaw'] + yaw, cur['pitch'] + pitch
        else:
            if cur:
                segs.append(cur)
            cur = dict(kind=kind, start=t0, end=t1, yaw=yaw, pitch=pitch)
    if cur:
        segs.append(cur)
    shot.update(end=dur)
    shots.append(shot)
    # merge short blips (< 0.6 s) into their neighbours, then describe
    merged = []
    for s in segs:
        if merged and s['kind'] != 'cut' and (s['end'] - s['start'] < 0.6) and merged[-1]['kind'] != 'cut':
            m = merged[-1]
            m['end'], m['yaw'], m['pitch'] = s['end'], m['yaw'] + s['yaw'], m['pitch'] + s['pitch']
            continue
        if merged and merged[-1]['kind'] == s['kind'] and s['kind'] != 'cut':
            m = merged[-1]
            m['end'], m['yaw'], m['pitch'] = s['end'], m['yaw'] + s['yaw'], m['pitch'] + s['pitch']
            continue
        merged.append(dict(s))
    lines = []
    for s in merged:
        if s['kind'] == 'cut':
            lines.append(f"{s['start']:.1f}s: cut to a new shot")
        elif s['kind'] == 'still':
            lines.append(f"{s['start']:.1f}-{s['end']:.1f}s: camera still (or moving straight without turning)")
        else:
            amount = abs(s['yaw']) if 'pans' in s['kind'] else abs(s['pitch'])
            lines.append(f"{s['start']:.1f}-{s['end']:.1f}s: {s['kind']} about {amount:.0f} deg")
    shot_lines = [f"shot {k}: {sh['start']:.1f}-{sh['end']:.1f}s, net turn {abs(sh['yaw']):.0f} deg "
                  f"{'right' if sh['yaw'] > 0 else 'left'}, net tilt {abs(sh['pitch']):.0f} deg "
                  f"{'down' if sh['pitch'] > 0 else 'up'}" for k, sh in enumerate(shots, 1)]
    confidence = None
    if not roi and len(shots) == 1:
        top = _net_yaw(video, info, fps, (0.0, 0.5))
        whole = shots[0]['yaw']
        confidence = ('consistent: the top half of the frame gives a similar net turn '
                      f'({abs(top):.0f} deg {"right" if top > 0 else "left"})' if abs(top - whole) < max(20, 0.3 * abs(whole))
                      else f'LOW: the top half of the frame gives a different net turn ({abs(top):.0f} deg '
                           f'{"right" if top > 0 else "left"}) - things moving with the camera (a bow, hands, a '
                           'dashboard) or moving water/crowds confuse the measurement; give --roi on a stable part of '
                           'the scene (skyline, buildings), or check with vt sweep')
    return dict(command='camera', duration=round(dur, 2), sampled_fps=round(fps, 2), roi=list(box) if box else None,
                confidence=confidence,
                note=f'Angles assume a {FOV:.0f} deg horizontal field of view (approximate); fast shaking reads as '
                     'small back-and-forth pans. Moving forward without turning shows as "still".',
                shots=shot_lines[:40], camera_motion=lines[:60] + (['...'] if len(lines) > 60 else []))
