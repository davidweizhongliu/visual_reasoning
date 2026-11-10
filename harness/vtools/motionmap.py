"""vt motionmap: where in the frame things move over a window, with camera motion removed - a heat map and the most
active regions (how much of the time each moves, and its main rhythm). It answers "what moves here?" without knowing
what to look for: swaying banners, a waving flag, a person fidgeting, flickering lights. Raw evidence: it does not say
what the moving thing is.

Each pixel counts as moving in a step when its optical-flow displacement (Farneback, after warping the earlier frame by
the camera's motion: a homography fitted with RANSAC to matched features, which covers pans, tilts, zoom and roll) is
well above that step's typical flow (3x the median) and the camera model's fit error, and at least half a pixel
(smaller displacements are not resolvable), so lights flashing in place and
compression noise count little. Regions are the connected parts of the busiest tenth of the map, ranked by their
busiest 3 seconds (a gust or a brief event is not averaged away).
"""
import numpy as np
from PIL import Image, ImageDraw

from . import media
from .timeline import _shift

WIDTH = 640
MAX_FRAMES = 900


def motionmap(video, start=0.0, end=None, fps=None, top=6):
    from scipy import ndimage
    info = media.probe(video)
    end = min(end if end is not None else info['duration'], info['duration'])
    start = max(0.0, start)
    if end <= start:
        raise SystemExit('end must be after start')
    fps = fps or min(6.0, max(1.0, MAX_FRAMES / (end - start)))
    frames = [(t, a.astype(np.float32)) for t, a in
              media.frames_at_rate(video, start, end, fps, width=WIDTH, gray=True, info=info)]
    if len(frames) < 3:
        raise SystemExit('Window too short')
    import cv2
    H, W = frames[0][1].shape
    moving = np.zeros((H, W), np.float32)
    steps = 0
    masks = []
    cam_steps = []                                       # (camera displacement px, share of points not fitting it)
    for (t0, a), (t1, b) in zip(frames, frames[1:]):
        dy, dx = _shift(a, b)
        if abs(dy) >= H // 3 or abs(dx) >= W // 3:
            continue                                     # a cut: skip this step
        a8, b8 = a.astype(np.uint8), b.astype(np.uint8)
        # the camera's motion as a full image transform (pan, tilt, zoom, roll): features matched between the two
        # frames, homography fitted with RANSAC; the earlier frame is warped onto the later one before the flow
        valid = np.ones((H, W), bool)
        p0 = cv2.goodFeaturesToTrack(a8, 400, 0.01, 7)
        Hm, fit_err = None, 0.0
        if p0 is not None and len(p0) >= 15:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(a8, b8, p0, None)
            ok = st.ravel() == 1
            if ok.sum() >= 15:
                Hm, inl = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 2.0)
                if Hm is not None:
                    inl = inl.ravel().astype(bool)
                    disp = np.linalg.norm((p1[ok] - p0[ok]).reshape(-1, 2)[inl], axis=1)
                    cam_steps.append((float(np.median(disp)) if inl.any() else 0.0, float(1 - inl.mean())))
                    # how precisely the camera model fits this step: where it puts the matched points vs where
                    # they are (median reprojection error of the inliers) - smaller flow cannot be told apart from it
                    pred = cv2.perspectiveTransform(p0[ok][inl].reshape(-1, 1, 2), Hm).reshape(-1, 2)
                    fit_err = float(np.median(np.linalg.norm(pred - p1[ok][inl].reshape(-1, 2), axis=1))) if inl.any() else 0.0
        if Hm is not None:
            a8 = cv2.warpPerspective(a8, Hm, (W, H))
            valid = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H)) > 0
            # the flow uses a 15-px window: keep that far away from the empty strip the warp leaves at the border
            valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        flow = cv2.calcOpticalFlowFarneback(a8, b8, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        if Hm is None:
            flow -= np.median(flow.reshape(-1, 2), axis=0)   # fall back to removing one overall shift
        mag = np.hypot(flow[..., 0], flow[..., 1])
        mag[~valid] = 0
        noise = max(float(np.median(mag[valid])) if valid.any() else 0.0, fit_err) + 1e-3
        # moving = well beyond the typical flow and the camera model's own precision, and at least half a pixel:
        # displacements below half a pixel are not resolvable at this sampling
        mv = (mag > max(3.0 * noise, 0.5)) & valid
        m = 8                                            # half the flow window at the frame's own edges
        mv[:m], mv[-m:], mv[:, :m], mv[:, -m:] = False, False, False, False
        moving += mv
        masks.append((t1, mv))
        steps += 1
    if not steps:
        raise SystemExit('No usable frame pairs (all cuts?)')
    confidence = 'not measured (too few trackable features)'
    if cam_steps:
        cm = np.array(cam_steps)
        moving_cam = cm[:, 0] > 1.0                          # camera moved more than one pixel in that step
        share = float(moving_cam.mean())
        mis_m = float(np.median(cm[moving_cam, 1])) if moving_cam.any() else 0.0
        mis_s = float(np.median(cm[~moving_cam, 1])) if (~moving_cam).any() else 0.0
        if share >= 0.2 and mis_m > max(2 * mis_s, 0.2):
            confidence = (f'LOW: the camera moves in {int(100 * share)}% of the steps and then {int(100 * mis_m)}% of the '
                          f'scene points do not fit one camera motion (vs {int(100 * mis_s)}% when it is still): it moves '
                          'through a scene with depth, so nearby things look like they move. Track a specific thing '
                          'with vt objects --start --end instead.')
        else:
            confidence = (f'ok: the camera moves in {int(100 * share)}% of the steps; its motion (pan, tilt, zoom, '
                          f'roll) is removed; {int(100 * mis_m)}% of scene points misfit while it moves vs '
                          f'{int(100 * mis_s)}% while still')
    frac = moving / steps                                 # fraction of the time each pixel moves
    thr = float(np.percentile(frac, 90))
    lab, n = ndimage.label(frac > max(thr, 0.02))
    regions = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < 0.0005 * H * W:
            continue
        sel = lab == k
        act = np.array([float(mv[sel].mean()) for _, mv in masks])
        # main rhythm: strongest non-zero frequency of the region's activity over time
        spec = np.abs(np.fft.rfft(act - act.mean()))
        freqs = np.fft.rfftfreq(len(act), d=1.0 / fps)
        period = None
        if len(spec) > 2 and spec[1:].max() > 0:
            f = freqs[1:][int(np.argmax(spec[1:]))]
            period = round(1.0 / f, 1) if f > 0 else None
        win = max(1, int(round(3 * fps)))
        smooth = np.convolve(act, np.ones(win) / win, mode='valid') if len(act) >= win else act
        pk = int(np.argmax(smooth))
        peak_t = masks[pk][0]
        sx, sy = info['width'] / W, info['height'] / H
        regions.append(dict(peak_share=round(float(smooth[pk]), 2), peak_at_s=round(peak_t, 1),box=[int(xs.min() * sx), int(ys.min() * sy), int(xs.max() * sx), int(ys.max() * sy)],
                            moving_share_of_time=round(float(frac[sel].mean()), 2),
                            active_seconds=round(float((act > act.mean()).mean()) * (end - start), 1),
                            main_rhythm_period_s=period, size_share_of_frame=round(len(xs) / (H * W), 3)))
    regions.sort(key=lambda r: -r['peak_share'])
    regions = regions[:top]
    base = Image.fromarray(frames[len(frames) // 2][1].astype(np.uint8)).convert('RGB').resize(
        (info['width'] // max(1, info['width'] // 960), info['height'] // max(1, info['width'] // 960)))
    heat = (np.clip(frac / max(float(frac.max()), 1e-6), 0, 1) * 255).astype(np.uint8)
    hm = Image.fromarray(heat).resize(base.size)
    over = Image.blend(base, Image.merge('RGB', (hm, Image.new('L', base.size, 40), Image.new('L', base.size, 40))), 0.45)
    d = ImageDraw.Draw(over)
    kx, ky = base.width / info['width'], base.height / info['height']
    for i, r in enumerate(regions, 1):
        b = r['box']
        d.rectangle([b[0] * kx, b[1] * ky, b[2] * kx, b[3] * ky], outline=(255, 220, 0), width=2)
        d.text((b[0] * kx + 3, b[1] * ky + 2), f'M{i}', fill=(255, 220, 0))
    img = media.save(over, f'motionmap_{start:.0f}_{end:.0f}.jpg')
    return dict(command='motionmap', window=[round(start, 2), round(end, 2)], sampled_fps=round(fps, 2), images=[img],
                confidence=confidence,
                note='Red = moves often (camera motion removed). It shows where things move, not what they are: open '
                     'the image and look at each region (vt zoom on its box) before deciding what moves and why.',
                regions_most_active_first=[f"M{i}: box {r['box']}, busiest 3 s from {r['peak_at_s']}s "
                                           f"({int(100 * r['peak_share'])}% of the region moving), moving "
                                           f"{int(100 * r['moving_share_of_time'])}% of the whole window"
                                           + (f", main rhythm about every {r['main_rhythm_period_s']} s"
                                              if r['main_rhythm_period_s'] else '')
                                           for i, r in enumerate(regions, 1)])
