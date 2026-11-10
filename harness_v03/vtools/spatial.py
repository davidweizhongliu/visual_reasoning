"""vt reach / vt sightline: 3D measurements between a person (or character) and a thing on one frame.

Both use SAM3 masks for the descriptions, MoGe-3 metric 3D (metres, camera space; ground plane fitted from the lower part
of the frame) and ViTPose (usyd-community/vitpose-base-simple, Apache-2.0) for hands and eyes.
  reach:     how high each person's hands are above the ground and how far they are from the target, versus the
             height of the target's top surface: "the hand is 0.18 m below the top".
  sightline: the 3D line from the person's eyes to the target, and any surface the camera can see that lies on or
             next to it ("blocked at 4.1 m by a surface 0.1 m from the line"). Surfaces hidden from the camera are not
             known, so "clear" means clear as far as the camera can see.
Approximate (single frame): MoGe metres are roughly 10-20% off; pose fails on very small or cartoon figures.
"""
import numpy as np
from PIL import Image, ImageDraw

from . import media, metric
from .objects import COLOURS, MODEL, _dev, _paint

COCO = {0: 'nose', 1: 'left eye', 2: 'right eye', 9: 'left wrist', 10: 'right wrist'}


def _masks(img, text, threshold=0.4, top=4):
    import torch
    from transformers import Sam3Model, Sam3Processor
    dev, dtype = _dev()
    proc, model = media.cached_model(('sam3', MODEL, dev), lambda: (
        Sam3Processor.from_pretrained(MODEL), Sam3Model.from_pretrained(MODEL, dtype=dtype).to(dev).eval()))
    inp = proc(images=img, text=text, return_tensors='pt').to(dev)
    inp = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in inp.items()}
    with torch.no_grad():
        out = model(**inp)
    r = proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=0.5,
                                                target_sizes=[img.size[::-1]])[0]
    order = np.argsort(-r['scores'].float().cpu().numpy())[:top]
    return [(r['masks'][i].cpu().numpy().astype(bool), [float(v) for v in r['boxes'][i].float().cpu().numpy()])
            for i in order]


def _pose(img, boxes):
    """[{name: (x, y, score)}] per box, or None if the pose model is unavailable."""
    try:
        import torch
        from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor
    except ImportError:
        return None
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rid = 'usyd-community/vitpose-base-simple'
    proc, model = media.cached_model(('vitpose', rid, dev), lambda: (
        VitPoseImageProcessor.from_pretrained(rid), VitPoseForPoseEstimation.from_pretrained(rid).to(dev).eval()))
    coco = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]
    inp = proc(img, boxes=[coco], return_tensors='pt').to(dev)
    with torch.no_grad():
        out = model(**inp)
    res = proc.post_process_pose_estimation(out, boxes=[coco])[0]
    people = []
    for p in res:
        kp, sc = p['keypoints'].cpu().numpy(), p['scores'].cpu().numpy()
        people.append({COCO[i]: (float(kp[i][0]), float(kp[i][1]), float(sc[i])) for i in COCO})
    return people


def _pick(found, point, scale):
    """Keep the instance whose mask contains (or is nearest to) a source-pixel point."""
    if not point or not found:
        return found
    x, y = (float(v) / scale for v in point.split(',')[:2])
    def dist(f):
        m = f[0]
        H, W = m.shape
        xi, yi = int(min(max(x, 0), W - 1)), int(min(max(y, 0), H - 1))
        if m[yi, xi]:
            return 0.0
        ys, xs = np.nonzero(m)
        return float(np.min(np.hypot(xs - x, ys - y))) if len(xs) else 1e9
    return [min(found, key=dist)]


def _setup(video, at, who, target, threshold, who_at=None, target_at=None):
    info = media.probe(video)
    img = media.frame_at(video, at, width=1600, info=info)
    pm = metric.point_map(img)
    if pm is None:
        raise SystemExit('Metric 3D (MoGe) is not available here')
    pts, valid = pm
    plane = metric.ground_plane(pts, valid)
    scale = info['width'] / img.width
    whos = _pick(_masks(img, who, threshold), who_at, scale)
    targets = _pick(_masks(img, target, threshold, top=4), target_at, scale)
    missing = [d for d, m in ((who, whos), (target, targets)) if not m]
    if missing:
        raise SystemExit('Not found: ' + ', '.join(f'"{m}"' for m in missing) + ' - try simpler words or vt objects')
    return info, img, pts, valid, plane, whos, targets


def _p3(pts, valid, x, y):
    """3D point at a pixel, from the nearest valid pixel in a small window."""
    H, W = valid.shape
    x, y = int(round(min(max(x, 0), W - 1))), int(round(min(max(y, 0), H - 1)))
    for r in (0, 2, 4, 8):
        ys, xs = np.mgrid[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)]
        ok = valid[ys, xs]
        if ok.any():
            return np.median(pts[ys[ok], xs[ok]], axis=0)
    return None


def _height(p, plane):
    if plane is None:
        return None
    n, d = plane
    return float(p @ n + d)


def _horiz(a, pts_b):
    """Smallest horizontal distance from point a to a point set (ground-plane distance in camera x, z)."""
    return float(np.min(np.hypot(pts_b[:, 0] - a[0], pts_b[:, 2] - a[2])))


def reach(video, who, target, at, threshold=0.4, who_at=None, target_at=None):
    info, img, pts, valid, plane, whos, targets = _setup(video, at, who, target, threshold, who_at, target_at)
    tmask, tbox = targets[0]
    tp = metric.object_points(pts, valid, tmask)
    if tp is None or plane is None:
        raise SystemExit('Could not measure the target in 3D on this frame (or no ground plane); try another moment')
    n, d = plane
    t_heights = tp[1] @ n + d
    t_top = float(np.percentile(t_heights, 97))
    poses = _pose(img, [b for _, b in whos]) or [None] * len(whos)
    lines, draw_img = [], _paint(img, [m for m, _ in whos] + [tmask], list(range(1, len(whos) + 1)) + [len(whos) + 1],
                                 [b for _, b in whos] + [tbox])
    dr = ImageDraw.Draw(draw_img)
    for k, ((m, b), pose) in enumerate(zip(whos, poses), 1):
        wp = metric.object_points(pts, valid, m)
        top = float(np.percentile(wp[1] @ n + d, 98)) if wp is not None else None
        hands = []
        if pose:
            for name in ('left wrist', 'right wrist'):
                x, y, s = pose[name]
                if s >= 0.3:
                    p = _p3(pts, valid, x, y)
                    if p is not None:
                        hands.append((name, _height(p, plane), _horiz(p, tp[0]), x, y))
                        dr.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(255, 255, 0), width=3)
        line = f'#{k} {who}: top of the figure {top:.2f} m above the ground' if top is not None else f'#{k} {who}'
        if hands:
            name, h, dist, _, _ = max(hands, key=lambda q: q[1])
            gap = t_top - h
            line += (f'; highest hand ({name}) {h:.2f} m above the ground, {dist:.2f} m sideways from the target; '
                     f'target top surface {t_top:.2f} m -> the hand is {abs(gap):.2f} m '
                     + ('BELOW the top surface' if gap > 0 else 'above the top surface'))
        else:
            # No wrists from the pose model (cartoons, animals, odd shapes): look for grasping limbs on this figure
            limbs = []
            for word in ('hand', 'arm', 'wing'):
                for lm, lb in _masks(img, word, 0.3, top=6):
                    inside = float((lm & m).sum()) / max(1.0, float(lm.sum()))
                    if inside < 0.5:
                        continue                        # a limb of someone else
                    lp = metric.object_points(pts, valid, lm)
                    if lp is not None:
                        limbs.append((word, float(np.percentile(lp[1] @ n + d, 97)), lb))
                        dr.rectangle(lb, outline=(255, 255, 0), width=3)
            if limbs:
                word, h, _ = max(limbs, key=lambda q: q[1])
                gap = t_top - h
                kinds = sorted({w for w, _, _ in limbs})
                line += (f"; pose model found no wrists, but segmentation found {'/'.join(kinds)} on this figure: the "
                         f"highest reaches {h:.2f} m above the ground; target top surface {t_top:.2f} m -> "
                         f"{abs(gap):.2f} m {'BELOW' if gap > 0 else 'above'} it. Check the yellow boxes are really "
                         "limbs that can grip and lift")
            else:
                line += (f'; NO hands or arms found on this figure (neither the pose model nor segmentation): it may '
                         f'have nothing that can lift and place an object. The top of the figure '
                         f'({top:.2f} m, its head) is not its reach. Look at the figure close up (vt zoom) to check')
        lines.append(line)
    warn = []
    if t_top < 0.1:
        warn.append(f'UNRELIABLE 3D on this frame: the target\'s top surface comes out at {t_top:.2f} m (at or below '
                    'the ground). Cartoons, screens, close-ups and frames without visible ground break the metric 3D; '
                    'judge reach from the frames (vt zoom) instead')
    image = media.save(draw_img, f'reach_{at:.0f}.jpg')
    if warn:
        lines = warn + lines
    return dict(command='reach', seconds=round(at, 2), who=who, target=f'#{len(whos) + 1} {target}', images=[image],
                limits=metric.LIMITS + ' Hands are the wrist points of the pose model (yellow circles); fingers reach '
                       'about 0.1-0.2 m further for an adult.',
                reach=lines)


def sightline(video, who, target, at, threshold=0.4, radius=0.25, who_at=None, target_at=None):
    info, img, pts, valid, plane, whos, targets = _setup(video, at, who, target, threshold, who_at, target_at)
    tmask, tbox = targets[0]
    tp = metric.object_points(pts, valid, tmask)
    if tp is None:
        raise SystemExit('Could not measure the target in 3D on this frame')
    tcen = np.median(tp[0], axis=0)
    excl = tmask.copy()
    for m, _ in whos:
        excl |= m
    grow = excl.copy()
    for _ in range(6):                                  # do not count the observer's or target's own outline
        grow = grow | np.roll(grow, 1, 0) | np.roll(grow, -1, 0) | np.roll(grow, 1, 1) | np.roll(grow, -1, 1)
    scene = valid & ~grow
    ys, xs = np.nonzero(scene)
    if len(xs) > 200000:
        sel = np.random.default_rng(0).choice(len(xs), 200000, replace=False)
        ys, xs = ys[sel], xs[sel]
    S = pts[ys, xs]
    poses = _pose(img, [b for _, b in whos]) or [None] * len(whos)
    out_img = _paint(img, [m for m, _ in whos] + [tmask], list(range(1, len(whos) + 1)) + [len(whos) + 1],
                     [b for _, b in whos] + [tbox])
    dr = ImageDraw.Draw(out_img)
    lines = []
    for k, ((m, b), pose) in enumerate(zip(whos, poses), 1):
        eye_px = None
        if pose:
            cand = [pose[n] for n in ('left eye', 'right eye', 'nose') if pose[n][2] >= 0.3]
            if cand:
                eye_px = (float(np.mean([c[0] for c in cand])), float(np.mean([c[1] for c in cand])))
        how = 'eyes from the pose model'
        if eye_px is None:
            ysm, xsm = np.nonzero(m)
            eye_px = (float(np.median(xsm)), float(ysm.min() + 0.06 * (ysm.max() - ysm.min())))
            how = 'eyes estimated near the top of the figure (pose not found)'
        e = _p3(pts, valid, *eye_px)
        if e is None:
            lines.append(f'#{k} {who}: could not place the eyes in 3D')
            continue
        seg = tcen - e
        L = float(np.linalg.norm(seg))
        u = seg / max(L, 1e-6)
        s = (S - e) @ u
        along = (s > 0.1 * L) & (s < 0.92 * L)
        perp = np.linalg.norm((S - e) - np.outer(s, u), axis=1)
        hit = along & (perp < radius)
        eh = _height(e, plane)
        head = f'#{k} {who} ({how}{f", {eh:.2f} m above the ground" if eh is not None else ""}) to the target, {L:.1f} m'
        tx, ty = (tbox[0] + tbox[2]) / 2, (tbox[1] + tbox[3]) / 2
        dr.line([eye_px[0], eye_px[1], tx, ty], fill=(255, 255, 0), width=3)
        if hit.sum() >= 15:
            first = float(np.min(s[hit]))
            near = hit & (s < first + 0.5)
            bx, by = float(np.median(xs[near])), float(np.median(ys[near]))
            dr.ellipse([bx - 12, by - 12, bx + 12, by + 12], outline=(255, 60, 60), width=4)
            lines.append(f'{head}: BLOCKED - visible surfaces lie on the line from {first:.1f} m along it '
                         f'({int(hit.sum())} surface points within {radius} m of the line; red circle at pixel '
                         f'{int(bx * info["width"] / img.width)},{int(by * info["height"] / img.height)} in the source)')
        else:
            lines.append(f'{head}: no surface the camera can see lies within {radius} m of the line (clear as far as '
                         'the camera can see; surfaces hidden from the camera are unknown)')
    if len(whos) > 1:
        lines.append(f'{len(whos)} instances matched "{who}": use --who-at x,y (a point on the one you mean, from vt '
                     'objects) to measure just that one')
    image = media.save(out_img, f'sightline_{at:.0f}.jpg')
    return dict(command='sightline', seconds=round(at, 2), who=who, target=target, images=[image],
                limits=metric.LIMITS + ' Only surfaces visible to the camera are known: something hidden from the '
                       'camera (behind another object) can still block the view.',
                sightlines=lines)
