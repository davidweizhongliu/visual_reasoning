"""Metric 3D from one frame (MoGe-3, Microsoft, MIT; weights Ruicheng/moge-3-vitl): a camera-space point map in metres.

Used by `vt objects --at` to place each segmented object in 3D: where it stands (metres left/right of the camera axis
and ahead of the camera), how tall it is, and how far apart objects are on the ground, plus a top-down map.
Camera coordinates follow OpenCV: x right, y down, z forward. "Ground" distances use x and z only, which assumes the
camera is roughly level. Single-frame estimates: metres are approximate (expect ~10-20%), relative positions are
more reliable than absolute ones.
"""
import os

import numpy as np
from PIL import Image, ImageDraw

from . import media

MODEL = os.environ.get('VT_METRIC_MODEL', 'Ruicheng/moge-3-vitl')
LIMITS = ('Metric 3D (MoGe-3) from this one frame: metres are approximate (roughly 10-20%), positions relative to '
          'each other are more reliable than absolute values; "left/right/behind/in front" are from the camera\'s '
          'point of view; ground distances assume the camera is roughly level; "closest gap" is the smallest '
          'ground distance between the two objects\' visible surfaces.')


def _load():
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    def load():
        if 'moge-3' in MODEL:
            from moge.model.v3 import MoGeModel
            try:
                import flex_gemm
                flex_gemm.config.AUTOTUNE_MODE = 'never'      # no per-shape autotuning latency on first calls
            except Exception:
                pass
        else:
            from moge.model.v2 import MoGeModel
        return MoGeModel.from_pretrained(MODEL).to(dev).eval(), dev
    return media.cached_model(('moge', MODEL, dev), load)


def point_map(img):
    """(H, W, 3) float32 metres in camera space and an (H, W) validity mask, or None if MoGe is unavailable."""
    try:
        import torch
        model, dev = _load()
    except Exception:
        return None
    x = torch.tensor(np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0).permute(2, 0, 1).to(dev)
    kw = dict(use_fp16=(dev == 'cuda'))
    out = model.infer(x, **kw)
    pts = out['points'].float().cpu().numpy()
    valid = np.isfinite(pts).all(-1)
    if 'mask' in out:
        valid &= out['mask'].cpu().numpy().astype(bool)
    return pts, valid


def warmup():
    """Compile the GPU kernels once (the first call costs several seconds)."""
    pm = point_map(Image.new('RGB', (1600, 900), (120, 120, 120)))
    return pm is not None


def _erode(mask, n):
    m = mask.copy()
    for _ in range(n):
        m = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    return m


def object_points(pts, valid, mask, limit=4000):
    """(core, whole): the object's 3D points. `core` drops the outline pixels, which take the depth of whatever is
    behind (thin parts and edges bleed into the background), and depth outliers: used for position and gaps.
    `whole` keeps the outline but only points at the object's own distance: used for height."""
    m = mask & valid
    core = m
    for n in (3, 2, 1, 0):                           # shave the outline, but keep thin objects
        e = _erode(m, n)
        if e.sum() >= max(30, 0.15 * m.sum()):
            core = e
            break
    p = pts[core]
    if len(p) < 30:
        return None
    r = np.hypot(p[:, 0], p[:, 2])
    med = float(np.median(r))
    mad = max(float(np.median(np.abs(r - med))), 0.03 * med)
    keep = lambda q: q[np.abs(np.hypot(q[:, 0], q[:, 2]) - med) <= 3 * mad]
    p, w = keep(p), keep(pts[m])
    if len(p) < 30:
        return None
    rng = np.random.default_rng(0)
    if len(p) > limit:
        p = p[rng.choice(len(p), limit, replace=False)]
    if len(w) > limit:
        w = w[rng.choice(len(w), limit, replace=False)]
    return p, w


def summary(obj):
    core, whole = obj
    x, z, y = core[:, 0], core[:, 2], whole[:, 1]
    return dict(x=float(np.median(x)), z=float(np.median(z)),
                height=float(np.percentile(y, 99) - np.percentile(y, 1)),
                range=float(np.median(np.hypot(x, z))))


def closest_gap(a, b, limit=1500):
    """Smallest ground (x, z) distance between two point sets."""
    rng = np.random.default_rng(0)
    a = a[rng.choice(len(a), min(limit, len(a)), replace=False)][:, [0, 2]]
    b = b[rng.choice(len(b), min(limit, len(b)), replace=False)][:, [0, 2]]
    best = np.inf
    for i in range(0, len(a), 300):
        d = np.sqrt(((a[i:i + 300, None, :] - b[None, :, :]) ** 2).sum(-1))
        best = min(best, float(d.min()))
    return best


def relation(s, r):
    dx, dz = s['x'] - r['x'], s['z'] - r['z']
    side = f"{abs(dx):.1f} m {'right of' if dx >= 0 else 'left of'}"
    depth = f"{abs(dz):.1f} m {'behind (farther than)' if dz >= 0 else 'in front of (nearer than)'}"
    return side, depth


def top_down(objs, colours, W=900, H=900):
    """Bird's-eye map: x (left/right of the camera) across, z (distance ahead) up; camera at the bottom centre."""
    allp = np.concatenate([p for _, _, p in objs])
    xs, zs = allp[:, 0], allp[:, 2]
    zmax = float(np.percentile(zs, 99)) * 1.08 + 1
    xr = max(float(np.percentile(np.abs(xs), 99)) * 1.1 + 1, zmax / 2)
    pad = 50
    X = lambda x: pad + (x + xr) / (2 * xr) * (W - 2 * pad)
    Z = lambda z: H - pad - z / zmax * (H - 2 * pad)
    img = Image.new('RGB', (W, H), (18, 18, 18))
    d = ImageDraw.Draw(img)
    f = media._font(16)
    step = 5 if zmax < 40 else 10 if zmax < 120 else 50
    for z in np.arange(step, zmax, step):
        d.line([X(-xr), Z(z), X(xr), Z(z)], fill=(45, 45, 45))
        d.text((6, Z(z) - 9), f'{z:.0f} m', fill=(140, 140, 140), font=f)
    d.line([X(0), Z(0), X(0), Z(zmax)], fill=(60, 60, 60))
    for oid, label, p in objs:
        col = colours[(oid - 1) % len(colours)]
        for x, z in p[:, [0, 2]][::max(1, len(p) // 600)]:
            d.point((X(x), Z(z)), fill=col)
        mx, mz = float(np.median(p[:, 0])), float(np.median(p[:, 2]))
        d.text((X(mx) + 5, Z(mz) - 18), f'#{oid}', fill=col, font=f)
    cx, cy = X(0), Z(0)
    d.polygon([(cx, cy - 14), (cx - 9, cy + 6), (cx + 9, cy + 6)], fill=(230, 230, 230))
    d.text((cx + 12, cy - 12), 'camera', fill=(230, 230, 230), font=f)
    bar = step * (W - 2 * pad) / (2 * xr)
    d.line([W - pad - bar, H - 20, W - pad, H - 20], fill=(230, 230, 230), width=3)
    d.text((W - pad - bar, H - 42), f'{step} m', fill=(230, 230, 230), font=f)
    d.text((6, 6), 'top-down map (metric 3D, MoGe-3): left/right across, distance ahead of the camera upward',
           fill=(230, 230, 230), font=f)
    d.text((6, 26), '   '.join(f'#{oid} {label[:18]}' for oid, label, _ in objs)[:150], fill=(255, 220, 0), font=f)
    return img


# --- ground plane, what each object rests on, and a scale check against things of standard size -------------------

KNOWN_HEIGHTS = [            # (words in the description, typical height in metres, what it is)
    (('shipping container', 'container'), (2.44, 2.9), 'a standard shipping container is 2.59 m tall (high-cube 2.9 m)'),
    (('person', 'man', 'woman', 'people', 'pedestrian', 'player', 'worker'), (1.5, 1.95), 'an adult is about 1.6-1.9 m tall'),
    (('car',), (1.35, 1.9), 'a car is about 1.4-1.8 m tall'),
    (('door', 'doorway'), (1.95, 2.4), 'a door is about 2.0-2.1 m tall'),
    (('bus',), (2.8, 4.4), 'a bus is about 3-4 m tall'),
]


def ground_plane(pts, valid, iters=200, tol=0.15):
    """Fit the ground as the plane through the lower third of the frame (RANSAC). Returns (unit normal pointing up,
    offset) with up = toward -y, or None. Height of a point p above ground = n.p + d."""
    H = pts.shape[0]
    sel = valid.copy()
    sel[:int(H * 0.66)] = False
    p = pts[sel]
    if len(p) < 200:
        return None
    rng = np.random.default_rng(0)
    if len(p) > 20000:
        p = p[rng.choice(len(p), 20000, replace=False)]
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        if n[1] > 0:
            n = -n                                  # point up (camera y points down)
        if n[1] > -0.7:                             # reject planes tilted more than ~45 deg from horizontal
            continue
        d = -float(n @ a)
        k = int((np.abs(p @ n + d) < tol * max(1.0, np.median(p[:, 2]) / 20)).sum())
        if k > best_n:
            best, best_n = (n, d), k
    return best if best_n > 0.2 * len(p) else None


def base_hidden(pts, valid, mask, below=3):
    """Share of the object's lower edge (one point per image column: its lowest mask pixel) that is hidden: just below
    it (a few pixels down) is a surface NEARER than the object's own lower edge, or the frame's bottom. Nearer = beyond
    3x the spread of the object's own lower-edge distances (its measurement noise). A hidden lower edge means what the
    object stands on is not seen, so its base height and support are not measured there."""
    H, W = mask.shape
    cols = np.nonzero(mask.any(axis=0))[0]
    if len(cols) < 3:
        return None
    rng = np.hypot(pts[..., 0], pts[..., 2])
    ys = np.array([H - 1 - int(np.argmax(mask[::-1, c])) for c in cols])
    edge = np.array([rng[y, c] if valid[y, c] else np.nan for y, c in zip(ys, cols)])
    d0 = float(np.nanmedian(edge)) if np.isfinite(edge).any() else None
    if d0 is None:
        return None
    noise = 1.4826 * float(np.nanmedian(np.abs(edge - d0)))
    hidden = 0
    for y, c in zip(ys, cols):
        yb = y + below
        if yb >= H:
            hidden += 1                                  # cut by the bottom of the frame
        elif valid[yb, c] and rng[yb, c] < d0 - max(3 * noise, 1e-3) and not mask[yb, c]:
            hidden += 1
    return hidden / len(cols)


def base_height(whole, plane):
    """Height of the object's lowest visible part above the ground plane (2nd percentile)."""
    n, d = plane
    return float(np.percentile(whole @ n + d, 2))


def camera_pitch_deg(plane):
    n, _ = plane
    return float(np.degrees(np.arcsin(np.clip(-n[2], -1, 1))))       # >0: camera tilted down toward the ground


def scale_check(rows_heights):
    """[(id, description, measured height)] -> lines comparing with standard sizes, or []."""
    out = []
    for oid, what, h in rows_heights:
        w = what.lower()
        for words, (lo, hi), fact in KNOWN_HEIGHTS:
            if any(x in w for x in words):
                verdict = 'consistent' if lo * 0.85 <= h <= hi * 1.15 else ('measures smaller' if h < lo else 'measures larger')
                out.append(f'#{oid} {what}: measured {h:.1f} m tall; {fact} -> {verdict}')
                break
    return out


def footprint(points, plane=None):
    """Length and width on the ground (metres) of a point set: the extent along its long and short horizontal axes
    (2nd-98th percentile, so stray points do not count). Uses the fitted ground plane when there is one, otherwise the
    camera's x-z plane. Only the visible surface is measured: something partly hidden or cut off measures shorter."""
    p = np.asarray(points, float)
    if len(p) < 30:
        return None
    if plane is not None:
        n, _ = plane
        u = np.array([1.0, 0.0, 0.0]) - n * n[0]
        u /= max(np.linalg.norm(u), 1e-9)
        v = np.cross(n, u)
        q = np.stack([p @ u, p @ v], 1)
    else:
        q = p[:, [0, 2]]
    q = q - q.mean(0)
    w, vec = np.linalg.eigh(np.cov(q.T))
    a = q @ vec[:, 1]            # long axis
    b = q @ vec[:, 0]            # short axis
    ext = lambda s: float(np.percentile(s, 98) - np.percentile(s, 2))
    return ext(a), ext(b)
