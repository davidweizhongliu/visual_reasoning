"""A closed box's pose in every frame, from its SAM3 mask (tilt_box_v1, tilt_ledger).

The camera looks at the box from the front and above, so at rest it sees the top face (the lid) above the front
face. When the box is tilted, its image changes in ways that tell which edge is lower:
  roll   the bottom edge of the outline slopes: down to the image-right means the right side is lower
         (Theil-Sen slope of the mask's lowest pixel per column, robust to hands over the edge)
  pitch  the outline's shape in its own frame (short side / long side of the minimum-area rectangle around the
         mask, so a roll does not change it): with the FAR edge lower the lid turns away from the camera and the
         outline flattens (only the front face may remain); with the NEAR edge lower the lid turns toward the camera
         and the outline fills out.
Every value is reported against the same values measured while the box rests (rest_seconds). A candidate tilt is
an excursion of a signal - a peak whose prominence exceeds the whole spread of that signal at rest - so the rest
spread itself is the bound and no threshold is tuned.
"""
import json
from pathlib import Path

import numpy as np

SIGNALS = ('roll_deg', 'aspect')


def _theil_sen(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 3:
        return None
    idx = np.linspace(0, len(xs) - 1, min(len(xs), 60)).round().astype(int)
    xs, ys = xs[idx], ys[idx]
    i, j = np.triu_indices(len(xs), 1)
    dx = xs[j] - xs[i]
    ok = dx != 0
    return float(np.median((ys[j] - ys[i])[ok] / dx[ok])) if ok.any() else None


def measure(mask, grey=None):
    """Pose values of one boolean mask (H x W)."""
    import cv2
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    columns = np.arange(x0, x1 + 1)
    bottoms = [(c, int(np.nonzero(mask[:, c])[0].max())) for c in columns if mask[:, c].any()]
    slope = _theil_sen([c for c, _ in bottoms], [b for _, b in bottoms])
    (_, _), (w, h), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    return dict(box=[x0, y0, x1, y1], area=int(len(xs)), centroid=[float(xs.mean()), float(ys.mean())],
                roll_deg=None if slope is None else float(np.degrees(np.arctan(slope))),
                aspect=float(min(w, h) / max(w, h, 1e-6)))


def load_masks(results_root, track_id=None):
    """{frame_index: mask} for the box track (the given track_id, else the largest object in each frame)."""
    root = Path(results_root)
    manifest = json.loads((root / 'manifest.json').read_text())
    masks = {}
    for i in range(int(manifest['frame_count'])):
        path = root / 'masks' / f'{i:06d}.npz'
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            if 'masks' not in data.files or not len(data['masks']):
                continue
            ids = [str(t) for t in data['track_ids']] if 'track_ids' in data.files else []
            if track_id is not None:
                if track_id not in ids:
                    continue
                masks[i] = data['masks'][ids.index(track_id)].astype(bool)
            else:
                areas = data['masks'].reshape(len(data['masks']), -1).sum(axis=1)
                masks[i] = data['masks'][int(np.argmax(areas))].astype(bool)
    return manifest, masks


def series(frames, masks):
    """frames: {index: grey frame}; returns {index: measure(...)} for frames with a mask."""
    out = {}
    for i, mask in masks.items():
        grey = frames.get(i)
        if grey is not None and grey.shape != mask.shape:
            import cv2
            grey = cv2.resize(grey, (mask.shape[1], mask.shape[0]))
        m = measure(mask, grey)
        if m:
            out[i] = m
    return out


def rest_reference(values, rest_indices):
    """Median and the largest absolute deviation of each signal over the rest frames."""
    ref = {}
    for s in SIGNALS:
        v = np.array([values[i][s] for i in rest_indices if i in values and values[i][s] is not None], float)
        if len(v):
            med = float(np.median(v))
            ref[s] = dict(median=med, max_deviation=float(np.max(np.abs(v - med))), frames=int(len(v)))
    bottoms = [values[i]['box'][3] for i in rest_indices if i in values]
    if bottoms:
        ref['bottom_y'] = float(np.median(bottoms))
    return ref


def deviations(m, ref):
    """Each signal's deviation from rest, in units of the largest deviation seen at rest (>1 = beyond rest)."""
    out = {}
    for s in SIGNALS:
        if s in ref and m.get(s) is not None:
            d = m[s] - ref[s]['median']
            out[s] = dict(value=round(m[s], 3), from_rest=round(d, 3),
                          beyond_rest=round(abs(d) / max(ref[s]['max_deviation'], 1e-6), 2))
    return out


def reading(dev):
    """What the measured deviations say about the lower edges, in camera terms (near = toward the camera). A signal
    speaks only when its deviation exceeds the whole spread seen at rest (beyond_rest > 2, as for candidates);
    strength = deviation / that spread, so a roll that also fills the outline slightly shows which one dominates."""
    says = []
    r = dev.get('roll_deg')
    if r and r['beyond_rest'] > 2:
        says.append(f'{"right" if r["from_rest"] > 0 else "left"} lower (strength {r["beyond_rest"] / 2:.1f})')
    a = dev.get('aspect')
    if a and a['beyond_rest'] > 2:
        what = ('near lower (outline fuller: lid turned toward the camera)' if a['from_rest'] > 0
                else 'far lower (outline flatter: lid turned away)')
        says.append(f'{what} (strength {a["beyond_rest"] / 2:.1f})')
    return says


def _peaks(index, signal, bound):
    """Maxima of signal (a deviation from rest) whose topographic prominence exceeds bound: (peak, left, right)
    frame positions, where left/right are where the deviation falls back to half its peak value."""
    n = len(signal)
    out = []
    for k in range(n):
        v = signal[k]
        if (k > 0 and signal[k - 1] > v) or (k + 1 < n and signal[k + 1] > v) or (k > 0 and signal[k - 1] == v):
            continue
        lo_left, j = v, k
        while j > 0 and signal[j - 1] <= v:
            j -= 1
            lo_left = min(lo_left, signal[j])
        lo_right, j = v, k
        while j + 1 < n and signal[j + 1] <= v:
            j += 1
            lo_right = min(lo_right, signal[j])
        prominence = v - max(lo_left, lo_right)
        if prominence <= bound:
            continue
        half = v / 2   # back to half its deviation from rest
        a = k
        while a > 0 and signal[a - 1] >= half:
            a -= 1
        b = k
        while b + 1 < n and signal[b + 1] >= half:
            b += 1
        out.append((index[k], index[a], index[b], prominence))
    return out


def candidates(values, ref, rest_indices, elapsed):
    """Every excursion of roll or shape: a peak (either sign) whose prominence is larger than the whole spread
    of that signal at rest - a change bigger than anything the resting box shows. Each candidate spans the frames
    where the deviation stays above half its peak; overlapping excursions of different signals are one candidate."""
    index = sorted(i for i in values if all(values[i].get(s) is not None for s in SIGNALS if s in ref))
    found = []
    for s in SIGNALS:
        if s not in ref:
            continue
        series_ = [values[i][s] - ref[s]['median'] for i in index]
        bound = 2 * ref[s]['max_deviation']
        for sign in (1, -1):
            for peak, a, b, prom in _peaks(index, [sign * v for v in series_], bound):
                found.append([elapsed[a], elapsed[b], peak, s])
    found.sort()
    merged = []
    for a, b, peak, s in found:
        if merged and a <= merged[-1]['end']:
            merged[-1]['end'] = max(merged[-1]['end'], b)
            merged[-1]['peaks'].append(peak)
        else:
            merged.append(dict(start=a, end=b, peaks=[peak]))
    out = []
    for n, m in enumerate(merged):
        devs = {p: deviations(values[p], ref) for p in m['peaks']}
        peak = max(devs, key=lambda p: max(d['beyond_rest'] for d in devs[p].values()))
        out.append(dict(candidate=f'T{n + 1}', start_seconds=round(m['start'], 3), end_seconds=round(m['end'], 3),
                        frames=sum(1 for i in index if m['start'] <= elapsed[i] <= m['end']),
                        peak_seconds=round(elapsed[peak], 3), peak_frame=peak, peak_deviation=devs[peak],
                        measured_reading=reading(devs[peak])))
    return out


def plot(values, ref, elapsed, cands, width=1200, height=420):
    """BGR image: the three signals over time, the rest range as a grey band, candidates shaded."""
    import cv2
    img = np.full((height, width, 3), 255, np.uint8)
    t_max = max(elapsed) if elapsed else 1.0
    lanes = [s for s in SIGNALS if s in ref]
    lane_h = (height - 30) // max(1, len(lanes))
    X = lambda t: int(40 + (width - 60) * t / t_max)
    for c in cands:
        cv2.rectangle(img, (X(c['start_seconds']), 0), (max(X(c['end_seconds']), X(c['start_seconds']) + 2), height - 30),
                      (215, 235, 255), -1)
        cv2.putText(img, c['candidate'], (X(c['peak_seconds']) - 8, 12), 0, 0.4, (0, 90, 200), 1)
    for k, s in enumerate(lanes):
        top = 16 + k * lane_h
        pts = [(i, values[i][s]) for i in sorted(values) if values[i].get(s) is not None]
        vs = [v for _, v in pts] + [ref[s]['median']]
        lo, hi = min(vs), max(vs)
        span = (hi - lo) or 1.0
        Y = lambda v: int(top + lane_h - 8 - (lane_h - 16) * (v - lo) / span)
        m, d = ref[s]['median'], ref[s]['max_deviation']
        cv2.rectangle(img, (40, Y(m + d)), (width - 20, Y(m - d)), (225, 225, 225), -1)
        for (a, va), (b, vb) in zip(pts, pts[1:]):
            if b == a + 1:
                cv2.line(img, (X(elapsed[a]), Y(va)), (X(elapsed[b]), Y(vb)), (120, 40, 0), 1)
        label = {'roll_deg': 'roll deg (+ right lower)', 'aspect': 'shape short/long (low: far lower, high: near lower)'}[s]
        cv2.putText(img, label, (44, top + 10), 0, 0.42, (0, 0, 0), 1)
    for t in range(0, int(t_max) + 1, max(1, int(t_max) // 20)):
        cv2.line(img, (X(t), height - 30), (X(t), height - 24), (0, 0, 0), 1)
        cv2.putText(img, f'{t}s', (X(t) - 8, height - 10), 0, 0.38, (0, 0, 0), 1)
    return img


def final_corner(start, tilts):
    """start: 'far-left' etc.; tilts: ordered lists of lower edges. The ball rolls to the lower side on each axis."""
    fb, lr = start.split('-')
    for lower in tilts:
        for edge in lower:
            if edge in ('far', 'near'):
                fb = edge
            elif edge in ('left', 'right'):
                lr = edge
    return f'{fb}-{lr}'


IMAGE_TERMS = {'far': 'top', 'near': 'bottom', 'left': 'left', 'right': 'right'}


def image_terms(corner):
    """'near-right' -> 'bottom-right': the far side of the box is the top of the image."""
    fb, lr = corner.split('-')
    return f'{IMAGE_TERMS[fb]}-{lr}'
