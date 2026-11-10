"""vt measure / vt depth: lengths and ratios of lines drawn on one frame, and which things are nearer the camera.

Depth uses Depth Anything V2 Small (Apache-2.0) through transformers when installed (extra 'depth'); relative only,
scaled within the frame (1 = nearest). The model id can be changed with VT_DEPTH_MODEL.
"""
import math
import os

import numpy as np
from PIL import ImageDraw

from . import media

DEPTH_MODEL = os.environ.get('VT_DEPTH_MODEL', 'depth-anything/Depth-Anything-V2-Small-hf')
COLOURS = [(255, 80, 80), (80, 200, 255), (255, 220, 0), (120, 255, 120), (255, 120, 255), (255, 160, 60)]
LIMIT = ('Relative depth on one frame, not metres; 1 = nearest in this frame. Thin, reflective or sky-adjacent things '
         'can be wrong; the ground-contact row (lower in the image = nearer on level ground) is an independent check.')


def disparity(image):
    """Relative inverse depth (larger = nearer) as an HxW array, or None when the depth extra is not installed."""
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError:
        return None
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    proc, model = media.cached_model(('depth', DEPTH_MODEL, dev), lambda: (
        AutoImageProcessor.from_pretrained(DEPTH_MODEL),
        AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(dev).eval()))
    with torch.no_grad():
        out = model(**{k: v.to(dev) for k, v in proc(images=image, return_tensors='pt').items()}).predicted_depth
        out = torch.nn.functional.interpolate(out.unsqueeze(1), size=image.size[::-1], mode='bicubic',
                                              align_corners=False)
    return out[0, 0].float().cpu().numpy()


def _near(disp):
    lo, hi = np.percentile(disp, 1), np.percentile(disp, 99)
    return lambda v: round(float(np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)), 3)


def measure(video, at, lines):
    if not 1 <= len(lines) <= 6:
        raise SystemExit('Give 1..6 --line x0,y0,x1,y1,label in source pixels')
    info = media.probe(video)
    img = media.frame_at(video, at, info=info)
    disp = disparity(img)
    near = _near(disp) if disp is not None else None
    draw, out = ImageDraw.Draw(img), []
    for k, text in enumerate(lines):
        x0, y0, x1, y1, label = media.parse_box(text, info, line=True)
        label = label or f'line{k + 1}'
        length = math.hypot(x1 - x0, y1 - y0)
        row = dict(label=label, length_px=round(length, 1), line=[int(x0), int(y0), int(x1), int(y1)])
        if near:
            xs = np.linspace(x0, x1, 25).astype(int).clip(0, disp.shape[1] - 1)
            ys = np.linspace(y0, y1, 25).astype(int).clip(0, disp.shape[0] - 1)
            row['nearness'] = near(np.median(disp[ys, xs]))
        c = COLOURS[k % len(COLOURS)]
        draw.line([x0, y0, x1, y1], fill=c, width=4)
        draw.text((x0, max(0, y0 - 16)), f'{label}: {length:.0f}px' + (f" near {row['nearness']:.2f}" if near else ''),
                  fill=c)
        out.append(row)
    res = dict(command='measure', seconds=round(at, 2), lines=out, image=media.save(img, f'measure_{at:.0f}.jpg'))
    if len(out) >= 2 and out[1]['length_px']:
        res['ratio_first_to_second'] = round(out[0]['length_px'] / out[1]['length_px'], 3)
    if near:
        spread = max(o['nearness'] for o in out) - min(o['nearness'] for o in out)
        res['depth_warning'] = (f'lines lie at different depths (nearness differs by {spread:.2f}); pixel lengths are '
                                'not directly comparable' if spread > 0.15 else None)
        res['limitation'] = LIMIT
    else:
        res['note'] = 'Depth extra not installed: pixel lengths only; compare things at a similar distance.'
    return res


def depth(video, at, boxes=(), points=()):
    if not boxes and not points:
        raise SystemExit('Give --box x0,y0,x1,y1,label and/or --point x,y,label')
    info = media.probe(video)
    img = media.frame_at(video, at, info=info)
    disp = disparity(img)
    if disp is None:
        raise SystemExit("vt depth needs the 'depth' extra (torch + transformers)")
    near = _near(disp)
    items, draw = [], ImageDraw.Draw(img)
    for k, text in enumerate(boxes):
        x0, y0, x1, y1, label = media.parse_box(text, info)
        region = disp[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
        items.append(dict(label=label or f'box{k + 1}', nearness=near(np.median(region)), ground_contact_row=int(y1),
                          box=[int(x0), int(y0), int(x1), int(y1)]))
        draw.rectangle([x0, y0, x1, y1], outline=COLOURS[k % len(COLOURS)], width=3)
    for k, text in enumerate(points):
        parts = [p.strip() for p in text.split(',')]
        x, y = int(float(parts[0])), int(float(parts[1]))
        label = ','.join(parts[2:]) or f'point{k + 1}'
        patch = disp[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        items.append(dict(label=label, nearness=near(np.median(patch)), point=[x, y]))
        draw.ellipse([x - 8, y - 8, x + 8, y + 8], outline=COLOURS[(len(boxes) + k) % len(COLOURS)], width=3)
    for it in items:
        x, y = it.get('box', it.get('point'))[:2]
        draw.text((x, max(0, y - 16)), f"{it['label']} near {it['nearness']:.2f}", fill=(255, 255, 0))
    items.sort(key=lambda i: -i['nearness'])
    return dict(command='depth', prefer='For objects, prefer vt objects "<what>" --at T: depth and metres are measured on '
                                       "each object's own mask; boxes around thin objects include background.", seconds=round(at, 2), nearest_to_farthest=[i['label'] for i in items], items=items,
                image=media.save(img, f'depth_{at:.0f}.jpg'), limitation=LIMIT)
