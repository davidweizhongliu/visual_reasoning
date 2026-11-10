"""vt body: close-ups of one person's head, hands and feet over a window - so the parts that touch, hold, hit or turn
are in front of you whatever you were looking at.

The person is found on each sampled frame with SAM3 (the instance nearest the previous one; --who-at picks the first)
and ViTPose (usyd-community/vitpose-base-simple, Apache-2.0) gives the keypoints: head = nose/eyes/ears, hands =
wrists extended toward the fingers (along the forearm), feet = ankles. Each part is cropped around its keypoint,
enlarged, and laid out as one row per part with the times above. Crop size scales with the person's box height, so a
small or distant person gets the same framing as a near one. Parts the pose model does not find (cartoons, occlusion,
low resolution) are marked "not found" on that frame instead of guessed.
"""
import numpy as np
from PIL import Image, ImageDraw

from . import media
from .spatial import _masks, _pose

MAX_FRAMES = 96
TILE = 180
# crop half-size as a fraction of the person's box height: a head is about 1/7-1/8 of standing height and a hand about
# 1/10; half-sizes of ~1/8 (head) and ~1/7 (hands, which also need the object they hold) keep the part plus its
# immediate surroundings (standard human body proportions, not tuned to a clip)
HALF = {'head': 1 / 8, 'left hand': 1 / 7, 'right hand': 1 / 7, 'left foot': 1 / 9, 'right foot': 1 / 9}
COCO_ALL = {0: 'nose', 1: 'left eye', 2: 'right eye', 3: 'left ear', 4: 'right ear', 7: 'left elbow',
            8: 'right elbow', 9: 'left wrist', 10: 'right wrist', 15: 'left ankle', 16: 'right ankle'}
MIN_SCORE = 0.3        # ViTPose keypoint confidence below 0.3 is unreliable (the model's own usual cut-off)


def _pose_all(img, box):
    import torch
    from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rid = 'usyd-community/vitpose-base-simple'
    proc, model = media.cached_model(('vitpose', rid, dev), lambda: (
        VitPoseImageProcessor.from_pretrained(rid), VitPoseForPoseEstimation.from_pretrained(rid).to(dev).eval()))
    coco = [[box[0], box[1], box[2] - box[0], box[3] - box[1]]]
    inp = proc(img, boxes=[coco], return_tensors='pt').to(dev)
    with torch.no_grad():
        out = model(**inp)
    p = proc.post_process_pose_estimation(out, boxes=[coco])[0][0]
    kp, sc = p['keypoints'].cpu().numpy(), p['scores'].cpu().numpy()
    return {COCO_ALL[i]: (float(kp[i][0]), float(kp[i][1]), float(sc[i])) for i in COCO_ALL}


def _part_centres(k, box):
    """Centre of each part (image pixels) or None, from keypoints with confidence >= MIN_SCORE."""
    ok = lambda n: k[n][2] >= MIN_SCORE
    out = {}
    head = [k[n] for n in ('nose', 'left eye', 'right eye', 'left ear', 'right ear') if ok(n)]
    out['head'] = (float(np.mean([h[0] for h in head])), float(np.mean([h[1] for h in head]))) if head else None
    for side in ('left', 'right'):
        w, e = f'{side} wrist', f'{side} elbow'
        if ok(w):
            x, y = k[w][0], k[w][1]
            if ok(e):                                  # the hand lies beyond the wrist along the forearm
                x, y = x + 0.35 * (x - k[e][0]), y + 0.35 * (y - k[e][1])
            out[f'{side} hand'] = (x, y)
        else:
            out[f'{side} hand'] = None
        a = f'{side} ankle'
        out[f'{side} foot'] = (k[a][0], k[a][1]) if ok(a) else None
    return out


def body(video, who, start, end, fps=None, who_at=None, threshold=0.4):
    info = media.probe(video)
    start, end = max(0.0, start), min(end, info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    fps = fps or 6.0
    if (end - start) * fps > MAX_FRAMES:
        raise SystemExit(f'{int((end - start) * fps)} frames; at most {MAX_FRAMES} (narrow the window or lower --fps)')
    pt = tuple(float(v) for v in who_at.split(',')[:2]) if who_at else None
    prev = None
    rows = {p: [] for p in HALF}
    times, found_n = [], {p: 0 for p in HALF}
    who_missing, fallback_used, person_missing, at_head = 0, 0, 0, []
    for t, arr in media.frames_at_rate(video, start, end, fps, info=info):
        img = Image.fromarray(arr)
        cands = _masks(img, who, threshold, top=6)
        if not cands and who != 'person':
            # the outline model finds things by appearance, not by name: fall back to the people in the frame
            who_missing += 1
            cands = sorted(_masks(img, 'person', threshold, top=6),
                           key=lambda c: -(c[1][2] - c[1][0]) * (c[1][3] - c[1][1]))
            fallback_used += bool(cands)
        times.append(round(t, 2))
        at_head.append({})
        if not cands:
            person_missing += 1
            for p in HALF:
                rows[p].append(None)
            continue
        ref = pt or prev
        if ref is not None:
            m, b = min(cands, key=lambda c: np.hypot((c[1][0] + c[1][2]) / 2 - ref[0], (c[1][1] + c[1][3]) / 2 - ref[1]))
        else:
            m, b = cands[0]
        pt = None
        prev = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        try:
            k = _pose_all(img, b)
            centres = _part_centres(k, b)
        except Exception:
            centres = {p: None for p in HALF}
        bh = max(8.0, b[3] - b[1])
        # where each hand is relative to the head: within a head's size (1/8 of the person's height) of the head
        # centre = at the head; above/behind it is told by the hand's height against the eyes
        hc = centres.get('head')
        for side in ('left hand', 'right hand'):
            hp = centres.get(side)
            if hc is not None and hp is not None and np.hypot(hp[0] - hc[0], hp[1] - hc[1]) <= 2 * HALF['head'] * bh:
                at_head[-1][side] = True
        for p in HALF:
            c = centres.get(p)
            if c is None and p == 'head':             # fall back to the top of the person's box
                c = ((b[0] + b[2]) / 2, b[1] + bh * HALF['head'])
                tag = 'top of box'
            else:
                tag = None
            if c is None:
                rows[p].append(None)
                continue
            h = HALF[p] * bh
            crop = img.crop((int(max(0, c[0] - h)), int(max(0, c[1] - h)), int(min(img.width, c[0] + h)),
                             int(min(img.height, c[1] + h))))
            s = TILE / max(crop.width, crop.height, 1)
            crop = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS)
            rows[p].append((crop, tag))
            if tag is None:
                found_n[p] += 1
    if not times:
        raise SystemExit('No frames in the window')
    # one sheet per 16 frames: rows = parts, columns = frames
    images = []
    blank = Image.new('RGB', (TILE, TILE), (30, 30, 30))
    for s0 in range(0, len(times), 16):
        cols = list(range(s0, min(len(times), s0 + 16)))
        tiles, labels = [], []
        for p in HALF:
            for i in cols:
                r = rows[p][i]
                if r is None:
                    im = blank.copy()
                    ImageDraw.Draw(im).text((8, TILE // 2 - 8), 'not found', fill=(200, 200, 200))
                    tiles.append(im)
                else:
                    tiles.append(r[0])
                labels.append(f'{p} {times[i]}s' + (' (box top)' if r and r[1] else ''))
        images.append(media.save(media.sheet(tiles, labels, len(cols), f'"{who}" body parts {times[cols[0]]}-'
                                             f'{times[cols[-1]]}s (rows: head, left hand, right hand, left foot, '
                                             'right foot)', TILE), f'body_{start:.0f}_{end:.0f}.jpg'))
    n = len(times)
    # segments where a hand is at the head
    head_lines = []
    for side in ('left hand', 'right hand'):
        seg = None
        for i, t in enumerate(times):
            if at_head[i].get(side):
                seg = [t, t] if seg is None else [seg[0], t]
            elif seg is not None:
                head_lines.append(f'{side} at the head {seg[0]}-{seg[1]}s')
                seg = None
        if seg is not None:
            head_lines.append(f'{side} at the head {seg[0]}-{seg[1]}s')
    warn = []
    if who_missing:
        warn.append(f'"{who}" was NOT FOUND by the outline model on {who_missing} of {n} frames (it finds people by '
                    'appearance, not by name: describe them, e.g. "player in light blue #23")'
                    + (f'; on {fallback_used} of those the largest person in the frame was used instead - check the '
                       'sheets show the person you mean' if fallback_used else ''))
    if person_missing:
        warn.append(f'no person found at all on {person_missing} of {n} frames (close-ups of a face or hand show no '
                    'whole person: look at the frames themselves)')
    return dict(command='body', who=who, window=[round(start, 2), round(end, 2)], fps=round(fps, 2), images=images,
                note='Close-ups follow the pose model\'s keypoints (confidence >= 0.3); "left/right" are the person\'s '
                     'own sides. Look at the sheets: they show what each part touches, holds or hits. "not found" '
                     'means the pose model did not find that part on that frame (hidden, small, blurred or a '
                     'cartoon) - it is not evidence that the part is absent.',
                parts_found=[f'{p}: found on {found_n[p]} of {n} frames' for p in HALF],
                person_found=warn or [f'"{who}" found on every frame'])
