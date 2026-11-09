"""People map for a time window, run in a torch environment (vstat) by video_people_map.

  people_map_worker.py VIDEO START END FPS OUTDIR [--prompt person] [--min-score 0.35]

For each sampled frame: SAM3 (transformers, facebook/sam3) text-prompt detection; tracking by predicting each track
with the LOCAL background shift around it (phase correlation on a patch) and matching feet nearest-neighbour; motion
reported RELATIVE TO THE LOCAL BACKGROUND (so camera pans and chairlift parallax cancel); ViTPose-base (Apache-2.0)
keypoints only for boxes at least 40 px tall, giving a coarse facing; box height over time (bending, crouching,
sitting show as a drop). Writes people_map.json and overlay.jpg (numbered IDs on sampled frames) to OUTDIR.
Built for HSS failures: the wrong person chosen for a description (q164, q170, q181), walking direction judged from
one silhouette (q164), a posture change at the decisive instant (q171)."""
import argparse
import json
import math
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, Sam3Model, Sam3Processor, VitPoseForPoseEstimation

HUB = os.environ.get('VR_HF_HUB', '/scratch/gpfs/KARTHIKN/dl3533/hf_cache/hub')
SAM3 = f'{HUB}/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7'
POSE = f'{HUB}/models--usyd-community--vitpose-base-simple/snapshots/a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45'
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
COCO = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_sho', 'r_sho', 'l_elb', 'r_elb', 'l_wri', 'r_wri',
        'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ank', 'r_ank']
POSE_MIN_PX = 40
MAX_FRAMES = 120


def read_frames(video, start, end, fps):
    cap = cv2.VideoCapture(video)
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(native / fps))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    out, k = [], 0
    while len(out) < MAX_FRAMES:
        ok, f = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t > end + 1e-6:
            break
        if k % step == 0:
            out.append((round(t, 3), f))
        k += 1
    cap.release()
    return out


def facing(kp, sc, thr=0.3):
    """Coarse facing from 2D keypoints. The person's left shoulder to the image RIGHT of their right shoulder
    means the chest faces the camera."""
    k = {n: (kp[i], sc[i]) for i, n in enumerate(COCO)}
    face = float(np.mean([k[n][1] for n in ('nose', 'l_eye', 'r_eye')]))
    dx = None
    if k['l_sho'][1] > thr and k['r_sho'][1] > thr:
        dx = float(k['l_sho'][0][0] - k['r_sho'][0][0])
    elif k['l_hip'][1] > thr and k['r_hip'][1] > thr:
        dx = float(k['l_hip'][0][0] - k['r_hip'][0][0])
    if dx is None:
        return 'unknown'
    if face > 0.5 and dx > 0:
        return 'toward camera'
    if face < 0.3 and dx < 0:
        return 'away from camera'
    if abs(dx) < 3:
        return 'side-on'
    return 'toward camera (weak)' if dx > 0 else 'away from camera (weak)'


def local_shift(prev, cur, box):
    H, W = cur.shape
    h = max(8.0, box[3] - box[1])
    cx, cy = (box[0] + box[2]) / 2, box[3]
    x0, x1 = int(max(0, cx - 4 * h)), int(min(W, cx + 4 * h))
    y0, y1 = int(max(0, cy - 3 * h)), int(min(H, cy + 2 * h))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return 0.0, 0.0
    win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
    (bx, by), _ = cv2.phaseCorrelate(prev[y0:y1, x0:x1], cur[y0:y1, x0:x1], win)
    return float(bx), float(by)


def direction(dx, dy, h):
    """Image-plane direction words for a background-relative displacement, ignoring jitter under 0.3 body heights."""
    if math.hypot(dx, dy) < 0.3 * max(h, 8):
        return 'stationary or small motion'
    parts = []
    if abs(dx) >= 0.5 * abs(dy):
        parts.append('right' if dx > 0 else 'left')
    if abs(dy) >= 0.5 * abs(dx):
        parts.append('down/toward camera' if dy > 0 else 'up/away from camera')
    return ' and '.join(parts) + ' (image)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('start', type=float); ap.add_argument('end', type=float)
    ap.add_argument('fps', type=float); ap.add_argument('outdir')
    ap.add_argument('--prompt', default='person'); ap.add_argument('--min-score', type=float, default=0.35)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    sp = Sam3Processor.from_pretrained(SAM3, local_files_only=True)
    sm = Sam3Model.from_pretrained(SAM3, local_files_only=True).to(dev).eval()
    pp = pm = None

    frames = read_frames(a.video, a.start, a.end, a.fps)
    if not frames:
        raise SystemExit('no frames decoded in the window')
    tracks, next_id, prev_gray, prev_t = {}, 1, None, None
    per_frame = []
    for t, f in frames:
        img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inp = sp(images=img, text=a.prompt, return_tensors='pt').to(dev)
        with torch.no_grad():
            o = sm(**inp)
        res = sp.post_process_instance_segmentation(o, threshold=a.min_score, mask_threshold=0.5,
                                                    target_sizes=[img.size[::-1]])[0]
        dets = [dict(box=[round(float(v), 1) for v in b.tolist()], score=round(float(s), 3), facing='unknown')
                for b, s in zip(res['boxes'], res['scores'])]
        big = [d for d in dets if d['box'][3] - d['box'][1] >= POSE_MIN_PX]
        if big:
            if pm is None:
                pp = AutoProcessor.from_pretrained(POSE, local_files_only=True)
                pm = VitPoseForPoseEstimation.from_pretrained(POSE, local_files_only=True).to(dev).eval()
            xywh = [[[d['box'][0], d['box'][1], d['box'][2] - d['box'][0], d['box'][3] - d['box'][1]] for d in big]]
            pin = pp(img, boxes=xywh, return_tensors='pt').to(dev)
            with torch.no_grad():
                po = pm(**pin)
            for d, p in zip(big, pp.post_process_pose_estimation(po, boxes=xywh)[0]):
                d['facing'] = facing(p['keypoints'].cpu().numpy(), p['scores'].cpu().numpy())
        preds = {}
        if prev_gray is not None:
            for tid, tr in tracks.items():
                if tr['last_t'] != prev_t:
                    continue
                bx, by = local_shift(prev_gray, gray, tr['last_box'])
                b = tr['last_box']
                preds[tid] = ((b[0] + b[2]) / 2 + bx, b[3] + by, bx, by, max(8.0, b[3] - b[1]))
        used = set()
        for d in sorted(dets, key=lambda d: -d['score']):
            b = d['box']; feet = ((b[0] + b[2]) / 2, b[3]); best, bi = 1e9, None
            for tid, (px, py, bx, by, h) in preds.items():
                dist = math.hypot(feet[0] - px, feet[1] - py)
                if tid not in used and dist < max(6.0, 0.9 * h) and dist < best:
                    best, bi = dist, tid
            if bi is None:
                bi = next_id; next_id += 1
                tracks[bi] = dict(path=[], rel=[0.0, 0.0])
            else:
                lf = tracks[bi]['path'][-1]['feet']
                tracks[bi]['rel'][0] += (feet[0] - lf[0]) - preds[bi][2]
                tracks[bi]['rel'][1] += (feet[1] - lf[1]) - preds[bi][3]
            used.add(bi)
            tracks[bi].update(last_box=b, last_t=t)
            tracks[bi]['path'].append(dict(t=t, feet=[round(feet[0], 1), round(feet[1], 1)], h=round(b[3] - b[1], 1),
                                           box=b, facing=d['facing'], rel=[round(v, 1) for v in tracks[bi]['rel']]))
            d['id'] = bi
        per_frame.append((t, img, dets))
        prev_gray, prev_t = gray, t

    people = []
    for tid, tr in tracks.items():
        p = tr['path']
        hs = [q['h'] for q in p]
        h = float(np.median(hs))
        dt = p[-1]['t'] - p[0]['t']
        dx, dy = p[-1]['rel']
        votes = {}
        for q in p:
            votes[q['facing']] = votes.get(q['facing'], 0) + 1
        known = {k: v for k, v in votes.items() if k != 'unknown'}
        people.append(dict(
            id=tid, seen=[p[0]['t'], p[-1]['t']], samples=len(p), first_box=p[0]['box'], last_box=p[-1]['box'],
            median_height_px=round(h, 1),
            motion_vs_local_background_px=[round(dx), round(dy)],
            motion_px_per_s=[round(dx / dt, 1), round(dy / dt, 1)] if dt > 0 else None,
            motion=direction(dx, dy, h) if len(p) >= 3 else 'too few samples',
            facing=max(known, key=known.get) if known and sum(known.values()) >= max(2, len(p) // 3) else
            ('unknown (too small for pose)' if h < POSE_MIN_PX else 'unknown'),
            height_change=(f"box height {min(hs):.0f}-{max(hs):.0f} px; lowest at {p[int(np.argmin(hs))]['t']:.2f}s"
                           if len(p) >= 3 and min(hs) < 0.8 * max(hs) else None)))
    people.sort(key=lambda r: (-r['samples'], r['id']))
    # groups: people whose first feet lie within 1.5 body heights of each other at the same time
    groups, seen = [], set()
    for r in people:
        if r['id'] in seen or r['samples'] < 3:
            continue
        g = [r]
        for s in people:
            if s is r or s['id'] in seen or s['samples'] < 3:
                continue
            fa = ((r['first_box'][0] + r['first_box'][2]) / 2, r['first_box'][3])
            fb = ((s['first_box'][0] + s['first_box'][2]) / 2, s['first_box'][3])
            if abs(r['seen'][0] - s['seen'][0]) < 1.0 and math.hypot(fa[0] - fb[0], fa[1] - fb[1]) < 1.5 * max(
                    r['median_height_px'], s['median_height_px']):
                g.append(s)
        if len(g) > 1:
            seen.update(x['id'] for x in g)
            mx = float(np.mean([x['motion_vs_local_background_px'][0] for x in g]))
            my = float(np.mean([x['motion_vs_local_background_px'][1] for x in g]))
            groups.append(dict(ids=[x['id'] for x in g], size=len(g),
                               near_px=[round(float(np.mean([(x['first_box'][0] + x['first_box'][2]) / 2 for x in g]))),
                                        round(float(np.mean([x['first_box'][3] for x in g])))],
                               mean_motion_px=[round(mx), round(my)],
                               motion=direction(mx, my, float(np.mean([x['median_height_px'] for x in g])))))

    # overlay sheet: up to 6 sampled frames with numbered boxes
    pick = sorted({round(k * (len(per_frame) - 1) / 5) for k in range(6)}) if len(per_frame) > 1 else [0]
    tiles = []
    for k in pick:
        t, img, dets = per_frame[k]
        ov = img.copy(); dr = ImageDraw.Draw(ov)
        font = ImageFont.truetype(FONT, max(12, img.size[1] // 36))
        for d in dets:
            b = d['box']
            dr.rectangle(b, outline=(255, 255, 0), width=max(1, img.size[1] // 360))
            dr.text((b[0], max(0, b[1] - font.size - 2)), str(d['id']), fill=(255, 255, 0), font=font,
                    stroke_width=2, stroke_fill=(0, 0, 0))
        dr.text((6, 6), f't={t:.2f}s', fill=(0, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        scale = 640 / ov.width
        tiles.append(ov.resize((640, round(ov.height * scale))))
    cols = 2 if len(tiles) > 1 else 1
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new('RGB', (cols * 640, rows * tiles[0].height), (0, 0, 0))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % cols) * 640, (k // cols) * tiles[0].height))
    sheet.save(os.path.join(a.outdir, 'overlay.jpg'), quality=85)
    json.dump(dict(window=[a.start, a.end], fps=a.fps, prompt=a.prompt, frames=len(per_frame),
                   overlay_times=[per_frame[k][0] for k in pick], people=people[:40], groups=groups[:10]),
              open(os.path.join(a.outdir, 'people_map.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
