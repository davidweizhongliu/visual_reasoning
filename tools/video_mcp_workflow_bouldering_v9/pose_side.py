"""Side-of-body measurement for a quick action: where the actor's fastest-moving wrist is, relative to
the torso, at the START of the swing (just before its speed peak) and at the peak.

Frames around the key moment are decoded exactly (source indices), cropped around the agent's point on
the actor, upscaled, and passed to the RTMPose build (RTMDet-m person detector + RTMPose-m COCO-17,
open-mmlab/mmpose, Apache-2.0) in its own Python. The actor is the detected person nearest the point,
followed frame to frame; frames where that box jumps are flagged. Sides are in IMAGE terms
(image-left / image-right); which label a side means (hand, viewpoint) is the agent's reference.
Offsets are in torso lengths (shoulder-centre to hip-centre). A measurement is "stable" only when
every start-of-swing sample has the same sign and their median is at least MIN_OFFSET.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get('VR_POSE_BUILD', '/scratch/gpfs/KARTHIKN/dl3533/visual_reasoning/tools/video_mcp_inference/'
                            'jobs/003eff1080f87616466384bb7672c7e7fd782d14bda89bafe6570c1757dd1ba3/build'))
MODEL_ROOT = Path(os.environ.get('VR_POSE_MODEL_ROOT', str(HERE / 'pose_model_root')))
BEFORE, AFTER = 0.6, 0.3      # seconds decoded around the key moment
SEARCH = 0.3                  # the wrist speed peak is sought within key moment +- SEARCH
START = (4, 3, 2)             # start-of-swing samples: native frames before the speed peak
MIN_OFFSET = 0.25             # torso lengths
JUMP = 0.6                    # box-centre jump (in box heights) between frames that breaks the track
UPSCALE_TO = 600              # crop height after upscaling, pixels
EDGES = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [12, 14], [13, 15], [14, 16]]


def _python():
    found = sorted((BUILD / 'python').glob('cpython-3.10*/bin/python3.10'))
    if not found:
        raise RuntimeError(f'pose build python not found under {BUILD}/python')
    return str(found[0])


def _run_pose(frames, timeout):
    """frames: list of RGB PIL images -> adapter records (one per frame)."""
    import cv2
    with tempfile.TemporaryDirectory(prefix='pose_') as tmp:
        tmp = Path(tmp)
        w, h = frames[0].size
        writer = cv2.VideoWriter(str(tmp / 'clip.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 25, (w, h))
        for f in frames:
            writer.write(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR))
        writer.release()
        env = dict(PATH='/usr/bin:/bin', HOME=os.environ.get('HOME', '/tmp'),
                   PYTHONPATH=str(BUILD / 'venv/lib/python3.10/site-packages'),
                   CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
        # One GPU job at a time on this host: a GPU pose run takes slot 0, the lock that model builds and local
        # SAM3/D4RT runs share (run_local_gpu_job.sh, build_model_locally.sh). A CPU run (CUDA_VISIBLE_DEVICES='')
        # takes no slot.
        lock = None
        if env['CUDA_VISIBLE_DEVICES'] != '':
            import fcntl
            slot_dir = Path(os.environ.get('VR_LOCAL_GPU_SLOT_DIR', f'/tmp/vr-gpu-slots-{os.getuid()}'))
            slot_dir.mkdir(parents=True, exist_ok=True)
            lock = open(slot_dir / 'slot0', 'a')
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            proc = subprocess.run([_python(), str(MODEL_ROOT / 'adapter.py'), '--video', str(tmp / 'clip.mp4'),
                                   '--output', str(tmp / 'out'), '--model-root', str(MODEL_ROOT)],
                                  env=env, capture_output=True, text=True, timeout=timeout)
        finally:
            if lock is not None:
                lock.close()
        if proc.returncode != 0:
            raise RuntimeError('pose model failed: ' + (proc.stderr or proc.stdout)[-600:])
        return json.loads((tmp / 'out' / 'predictions.json').read_text())['records']


def _geom(person):
    k = np.asarray(person['keypoints'], float)
    torso = k[[5, 6, 11, 12]].mean(0)
    length = np.linalg.norm(k[[5, 6]].mean(0) - k[[11, 12]].mean(0)) + 1e-6
    return k, torso, length


def measure(inspector, video_path, key_seconds, subject_xy, box=None, timeout=600):
    from change_events import _decode
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    if not (isinstance(subject_xy, list) and len(subject_xy) == 2):
        raise ValueError('subject_xy: [x, y] source pixels on the actor at key_moment_seconds')
    key = float(key_seconds)
    indices = [i for i, t in enumerate(elapsed) if key - BEFORE <= t <= key + AFTER]
    if len(indices) < 8:
        raise ValueError('key_moment_seconds too close to the ends of the video')
    side = int(box or max(96, round(video['height'] * 0.45)))
    cx, cy = float(subject_xy[0]), float(subject_xy[1])
    x0 = int(min(max(0, cx - side / 2), max(0, video['width'] - side)))
    y0 = int(min(max(0, cy - side * 0.55), max(0, video['height'] - side)))
    crop = (x0, y0, min(video['width'], x0 + side), min(video['height'], y0 + side))
    scale = UPSCALE_TO / (crop[3] - crop[1])
    decoded = _decode(video, indices, 300)
    frames = [decoded[i].crop(crop).resize((int((crop[2] - crop[0]) * scale), UPSCALE_TO), Image.Resampling.LANCZOS)
              for i in indices]
    records = _run_pose(frames, timeout)
    # Follow the person nearest the agent's point (crop coordinates), frame to frame.
    seed = np.array([(cx - crop[0]) * scale, (cy - crop[1]) * scale])
    key_pos = min(range(len(indices)), key=lambda n: abs(elapsed[indices[n]] - key))
    track, jumps = [None] * len(indices), []

    def nearest(n, ref):
        people = (records[n].get('data') or {}).get('persons', [])
        best = None
        for p in people:
            bx0, by0, bx1, by1 = p['bbox_xyxy']
            c = np.array([(bx0 + bx1) / 2, (by0 + by1) / 2])
            d = np.linalg.norm(c - ref) / max(by1 - by0, 1)
            if best is None or d < best[0]:
                best = (d, p, c)
        return best
    first = nearest(key_pos, seed)
    if first is None:
        raise ValueError('no person detected near subject_xy at the key moment; give a point on the actor')
    track[key_pos], ref = first[1], first[2]
    for order in (range(key_pos + 1, len(indices)), range(key_pos - 1, -1, -1)):
        ref = first[2]
        for n in order:
            got = nearest(n, ref)
            if got is None or got[0] > JUMP:
                jumps.append(n)
                continue
            track[n], ref = got[1], got[2]
    # Wrist speed relative to the torso; the faster wrist at the peak is the acting arm.
    speed = {}
    for n in range(1, len(indices) - 1):
        a, b, c = track[n - 1], track[n], track[n + 1]
        if not (a and b and c):
            continue
        ka, ta, _ = _geom(a); kc, tc, _ = _geom(c); _, _, length = _geom(b)
        speed[n] = max((np.linalg.norm((kc[w] - tc) - (ka[w] - ta)) / 2 / length, w) for w in (9, 10))
    window = [n for n in speed if abs(elapsed[indices[n]] - key) <= SEARCH]
    if not window:
        return dict(status='unavailable', reason='the actor was not tracked through the key moment',
                    tracked_frames=sum(t is not None for t in track), frames=len(indices)), frames, crop, indices, track, None
    peak = max(window, key=lambda n: speed[n][0])
    wrist = speed[peak][1]

    def offset(n):
        if not (0 <= n < len(track)) or track[n] is None:
            return None
        k, torso, length = _geom(track[n])
        return round(float((k[wrist][0] - torso[0]) / length), 2)
    start = [offset(peak - d) for d in START]
    start_vals = [v for v in start if v is not None]
    median = float(np.median(start_vals)) if start_vals else None
    stable = (len(start_vals) >= 2 and abs(median) >= MIN_OFFSET
              and all(np.sign(v) == np.sign(median) for v in start_vals))
    conf = float(track[peak]['keypoint_scores'][wrist])
    result = dict(
        status='stable' if stable else 'uncertain',
        start_side=None if median is None else ('image-right' if median > 0 else 'image-left'),
        start_offset_torso_lengths=None if median is None else round(median, 2),
        start_samples=start, peak_seconds=round(elapsed[indices[peak]], 3),
        peak_side='image-right' if offset(peak) > 0 else 'image-left', peak_offset_torso_lengths=offset(peak),
        wrist_confidence_at_peak=round(conf, 2), track_breaks=len(jumps),
        note=('Side of the actor\'s fastest-moving wrist relative to the torso centre, in image terms, at the start '
              'of the swing (0.16-0.08 s before the wrist speed peak) and at the peak. The start side is where the '
              'action begins (for a hit, usually the contact side); the peak side is often the follow-through. '
              'Map image sides to labels with your workflow_reference (viewpoint, which hand). "uncertain" means '
              'the samples disagree or sit near the torso centre: decide from the frames.'))
    return result, frames, crop, indices, track, (peak, wrist)


def overlay(frames, indices, elapsed, track, pick, limit=6):
    """Skeleton sheet of the start samples and the peak (or the middle frames when unavailable)."""
    if pick:
        peak, wrist = pick
        chosen = [n for n in (peak - 4, peak - 3, peak - 2, peak, peak + 2) if 0 <= n < len(frames)]
    else:
        mid = len(frames) // 2
        chosen, wrist = list(range(max(0, mid - 3), min(len(frames), mid + 3))), None
    chosen = chosen[:limit]
    tile_h = 300
    tiles = []
    for n in chosen:
        img = frames[n].copy()
        draw = ImageDraw.Draw(img)
        p = track[n]
        if p:
            k, torso, _ = _geom(p)
            for a, b in EDGES:
                draw.line([tuple(k[a]), tuple(k[b])], fill=(255, 230, 0), width=3)
            draw.ellipse([torso[0] - 7, torso[1] - 7, torso[0] + 7, torso[1] + 7], fill=(0, 220, 0))
            if wrist is not None:
                x, y = k[wrist]
                draw.ellipse([x - 11, y - 11, x + 11, y + 11], outline=(255, 0, 0), width=3)
        draw.text((6, 6), f'{elapsed[indices[n]]:.2f}s' + ('' if p else ' (no track)'), fill=(255, 255, 0))
        tiles.append(img.resize((int(img.width * tile_h / img.height), tile_h)))
    sheet = Image.new('RGB', (sum(t.width + 4 for t in tiles), tile_h), (20, 20, 20))
    x = 0
    boxes = []
    for t in tiles:
        sheet.paste(t, (x, 0)); boxes.append([x, 0, x + t.width, tile_h]); x += t.width + 4
    return sheet, chosen, boxes
