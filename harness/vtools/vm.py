"""Tool-menu ablation: the vision models and signal tools behind vt, each a command of its own (flat, like the
expanding harness's fixed tools). Each prints the model's raw output as JSON; larger arrays are saved under ./vt_out/
(.npy, .png) for you to load with Python. Combining the outputs into an answer (which detection is which, distances,
contact, counts, timing) is up to you.

Looking
  video-info VIDEO                                          size, fps, duration, audio
  frames VIDEO --start S --end E [--fps F | --n N] [--roi x0,y0,x1,y1] [--tile W]   labelled frame sheets
  sweep VIDEO [--every S] [--tile W]                        the whole clip, one frame every S seconds, paged
  zoom VIDEO --box x0,y0,x1,y1 --start S --end E [--fps F]  one fixed region over a span, enlarged

Models
  sam3 VIDEO "<text>" --at T [--threshold P] [--top K]
        SAM3 (text-prompted instance segmentation) on one frame: per instance its score, box, mask area and centroid;
        masks saved as PNG
  sam3-video VIDEO "<text>" --start S --end E [--fps F] [--threshold P] [--top K]
        SAM3 on every sampled frame of a window (default 2/s, at most 160 frames): per frame, each detection's box,
        mask area and centroid; all masks saved in one .npz. Detections are NOT linked across frames
  siglip VIDEO "<text>" ["<text>" ...] [--start S --end E]
        SigLIP 2 image-text match probability (0..1) for every embedded frame of the clip, per text
  siglip-embed VIDEO [--start S --end E]
        SigLIP 2 image embeddings of every embedded frame (unit vectors), saved as .npy with their times: compare
        frames with each other (cosine similarity = dot product), e.g. to find where a moment is shown again
  depth-anything VIDEO --at T [--point x,y ...] [--box x0,y0,x1,y1 ...]
        Depth Anything relative inverse depth (larger = nearer, no units) at points and box medians; full map saved
        as .npy
  moge VIDEO --at T [--point x,y ...] [--box x0,y0,x1,y1 ...]
        MoGe-3 metric point map (metres, camera space: x right, y down, z forward) at points and box medians; full
        (H, W, 3) map and validity mask saved as .npy
  vitpose VIDEO --at T --box x0,y0,x1,y1 [--box ...]
        ViTPose body keypoints (17 COCO joints: x, y, confidence) for the person in each box
  text-detect VIDEO --at T [--min-score P]                  PP-OCRv5 text detection: boxes and scores
  ocr VIDEO --at T --box x0,y0,x1,y1 [--box ...]             GLM-OCR text recognition of each box
  whisper VIDEO [--start S --end E]                         Whisper transcript lines with times
  flow VIDEO --start S --end E [--fps F] [--roi x0,y0,x1,y1]
        dense optical flow (Farneback) between consecutive sampled frames: mean dx, dy and mean magnitude (pixels)
  framediff VIDEO --start S --end E [--roi x0,y0,x1,y1]
        mean absolute grey-level difference between every pair of consecutive frames (after removing a global shift)
  camera-shift VIDEO --start S --end E [--fps F] [--roi x0,y0,x1,y1]
        global image shift between consecutive sampled frames (phase correlation, pixels): a camera-motion signal

Coordinates are source pixels (video-info gives the size). Times are seconds from the start of the file.
"""
import argparse
import json
import os
import sys

import numpy as np

from . import media

GPU = {'sam3', 'sam3-video', 'siglip', 'siglip-embed', 'depth-anything', 'moge', 'vitpose', 'text-detect', 'ocr', 'whisper'}
LOOKING = {'video-info': 'info', 'frames': 'frames', 'sweep': 'sweep', 'zoom': 'zoom'}
NAMES = GPU | set(LOOKING) | {'flow', 'framediff', 'camera-shift'}
# Overlay mode (VT_OBSERVATION=overlay, 2026-12-06): the numeric sidecars (masks, depth and point maps, embeddings, full
# score series) are written to a private folder outside the agent's workspace (VT_FLAT_PRIVATE, hidden from the agent's
# sandbox by native.py; else a temp folder), read by the overlay renderer (observe_flat) and deleted after drawing.
# Unset (text mode): they go to ./vt_out/ as before.
SIDE = None
SIDECARS = {'sam3', 'sam3-video', 'siglip', 'siglip-embed', 'depth-anything', 'moge', 'framediff'}
COCO17 = ['nose', 'left eye', 'right eye', 'left ear', 'right ear', 'left shoulder', 'right shoulder', 'left elbow',
          'right elbow', 'left wrist', 'right wrist', 'left hip', 'right hip', 'left knee', 'right knee', 'left ankle',
          'right ankle']


def _side(name):
    d = SIDE or media.OUT_DIR
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def _r(v, n=3):
    return round(float(v), n)


def _instances(img, text, threshold, top):
    from .spatial import _masks
    out = []
    for k, (mask, box) in enumerate(_masks(img, text, threshold=threshold, top=top)):
        ys, xs = np.nonzero(mask)
        out.append(dict(id=k, box=[_r(v, 1) for v in box], mask_area_px=int(mask.sum()),
                        centroid=[_r(xs.mean(), 1), _r(ys.mean(), 1)] if len(xs) else None))
    return out


def _scores_of(text, threshold, top, img):
    from .spatial import _masks
    import torch  # noqa: F401  (SAM3 scores come with the masks; re-run to read them)
    return _masks(img, text, threshold=threshold, top=top)


def sam3(video, text, at, threshold, top):
    from .spatial import _masks
    from PIL import Image
    info = media.probe(video)
    img = media.frame_at(video, at, info=info)
    found = _masks(img, text, threshold=threshold, top=top)
    inst = []
    for k, (mask, box) in enumerate(found):
        ys, xs = np.nonzero(mask)
        path = _side(f'sam3_mask_{at:.2f}_{k}.png')
        Image.fromarray((mask * 255).astype(np.uint8)).save(path)
        inst.append(dict(id=k, box=[_r(v, 1) for v in box], mask_area_px=int(mask.sum()),
                         centroid=[_r(xs.mean(), 1), _r(ys.mean(), 1)] if len(xs) else None, mask_png=path))
    return dict(command='sam3', model='SAM3', text=text, at=at, threshold=threshold, n=len(inst), instances=inst,
                note='Ordered by score; ids are per call, not identities.')


def sam3_video(video, text, start, end, fps, threshold, top):
    from .spatial import _masks
    info = media.probe(video)
    fps = fps or 2.0
    if (end - start) * fps > 160:                  # vt's largest tracking window (vt origins / passes) is 160 frames
        fps = 160 / max(end - start, 1e-6)
    frames, masks = [], {}
    for k, (t, arr) in enumerate(media.frames_at_rate(video, start, end, fps, info=info)):
        from PIL import Image
        dets = []
        for j, (mask, box) in enumerate(_masks(Image.fromarray(arr), text, threshold=threshold, top=top)):
            ys, xs = np.nonzero(mask)
            masks[f'f{k}_d{j}'] = mask
            dets.append(dict(mask_key=f'f{k}_d{j}', box=[_r(v, 1) for v in box], mask_area_px=int(mask.sum()),
                             centroid=[_r(xs.mean(), 1), _r(ys.mean(), 1)] if len(xs) else None))
        frames.append(dict(t=_r(t, 2), detections=dets))
    path = _side(f'sam3_video_masks_{start:.1f}_{end:.1f}.npz')
    np.savez_compressed(path, **masks)
    return dict(command='sam3-video', model='SAM3', text=text, start=start, end=end, fps=_r(fps, 2),
                frames=frames, masks_npz=path,
                note='Detections are per frame and not linked: matching them across frames is up to you. Masks (source-'
                     'pixel boolean arrays) are in masks_npz under each detection\'s mask_key.')


def siglip(video, texts, start, end):
    from . import search
    times, prob, meta = search.scores(video, texts)
    times = np.asarray(times, float)
    keep = np.ones(len(times), bool)
    if start is not None:
        keep &= times >= start
    if end is not None:
        keep &= times <= end
    rows = [dict(t=_r(t, 2), **{q: _r(prob[j][i]) for j, q in enumerate(texts)})
            for i, t in enumerate(times) if keep[i]]
    path = _side('siglip_scores.json')
    with open(path, 'w') as f:
        json.dump(dict(times=times[keep].tolist(), scores={q: prob[j][keep].tolist() for j, q in enumerate(texts)}), f)
    show = rows if len(rows) <= 240 else rows[::max(1, len(rows) // 240)]
    return dict(command='siglip', model='SigLIP 2 (google/siglip2-so400m-patch14-384)', texts=texts, n_frames=len(rows),
                scores=show, full_scores_json=path,
                note='Sigmoid match probability per frame; comparable within a text, not across texts.')


def siglip_embed(video, start, end):
    from . import search
    times, emb, meta = search.embeddings(video)
    times = np.asarray(times, float)
    keep = np.ones(len(times), bool)
    if start is not None:
        keep &= times >= start
    if end is not None:
        keep &= times <= end
    pe, pt = _side('siglip_embeddings.npy'), _side('siglip_times.npy')
    np.save(pe, np.asarray(emb, np.float32)[keep])
    np.save(pt, times[keep])
    return dict(command='siglip-embed', model='SigLIP 2 (google/siglip2-so400m-patch14-384)', n_frames=int(keep.sum()),
                dim=int(np.asarray(emb).shape[1]), embeddings_npy=pe, times_npy=pt,
                note='Unit-length image embeddings, one row per time in times_npy; cosine similarity = dot product.')


def _pts_boxes(info, points, boxes):
    P = []
    for s in points:
        parts = s.split(',')
        P.append((float(parts[0]), float(parts[1]), ','.join(parts[2:]) or None))
    B = [media.parse_box(b, info) for b in boxes]
    return P, B


def depth_anything(video, at, points, boxes):
    from .measure import disparity
    info = media.probe(video)
    img = media.frame_at(video, at, info=info)
    d = disparity(img)
    if d is None:
        raise SystemExit('Depth Anything is not available here')
    path = _side(f'depth_anything_{at:.2f}.npy')
    np.save(path, d.astype(np.float32))
    P, B = _pts_boxes(info, points, boxes)
    h, w = d.shape
    at_pts = [dict(x=x, y=y, label=l, value=_r(d[min(h - 1, int(y)), min(w - 1, int(x))], 4)) for x, y, l in P]
    at_box = [dict(box=[x0, y0, x1, y1], label=l, median=_r(np.median(d[int(y0):int(y1) + 1, int(x0):int(x1) + 1]), 4))
              for x0, y0, x1, y1, l in B]
    return dict(command='depth-anything', model='Depth Anything', at=at, shape=[h, w],
                map_range=[_r(np.percentile(d, 1), 4), _r(np.percentile(d, 99), 4)], points=at_pts, boxes=at_box,
                map_npy=path, note='Relative inverse depth: larger = nearer; no units, comparable within this frame only.')


def moge(video, at, points, boxes):
    from .metric import point_map
    info = media.probe(video)
    img = media.frame_at(video, at, info=info)
    r = point_map(img)
    if r is None:
        raise SystemExit('MoGe is not available here')
    pts, valid = r
    pm, vm_ = _side(f'moge_points_{at:.2f}.npy'), _side(f'moge_valid_{at:.2f}.npy')
    np.save(pm, pts.astype(np.float32))
    np.save(vm_, valid)
    P, B = _pts_boxes(info, points, boxes)
    h, w = valid.shape
    def xyz(x, y):
        x, y = min(w - 1, int(x)), min(h - 1, int(y))
        return [_r(v) for v in pts[y, x]] if valid[y, x] else None
    at_pts = [dict(x=x, y=y, label=l, xyz_m=xyz(x, y)) for x, y, l in P]
    at_box = []
    for x0, y0, x1, y1, l in B:
        sub, ok = pts[int(y0):int(y1) + 1, int(x0):int(x1) + 1], valid[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
        at_box.append(dict(box=[x0, y0, x1, y1], label=l,
                           median_xyz_m=[_r(v) for v in np.median(sub[ok], axis=0)] if ok.any() else None))
    return dict(command='moge', model='MoGe-3 (Ruicheng/moge-3-vitl)', at=at, shape=[h, w], points=at_pts,
                boxes=at_box, points_npy=pm, valid_npy=vm_,
                note='Metres in camera space (x right, y down, z forward), roughly 10-20% off.')


def _pose17(img, boxes):
    """[{joint: (x, y, score)}] per box, all 17 COCO joints (the same model and call as spatial._pose, which keeps 5
    of them), or None if the pose model is unavailable."""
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
        people.append({n: (float(kp[i][0]), float(kp[i][1]), float(sc[i])) for i, n in enumerate(COCO17) if i < len(kp)})
    return people


def vitpose(video, at, boxes):
    info = media.probe(video)
    img = media.frame_at(video, at, info=info)
    B = [media.parse_box(b, info) for b in boxes]
    # 2026-12-06 (the user): the same 5 joints as the text arm (spatial._pose: nose, eyes, wrists), so the flat-tools
    # arm is identical across models (its HELP says 17: known text-arm bug, noted for the paper). _pose17 is unused.
    from .spatial import _pose
    people = _pose(img, [b[:4] for b in B])
    if people is None:
        raise SystemExit('ViTPose is not available here')
    return dict(command='vitpose', model='ViTPose (usyd-community/vitpose-base-simple)', at=at,
                people=[dict(box=list(b[:4]), label=b[4], keypoints={k: [_r(x, 1), _r(y, 1), _r(s)] for k, (x, y, s) in p.items()})
                        for b, p in zip(B, people)],
                note='Keypoints as [x, y, confidence] in source pixels.')


def text_detect(video, at, min_score):
    from .read import text_boxes
    img = media.frame_at(video, at)
    return dict(command='text-detect', model='PP-OCRv5 detector', at=at,
                boxes=[[_r(v, 1) for v in b] for b in text_boxes(img, min_score=min_score)])


def ocr(video, at, boxes):
    from .read import recognise
    info = media.probe(video)
    img = media.frame_at(video, at, info=info)
    out = []
    for b in boxes:
        x0, y0, x1, y1, l = media.parse_box(b, info)
        out.append(dict(box=[x0, y0, x1, y1], label=l, text=recognise(img.crop((int(x0), int(y0), int(x1) + 1, int(y1) + 1)))))
    return dict(command='ocr', model='GLM-OCR', at=at, readings=out)


def whisper(video, start, end):
    from . import index
    idx, _ = index.build(video)
    lines = [l for s in idx['segments'] for l in s['lines']
             if (start is None or l['end'] >= start) and (end is None or l['start'] <= end)]
    return dict(command='whisper', model=idx.get('transcript'), n_lines=len(lines), lines=lines)


def _grey(video, start, end, fps, roi, info):
    box = None
    if roi:
        x0, y0, x1, y1, _ = media.parse_box(roi, info)
        box = (int(x0), int(y0), int(x1), int(y1))
    for t, arr in media.frames_at_rate(video, start, end, fps, gray=True, info=info):
        yield t, (arr[box[1]:box[3], box[0]:box[2]] if box else arr)


def flow(video, start, end, fps, roi):
    import cv2
    info = media.probe(video)
    fps = fps or 5.0
    prev, rows = None, []
    for t, cur in _grey(video, start, end, fps, roi, info):
        if prev is not None:
            f = cv2.calcOpticalFlowFarneback(prev[1], cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.linalg.norm(f, axis=-1)
            rows.append(dict(t0=_r(prev[0], 2), t1=_r(t, 2), mean_dx=_r(f[..., 0].mean(), 2), mean_dy=_r(f[..., 1].mean(), 2),
                             mean_magnitude=_r(mag.mean(), 2), p95_magnitude=_r(np.percentile(mag, 95), 2)))
        prev = (t, cur)
    return dict(command='flow', method='Farneback dense optical flow', fps=fps, roi=roi, steps=rows)


def framediff(video, start, end, roi):
    from .timeline import _stream, WIDTH
    info = media.probe(video)
    box = (0, 0, info['width'], info['height'])
    if roi:
        x0, y0, x1, y1, _ = media.parse_box(roi, info)
        box = (int(x0), int(y0), int(x1), int(y1))
    vals, shifts, _ = _stream(video, start, end - start, box)
    fps = info['fps']
    path = _side('framediff.json')
    with open(path, 'w') as f:
        json.dump(dict(fps=fps, start=start, values=[float(v) for v in vals]), f)
    show = [dict(t=_r(start + i / fps, 3), diff=_r(v, 2)) for i, v in enumerate(vals)]
    if len(show) > 300:
        show = show[::max(1, len(show) // 300)]
    return dict(command='framediff', method='mean |grey difference| per frame after phase-correlation alignment',
                frames=len(vals), values=show, full_values_json=path)


def shift(video, start, end, fps, roi):
    from .timeline import _change
    info = media.probe(video)
    fps = fps or 5.0
    prev, rows = None, []
    for t, cur in _grey(video, start, end, fps, roi, info):
        c = cur.astype(np.float32)
        if prev is not None:
            change, (dy, dx) = _change(prev[1], c)
            rows.append(dict(t0=_r(prev[0], 2), t1=_r(t, 2), dx_px=dx, dy_px=dy, residual_change=_r(change, 2)))
        prev = (t, c)
    return dict(command='camera-shift', method='phase correlation between consecutive frames (source-pixel scale of the '
                'sampled frames, full resolution)', fps=fps, roi=roi, steps=rows)


def main(argv):
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print(__doc__)
        return 0
    cmd = argv[0]
    if cmd in LOOKING:
        if '-h' in argv or '--help' in argv:
            print(__doc__)
            return 0
        if cmd == 'zoom' and '--follow' in argv:
            raise SystemExit('zoom takes --box only')
        if cmd == 'frames' and '--guided' in argv:
            raise SystemExit('frames has no --guided; use siglip to find where to look')
        argv = [LOOKING[cmd]] + argv[1:]
        import contextlib
        import io
        from . import cli
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(argv)
        # the shared looking commands name vt tools in their notes; in this arm the agent only has vm
        sys.stdout.write(buf.getvalue().replace('vt frames', 'frames').replace('vt timeline', 'framediff')
                         .replace('vt zoom', 'zoom').replace('vt sweep', 'sweep'))
        return code
    p = argparse.ArgumentParser(prog=cmd, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('video')
    # the overlay renderer needs the flat command's name and video (cli.main set cmd='vm')
    media.CONTEXT = dict(cmd=cmd, video=argv[1] if len(argv) > 1 else None, argv=list(argv))
    from . import observe
    global SIDE
    SIDE = None
    if observe.OVERLAY and cmd in SIDECARS:
        import tempfile
        base = os.environ.get('VT_FLAT_PRIVATE') or None
        if base:
            os.makedirs(base, exist_ok=True)
        SIDE = tempfile.mkdtemp(prefix=f'{cmd}_', dir=base)
    try:
        return _run(cmd, argv, p)
    except BaseException:                 # failed: nothing will be drawn, so the sidecars go now (on success the
        if SIDE:                          # overlay renderer deletes them after drawing)
            import shutil
            shutil.rmtree(SIDE, ignore_errors=True)
            SIDE = None
        raise


def _run(cmd, argv, p):
    emit = media.emit
    if cmd == 'sam3':
        p.add_argument('text'); p.add_argument('--at', type=float, required=True)
        p.add_argument('--threshold', type=float, default=0.4); p.add_argument('--top', type=int, default=20)
        a = p.parse_args(argv[1:]); emit(sam3(a.video, a.text, a.at, a.threshold, a.top))
    elif cmd == 'sam3-video':
        p.add_argument('text'); p.add_argument('--start', type=float, required=True); p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float); p.add_argument('--threshold', type=float, default=0.4); p.add_argument('--top', type=int, default=20)
        a = p.parse_args(argv[1:]); emit(sam3_video(a.video, a.text, a.start, a.end, a.fps, a.threshold, a.top))
    elif cmd == 'siglip':
        p.add_argument('text', nargs='+'); p.add_argument('--start', type=float); p.add_argument('--end', type=float)
        a = p.parse_args(argv[1:]); emit(siglip(a.video, a.text, a.start, a.end))
    elif cmd == 'siglip-embed':
        p.add_argument('--start', type=float); p.add_argument('--end', type=float)
        a = p.parse_args(argv[1:]); emit(siglip_embed(a.video, a.start, a.end))
    elif cmd in ('depth-anything', 'moge'):
        p.add_argument('--at', type=float, required=True); p.add_argument('--point', action='append', default=[])
        p.add_argument('--box', action='append', default=[])
        a = p.parse_args(argv[1:])
        emit((depth_anything if cmd == 'depth-anything' else moge)(a.video, a.at, a.point, a.box))
    elif cmd == 'vitpose':
        p.add_argument('--at', type=float, required=True); p.add_argument('--box', action='append', required=True)
        a = p.parse_args(argv[1:]); emit(vitpose(a.video, a.at, a.box))
    elif cmd == 'text-detect':
        p.add_argument('--at', type=float, required=True); p.add_argument('--min-score', type=float, default=0.5)
        a = p.parse_args(argv[1:]); emit(text_detect(a.video, a.at, a.min_score))
    elif cmd == 'ocr':
        p.add_argument('--at', type=float, required=True); p.add_argument('--box', action='append', required=True)
        a = p.parse_args(argv[1:]); emit(ocr(a.video, a.at, a.box))
    elif cmd == 'whisper':
        p.add_argument('--start', type=float); p.add_argument('--end', type=float)
        a = p.parse_args(argv[1:]); emit(whisper(a.video, a.start, a.end))
    elif cmd in ('flow', 'camera-shift'):
        p.add_argument('--start', type=float, required=True); p.add_argument('--end', type=float, required=True)
        p.add_argument('--fps', type=float); p.add_argument('--roi')
        a = p.parse_args(argv[1:]); emit((flow if cmd == 'flow' else shift)(a.video, a.start, a.end, a.fps, a.roi))
    elif cmd == 'framediff':
        p.add_argument('--start', type=float, required=True); p.add_argument('--end', type=float, required=True)
        p.add_argument('--roi')
        a = p.parse_args(argv[1:]); emit(framediff(a.video, a.start, a.end, a.roi))
    else:
        print(f'Unknown command {cmd!r}.\n' + __doc__)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
