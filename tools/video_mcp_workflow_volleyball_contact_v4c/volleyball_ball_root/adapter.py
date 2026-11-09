"""Volleyball ball detector: WASB-SBDT ResTrackNetV2 volleyball checkpoint (nttcom/WASB-SBDT, MIT).

Runs the repository's model (src/models/resunet2d.py ChangsTrackNet with src/configs/model/restracknetv2.yaml and
restracknetv2_volleyball_best.pth.tar, loaded strictly) over a video with SLIDING windows of 3 consecutive frames
(stride 1, so an interior frame is seen by up to 3 windows). Preprocessing follows the repository's data loader
(dataset_loader.get_transform: affine around the frame centre with scale max(h, w) to 512x288, RGB in [0, 1],
ImageNet-normalised). Each output heatmap is passed through a sigmoid, thresholded at the repository detector's
score_threshold (src/configs/detector/tracknetv2.yaml), and split into connected components; a component's point is
its heatmap-weighted centroid and its mass the summed heatmap (the repository's use_hm_weight scoring), mapped back
to source pixels. Blobs from all windows covering a frame are pooled (duplicates within 2 px merged, the larger mass
kept); the repository OnlineTracker (max_disp from src/configs/tracker/online.yaml) picks one per frame.

Output predictions.json: {schema_version, output_description, records: [{frame_index, ball: {x, y, mass, area} |
null, blobs: [up to 4 pooled blobs by mass]}]}.
"""
import argparse
import importlib.util
import json
import os
import os.path as osp
import time

import numpy as np

CKPT = 'restracknetv2_volleyball_best.pth.tar'


def log(msg):
    print('[vball] ' + str(msg), flush=True)


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--repo', required=True, help='WASB-SBDT checkout holding src/ and the volleyball checkpoint')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=8, dest='batch_size')
    args = ap.parse_args()
    import cv2
    import torch
    import yaml
    t0 = time.time()
    torch.set_num_threads(max(1, args.threads))
    out_path = args.output if args.output.endswith('.json') else osp.join(args.output, 'predictions.json')
    os.makedirs(osp.dirname(osp.abspath(out_path)), exist_ok=True)
    src = osp.join(args.repo, 'src')
    with open(osp.join(src, 'configs/model/restracknetv2.yaml')) as f:
        cfg = yaml.safe_load(f)
    with open(osp.join(src, 'configs/detector/tracknetv2.yaml')) as f:
        threshold = float(yaml.safe_load(f)['postprocessor']['score_threshold'])
    with open(osp.join(src, 'configs/tracker/online.yaml')) as f:
        max_disp = float(yaml.safe_load(f).get('max_disp', 300))
    model_module = load_source('wasb_resunet', osp.join(src, 'models/resunet2d.py'))
    geometry = load_source('wasb_geometry', osp.join(src, 'utils/image.py'))
    online = load_source('wasb_online', osp.join(src, 'trackers/online.py'))
    frames_in, frames_out = int(cfg['frames_in']), int(cfg['frames_out'])
    model = model_module.ChangsTrackNet(frames_in * 3, frames_out, **{k: cfg[k] for k in (
        'mode', 'halve_channel', 'neck_channels', 'out_mid_channels', 'blocks', 'channels')})
    ckpt = torch.load(osp.join(args.repo, CKPT), map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    device = torch.device(args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu')
    model.to(device).eval()
    log(f'device={device} threshold={threshold} max_disp={max_disp}')

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError('cannot open video ' + args.video)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = (int(cfg['inp_width']), int(cfg['inp_height']))
    centre = np.array([w / 2.0, h / 2.0], dtype=np.float32)
    forward = geometry.get_affine_transform(centre, float(max(h, w)), 0, size)
    inverse = geometry.get_affine_transform(centre, float(max(h, w)), 0, size, inv=1)
    mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

    def prep(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        warped = cv2.warpAffine(rgb, forward, size, flags=cv2.INTER_LINEAR)
        return (warped.transpose(2, 0, 1).astype(np.float32) / 255.0 - mean) / std

    def blobs(hm):
        mask = (hm > threshold).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for k in range(1, count):
            ys, xs = np.nonzero(labels == k)
            weight = hm[ys, xs]
            cx, cy = float((xs * weight).sum() / weight.sum()), float((ys * weight).sum() / weight.sum())
            sx, sy = inverse @ np.array([cx, cy, 1.0])
            out.append(dict(x=round(float(sx), 2), y=round(float(sy), 2), mass=round(float(weight.sum()), 3),
                            area=int(stats[k, cv2.CC_STAT_AREA]), peak=round(float(weight.max()), 3)))
        return out

    pooled = {}
    batch, recent, n_frames, windows = [], [], 0, 0

    def flush():
        nonlocal windows
        if not batch:
            return
        x = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
        out = model(x)
        heat = (out[0] if isinstance(out, dict) else out).sigmoid().cpu().numpy()
        for (s, _), maps in zip(batch, heat):
            for j in range(frames_out):
                pooled.setdefault(s + j, []).extend(blobs(maps[j]))
        windows += len(batch)
        if windows % 200 < len(batch):
            log(f'windows {windows} elapsed {time.time() - t0:.1f}s')
        batch.clear()

    with torch.inference_mode():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            recent = (recent + [prep(frame)])[-frames_in:]
            n_frames += 1
            if len(recent) == frames_in:
                batch.append((n_frames - frames_in, np.concatenate(recent, 0)))
                if len(batch) >= args.batch_size:
                    flush()
        cap.release()
        if 0 < n_frames < frames_in:  # a clip shorter than one window: repeat its last frame
            batch.append((0, np.concatenate(recent + [recent[-1]] * (frames_in - len(recent)), 0)))
        flush()
    if not n_frames:
        raise RuntimeError('no readable frames')
    frames = range(n_frames)

    tracker = online.OnlineTracker({'tracker': {'max_disp': max_disp}})
    records, found = [], 0
    for i in frames:
        merged = []
        for c in sorted(pooled.get(i, []), key=lambda c: -c['mass']):
            if all(np.hypot(c['x'] - m['x'], c['y'] - m['y']) > 2.0 for m in merged):
                merged.append(c)
        res = tracker.update([dict(xy=np.array([c['x'], c['y']], np.float32), score=c['mass']) for c in merged])
        ball = None
        if res['visi'] and np.isfinite(res['x']):
            best = min(merged, key=lambda c: np.hypot(c['x'] - res['x'], c['y'] - res['y']))
            ball = dict(x=best['x'], y=best['y'], mass=best['mass'], area=best['area'])
            found += 1
        records.append(dict(frame_index=i, ball=ball, blobs=merged[:4]))
    desc = ('WASB-SBDT ResTrackNetV2 volleyball checkpoint, sliding 3-frame windows (stride 1), sigmoid heatmap '
            f'threshold {threshold}, connected-component heatmap-weighted centroids in source pixels ({w}x{h}), '
            f'repository OnlineTracker (max_disp {max_disp}) selection. ball=null: no blob above threshold or none '
            'within max_disp of the previous ball.')
    tmp = out_path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(dict(schema_version=1, output_description=desc, width=w, height=h,
                       heatmap_px=round(max(w, h) / size[0], 4), records=records), f)
    os.replace(tmp, out_path)
    log(f'done: frames={n_frames} with_ball={found} elapsed={time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
