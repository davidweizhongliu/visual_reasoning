"""DPVO backend for route_map (runs in the dpvo conda env; princeton-vl/DPVO, MIT).

Reads VIDEO from START to END at FPS (ffmpeg), runs DPVO (pretrained dpvo.pth) and prints JSON:
  {"times": [...], "poses": [[tx, ty, tz, qx, qy, qz, qw], ...]}   camera-to-world, first camera at the origin
Intrinsics are approximate: horizontal field of view HFOV degrees, principal point at the image centre.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import torch

DPVO_ROOT = os.environ.get('DPVO_ROOT', '/scratch/gpfs/KARTHIKN/dl3533/third_party/DPVO')
sys.path.insert(0, DPVO_ROOT)
from dpvo.config import cfg      # noqa: E402
from dpvo.dpvo import DPVO       # noqa: E402


def main():
    video, start, end, fps, hfov = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                       'stream=width,height', '-of', 'json', video],
                                      capture_output=True, text=True, check=True).stdout)['streams'][0]
    w0, h0 = int(probe['width']), int(probe['height'])
    W = 512 if w0 >= h0 else 384
    H = int(round(h0 * W / w0 / 16)) * 16
    W -= W % 16
    f = (W / 2) / math.tan(math.radians(hfov) / 2)
    intr = torch.tensor([f, f, W / 2, H / 2], dtype=torch.float32).cuda()
    cfg.merge_from_file(os.path.join(DPVO_ROOT, 'config/default.yaml'))
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-ss', f'{start:.3f}', '-to', f'{end:.3f}', '-i', video,
           '-vf', f'fps={fps},scale={W}:{H}', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    slam, times, k = None, [], 0
    n = W * H * 3
    with torch.no_grad():
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            img = torch.from_numpy(np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()).permute(2, 0, 1).cuda()
            if slam is None:
                slam = DPVO(cfg, os.path.join(DPVO_ROOT, 'dpvo.pth'), ht=H, wd=W, viz=False)
            slam(k, img, intr)
            times.append(start + k / fps)
            k += 1
        proc.wait()
        if slam is None or k < 10:
            raise SystemExit('Too few frames for DPVO')
        poses, tstamps = slam.terminate()
    poses = np.asarray(poses, dtype=float)
    idx = [int(round(t)) for t in np.asarray(tstamps).ravel()]
    print(json.dumps(dict(times=[times[i] for i in idx], poses=poses.tolist(), size=[W, H], focal=f)))


if __name__ == '__main__':
    main()
