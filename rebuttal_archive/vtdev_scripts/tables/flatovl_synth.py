"""Renderer tests with synthetic results of the right shape (vm.py's dict layout and sidecar files):
moge (MoGe-3 needs CUDA), sam3-video with 60 sampled frames (paging past 48 tiles), and the failure path."""
import json
import os
import sys
import tempfile

import numpy as np

WS = '/tmp/claude-1000/flatovl_test/ws'
PRIV = '/tmp/claude-1000/flatovl_test/private'
os.chdir(WS)
from vtools import media, observe  # noqa: E402

media.OUT_DIR = os.path.join(WS, 'vt_out')
assert observe.OVERLAY
H, W = 336, 596

# 1. moge: a floor-like depth ramp (near at the bottom) with a nearer block (the book), invalid top-left corner
side = tempfile.mkdtemp(prefix='moge_', dir=PRIV)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
z = 1.2 + 3.0 * (1 - yy / H)
z[260:, 40:560] = 0.6
pts = np.stack([(xx - W / 2) * z / 500, (yy - H / 2) * z / 500, z], -1).astype(np.float32)
valid = np.ones((H, W), bool)
valid[:40, :80] = False
pm, vm_ = os.path.join(side, 'moge_points_5.00.npy'), os.path.join(side, 'moge_valid_5.00.npy')
np.save(pm, pts)
np.save(vm_, valid)
res = dict(command='moge', model='MoGe-3 (Ruicheng/moge-3-vitl)', at=5.0, shape=[H, W],
           points=[dict(x=300.0, y=300.0, label='a', xyz_m=[0.01, 0.1, 0.6])],
           boxes=[dict(box=[100.0, 100.0, 400.0, 330.0], label='b', median_xyz_m=[0.0, 0.2, 1.9])],
           points_npy=pm, valid_npy=vm_, note='Metres in camera space (x right, y down, z forward), roughly 10-20% off.')
out = observe.to_overlay(res, dict(cmd='moge', video='book.mp4'))
print('=== moge (synthetic point map)\n' + json.dumps(out, indent=1))
print('moge sidecars exist after:', os.path.exists(pm), os.path.exists(vm_))

# 2. sam3-video paging: 60 sampled frames (0-12 s at 5/s), one synthetic detection on every 10th frame
side = tempfile.mkdtemp(prefix='sam3-video_', dir=PRIV)
frames, masks = [], {}
for k in range(60):
    dets = []
    if k % 10 == 0:
        m = np.zeros((H, W), bool)
        m[150:300, 200:400] = True
        masks[f'f{k}_d0'] = m
        dets.append(dict(mask_key=f'f{k}_d0', box=[200.0, 150.0, 399.0, 299.0], mask_area_px=int(m.sum()),
                         centroid=[299.5, 224.5]))
    frames.append(dict(t=round(k / 5, 2), detections=dets))
npz = os.path.join(side, 'sam3_video_masks_0.0_12.0.npz')
np.savez_compressed(npz, **masks)
res = dict(command='sam3-video', model='SAM3', text='book', start=0.0, end=12.0, fps=5.0, frames=frames, masks_npz=npz,
           note='...')
out = observe.to_overlay(res, dict(cmd='sam3-video', video='book.mp4'))
print('=== sam3-video (60 frames, synthetic detections)\n' + json.dumps(out, indent=1))
print('npz exists after:', os.path.exists(npz))

# 3. failure path: the depth map file is missing -> stderr line, stripped result, no crash
res = dict(command='depth-anything', model='Depth Anything', at=5.0, shape=[H, W], map_range=[0.1, 9.9],
           points=[dict(x=1.0, y=2.0, label=None, value=3.21)], boxes=[], map_npy=os.path.join(PRIV, 'missing.npy'),
           note='Relative inverse depth')
out = observe.to_overlay(res, dict(cmd='depth-anything', video='book.mp4'))
print('=== depth-anything with a missing map (failure path)\n' + json.dumps(out, indent=1))
print('private dir left:', os.listdir(PRIV))
