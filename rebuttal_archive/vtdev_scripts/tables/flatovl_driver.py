"""CPU test of the flat-tools overlay arm: every flat command through vtools.server.submit(..., sealed=True), the same
path a sealed client request takes (model commands in-process + to_overlay; others in the _execute_cpu subprocess).
  CUDA_VISIBLE_DEVICES= VT_OBSERVATION=overlay VT_SERVER_PROCESS=1 VT_IN_SERVER=1 PYTHONPATH=<harness> python driver.py [names]
"""
import json
import os
import re
import sys
import time

WS = '/tmp/claude-1000/flatovl_test/ws'
OUT = '/tmp/claude-1000/flatovl_test/results'
os.makedirs(OUT, exist_ok=True)
from vtools import server  # noqa: E402

server.ROOT = os.path.realpath('/tmp/claude-1000/flatovl_test')
PB = '157,0,548,334'          # person box in book.mp4 (from the text-arm GPU test)
TB = '108,174,475,261'        # text box at 5 s in book.mp4 (same)
CMDS = [
    ('info', ['video-info', 'book.mp4']),
    ('frames', ['frames', 'book.mp4', '--start', '0', '--end', '4', '--fps', '2']),
    ('sweep', ['sweep', 'book.mp4']),
    ('zoom', ['zoom', 'book.mp4', '--box', '200,100,500,300', '--start', '2', '--end', '4']),
    ('flow', ['flow', 'book.mp4', '--start', '0', '--end', '6']),
    ('framediff', ['framediff', 'book.mp4', '--start', '0', '--end', '6']),
    ('shift', ['camera-shift', 'book.mp4', '--start', '0', '--end', '6']),
    ('sam3', ['sam3', 'book.mp4', 'book', '--at', '5']),
    ('sam3person', ['sam3', 'book.mp4', 'person', '--at', '2']),
    ('sam3video', ['sam3-video', 'book.mp4', 'person', '--start', '0', '--end', '6', '--fps', '1']),
    ('siglip', ['siglip', 'book.mp4', 'a person turning a page', 'a closed book']),
    ('siglipembed', ['siglip-embed', 'book.mp4']),
    ('depth', ['depth-anything', 'book.mp4', '--at', '5', '--point', '300,300,a', '--box', '100,100,400,330,b']),
    ('moge', ['moge', 'book.mp4', '--at', '5', '--point', '300,300,a', '--box', '100,100,400,330,b']),
    ('vitpose', ['vitpose', 'book.mp4', '--at', '2', '--box', PB]),
    ('textdetect', ['text-detect', 'book.mp4', '--at', '5']),
    ('ocr', ['ocr', 'book.mp4', '--at', '5', '--box', TB]),
    ('whisper', ['whisper', 'speech.mp4', '--start', '0', '--end', '30']),
]
only = set(sys.argv[1:])
for name, argv in CMDS:
    if only and name not in only:
        continue
    t0 = time.time()
    r = server.submit(['vm'] + argv, WS, os.path.join(WS, 'vt_out'), wait=36000, sealed=True)
    dt = time.time() - t0
    with open(os.path.join(OUT, f'{name}.out.json'), 'w') as f:
        f.write(r.get('stdout', ''))
    with open(os.path.join(OUT, f'{name}.err.txt'), 'w') as f:
        f.write(r.get('stderr', ''))
    try:
        obj = json.loads(r.get('stdout') or 'null')
    except ValueError:
        obj = None
    imgs = (obj or {}).get('images', []) if isinstance(obj, dict) else []
    print(f'=== {name} code={r.get("code")} {dt:.0f}s images={len(imgs)}', flush=True)
    print((r.get('stdout') or '')[:1500], flush=True)
    err = [l for l in (r.get('stderr') or '').splitlines() if 'overlay' in l or 'Error' in l or 'Traceback' in l]
    if err:
        print('STDERR:', '\n'.join(err[-6:]), flush=True)
side = [os.path.join(dp, f) for dp, _, fs in os.walk(WS + '/vt_out') for f in fs
        if re.search(r'\.(npy|npz|json)$|_mask_', f)]
print('numeric sidecars left in vt_out:', side, flush=True)
print('private dir left:', os.listdir('/tmp/claude-1000/flatovl_test/private'), flush=True)
print('DONE', flush=True)
