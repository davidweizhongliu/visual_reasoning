#!/usr/bin/env bash
# End-to-end check of every vt command on a synthetic 30 s video (run on the inference machine, not on Della's login
# node). Optional: VIDEO=/path/to/real_clip.mp4 adds the same checks on a real clip.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vt="$here/bin/vt"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
cd "$work"
# Moving test pattern with a 2-frame white flash at 12 s and a hard cut to a different pattern at 20 s, plus a tone.
ffmpeg -nostdin -hide_banner -loglevel error -f lavfi -i "testsrc2=size=640x360:rate=25:duration=20" \
  -f lavfi -i "smptebars=size=640x360:rate=25:duration=10" -f lavfi -i "sine=frequency=440:duration=30" \
  -filter_complex "[0:v]geq=lum='if(between(N,300,301),255,lum(X,Y))':cb='cb(X,Y)':cr='cr(X,Y)'[a];[a][1:v]concat=n=2:v=1[v]" \
  -map "[v]" -map 2:a -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac synth.mp4
check() { python3 -c "import json,sys; d=json.load(sys.stdin); $1" ; }
run() { echo "== vt $*"; "$vt" "$@" > out.json; }
for V in synth.mp4 ${VIDEO:-}; do
  run info "$V";                                         check "assert d['width']>0 and d['duration']>0" < out.json
  run frames "$V" --start 2 --end 8 --n 12;              check "import os; assert d['frames']>=10 and all(os.path.exists(p) for p in d['images'])" < out.json
  run frames "$V" --start 2 --end 4 --fps 5 --roi 0,0,320,180; check "assert d['crop']==[0,0,320,180]" < out.json
  run sweep "$V" --every 2;                              check "import os; assert d['tiles']>=10 and os.path.exists(d['images'][0])" < out.json
  run zoom "$V" --box 100,100,300,250,centre --start 5 --end 7; check "assert d['frames']>=5" < out.json
  run timeline "$V" --start 0 --end 30;                  check "print('  spikes', [s['seconds'] for s in d['spikes']], 'cuts', d['cuts_seconds'])" < out.json
  run measure "$V" --at 5 --line 10,10,110,10,a --line 10,50,60,50,b; check "assert abs(d['ratio_first_to_second']-2.0)<0.01" < out.json
  "$here/.venv/bin/python" -c "import transformers" 2>/dev/null && { run depth "$V" --at 5 --box 0,0,100,100,tl --point 320,180,c; check "assert len(d['items'])==2" < out.json; }
  "$here/.venv/bin/python" -c "import faster_whisper" 2>/dev/null && { run index build "$V"; check "print('  index', d)" < out.json; run index overview "$V"; check "assert d['segments']" < out.json; }
  if "$here/.venv/bin/python" -c "import torchvision, transformers" 2>/dev/null; then
    run find "$V" "a white screen" --top 3;              check "import os; assert d['results'][0]['hits'] and os.path.exists(d['curve'])" < out.json
    run frames "$V" --start 0 --end 30 --guided "a white screen" --n 12; check "assert len(d['times'])==12" < out.json
    run objects "$V" "circle" --at 5;                    check "print('  objects --at', len(d['instances']), 'instances')" < out.json
    run objects "$V" "circle" --start 4 --end 7 --fps 2; check "print('  objects track', len(d['tracks']), 'tracks')" < out.json
  fi
done
# The flash at 12 s should rank among the best "white screen" matches.
[[ -f "$here/.venv/bin/python" ]] && "$here/.venv/bin/python" -c "import torchvision" 2>/dev/null && "$vt" find synth.mp4 "a plain white screen" --top 3 | check "
assert any(abs(h['seconds']-12.0)<1.0 for h in d['results'][0]['hits']), d['results'][0]['hits']"
# A static red bar under a 100 px/s pan: tracked motion with the pan removed should be near zero.
"$here/.venv/bin/python" -c "
import numpy as np; from PIL import Image, ImageDraw
a=(np.random.default_rng(0).random((60,200,3))*255).astype(np.uint8); im=Image.fromarray(a).resize((1600,480),Image.NEAREST)
ImageDraw.Draw(im).rectangle([600,220,800,260],fill=(230,20,20)); im.save('bg.png')"
ffmpeg -nostdin -hide_banner -loglevel error -loop 1 -i bg.png -t 4 -r 25 -vf "crop=640:480:'200+t*100':0,format=yuv420p" pan.mp4
"$here/.venv/bin/python" -c "import torchvision" 2>/dev/null && "$vt" objects pan.mp4 "red bar" --start 0 --end 3 --fps 4 | check "
t=d['tracks'][0]; assert abs(t['moved_in_image_px'][0])>150 and abs(t['moved_in_scene_px'][0])<40, t"
# vt camera: the same pan is a rightward turn of about 37 deg (100 px/s for 4 s on a 640 px, 60 deg view).
echo "== vt camera pan.mp4"
"$vt" camera pan.mp4 | check "
assert any('pans right' in l for l in d['camera_motion']), d['camera_motion']
assert 'consistent' in (d['confidence'] or ''), d['confidence']"
# vt read: a countdown from 20 drawn on screen should be read and fit counting one per second.
font=$(fc-match -f '%{file}' 'DejaVu Sans:bold' 2>/dev/null || echo /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf)
ffmpeg -nostdin -hide_banner -loglevel error -f lavfi -i "color=c=black:s=640x360:r=25:d=8" \
  -vf "drawtext=fontfile=$font:text='%{eif\:20-t\:d}':fontsize=140:fontcolor=yellow:x=220:y=110" -pix_fmt yuv420p count.mp4
if "$here/.venv/bin/python" -c "import rapidocr, transformers" 2>/dev/null; then
  echo "== vt read count.mp4"
  "$vt" read count.mp4 --start 0 --end 8 --roi 180,80,460,280 | check "
r=d['regions'][0]; print('  ', r['per_second_reading_when_it_changes'][:4], r['counting_check'])
assert any('\"19\"' in c for c in r['per_second_reading_when_it_changes']), r   # 20 - t rounded down shows 19 during 0-1 s
assert r['counting_check'] == ['the per-second readings fit counting'], r['counting_check']"
fi
# The synthetic flash at 12 s and the cut at 20 s should both be found.
"$vt" timeline synth.mp4 --start 0 --end 30 | check "
assert any(abs(s['seconds']-12.0)<0.3 for s in d['spikes']), d['spikes']
assert any(abs(c-20.0)<0.3 for c in d['cuts_seconds']), d['cuts_seconds']"
echo "ALL SMOKE CHECKS PASSED"
