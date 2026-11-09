#!/usr/bin/env bash
# End-to-end check of every vt command on a synthetic 30 s video (run on the inference machine, not on Della's login
# node). Optional: VIDEO=/path/to/real_clip.mp4 adds the same checks on a real clip.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vt="$here/bin/vt"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
cd "$work"
# Moving test pattern with a 2-frame white flash at 12 s and a hard cut to a different pattern at 20 s, plus a tone.
ffmpeg -hide_banner -loglevel error -f lavfi -i "testsrc2=size=640x360:rate=25:duration=20" \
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
done
# The synthetic flash at 12 s and the cut at 20 s should both be found.
"$vt" timeline synth.mp4 --start 0 --end 30 | check "
assert any(abs(s['seconds']-12.0)<0.3 for s in d['spikes']), d['spikes']
assert any(abs(c-20.0)<0.3 for c in d['cuts_seconds']), d['cuts_seconds']"
echo "ALL SMOKE CHECKS PASSED"
