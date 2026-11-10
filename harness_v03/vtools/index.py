#!/usr/bin/env python3
"""vt index: a searchable index of a long video (HAVEN-style, raw evidence only: no model summaries).

Built once per video and cached:
  - transcript: Whisper large-v3 (GPU when available, else small on CPU), timestamped lines;
  - shots: cut times from ffmpeg scene detection;
  - segments: ~60-120 s stretches snapped to shot boundaries, each with its transcript and a strip of thumbnails.

Commands (all print JSON):
  vt index build VIDEO                      build or reuse the cached index (minutes for a 2 h film)
  vt index search VIDEO "words or names"    segments ranked by transcript match (BM25), with times and quotes
  vt index scene VIDEO N                    one segment: its transcript lines, shot cuts and thumbnail strip path
  vt index transcript VIDEO START END       transcript lines between two times (seconds)
  vt index overview VIDEO                   every segment's time span and first lines (a table of contents)

The index only says WHERE to look and WHAT was said; confirm what happens by looking at the frames of that window.
Cache: $VT_CACHE (default ~/.cache/vtools/index), keyed by a hash of the file.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter

CACHE = os.environ.get('VT_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'vtools', 'index'))
WHISPER_MODEL = os.environ.get('VT_WHISPER_MODEL', 'large-v3')
WHISPER_CPU_MODEL = os.environ.get('VT_WHISPER_CPU_MODEL', 'small')
SEG_MIN, SEG_MAX = 60.0, 120.0


def file_key(path):
    st = os.stat(path)
    h = hashlib.sha256(str(st.st_size).encode())
    with open(path, 'rb') as f:
        h.update(f.read(1 << 20))
        if st.st_size > 2 << 20:
            f.seek(-(1 << 20), 2)
            h.update(f.read(1 << 20))
    return h.hexdigest()[:32]


def duration(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
                         capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def has_audio(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index',
                          '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip()
    return bool(out)


def transcribe(path):
    """Whisper on the GPU when available (VT_WHISPER_MODEL, default large-v3), else a small model on CPU.
    Offline machines: set HF_HUB_OFFLINE=1 with the model already in the Hugging Face cache."""
    import faster_whisper
    try:
        import ctranslate2
        gpu = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        gpu = False
    offline = os.environ.get('HF_HUB_OFFLINE') == '1'
    if gpu:
        model = faster_whisper.WhisperModel(WHISPER_MODEL, device='cuda', compute_type='float16', local_files_only=offline)
        name = f'{WHISPER_MODEL} (GPU)'
    else:
        model = faster_whisper.WhisperModel(WHISPER_CPU_MODEL, device='cpu', compute_type='int8',
                                            cpu_threads=int(os.environ.get('VT_CPU_THREADS', '8')),
                                            local_files_only=offline)
        name = f'{WHISPER_CPU_MODEL} (CPU)'
    # Decode the audio with ffmpeg (16 kHz mono float32) instead of faster-whisper's PyAV path, whose API changes
    # between PyAV releases (PyAV 19 dropped an argument faster-whisper 1.2 passes).
    import numpy as np
    raw = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-i', path, '-vn', '-ac', '1', '-ar', '16000',
                          '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, np.float32)
    if audio.size == 0:
        return [], dict(model=name, language=None, language_probability=0.0, note='no decodable audio')
    segs, info = model.transcribe(audio, beam_size=1, vad_filter=True, condition_on_previous_text=False)
    lines = [dict(start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip()) for s in segs if s.text.strip()]
    return lines, dict(model=name, language=info.language, language_probability=round(info.language_probability, 2))


def shots(path):
    """Cut times via ffmpeg scene scores on a small, 4 fps decode."""
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-nostats', '-i', path, '-an', '-vf',
           "fps=4,scale=160:-2,select='gt(scene,0.35)',showinfo", '-f', 'null', '-']
    err = subprocess.run(cmd, capture_output=True, text=True).stderr
    return sorted({round(float(m), 2) for m in re.findall(r'pts_time:([0-9.]+)', err)})


def segments(dur, cuts):
    bounds, start = [], 0.0
    cuts = [c for c in cuts if 0 < c < dur]
    i = 0
    while start < dur - 1:
        target = start + SEG_MIN
        cand = [c for c in cuts if target <= c <= start + SEG_MAX]
        end = cand[0] if cand else min(dur, start + SEG_MAX)
        if dur - end < SEG_MIN / 2:
            end = dur
        bounds.append((round(start, 2), round(end, 2)))
        start = end
        i += 1
    return bounds


def strip(path, start, end, out, n=6):
    times = [start + (end - start) * (k + 0.5) / n for k in range(n)]
    filters = ';'.join(f'[{k}:v]scale=320:-2,drawtext=text=\'{t:.0f}s\':x=4:y=4:fontsize=18:fontcolor=yellow:'
                       f'box=1:boxcolor=black@0.6[v{k}]' for k, t in enumerate(times))
    inputs = []
    for t in times:
        inputs += ['-ss', f'{t:.2f}', '-i', path]
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y'] + inputs + [
        '-filter_complex', filters + ';' + ''.join(f'[v{k}]' for k in range(n)) + f'hstack=inputs={n}[o]',
        '-map', '[o]', '-frames:v', '1', out]
    subprocess.run(cmd, check=False)
    return out if os.path.exists(out) else None


def build(path):
    key = file_key(path)
    d = os.path.join(CACHE, key)
    meta = os.path.join(d, 'index.json')
    if os.path.exists(meta):
        return json.load(open(meta)), d
    os.makedirs(d, exist_ok=True)
    dur = duration(path)
    lines, tinfo = transcribe(path) if has_audio(path) else ([], dict(model='none (no audio stream)'))
    cuts = shots(path)
    segs = []
    for k, (s, e) in enumerate(segments(dur, cuts)):
        segs.append(dict(n=k, start=s, end=e, shots=[c for c in cuts if s <= c < e],
                         lines=[l for l in lines if s <= l['start'] < e],
                         thumbnails=strip(path, s, e, os.path.join(d, f'seg{k:04d}.jpg'))))
    index = dict(video=os.path.abspath(path), key=key, duration_s=round(dur, 2), transcript=tinfo,
                 n_lines=len(lines), n_shots=len(cuts), segments=segs)
    json.dump(index, open(meta + '.tmp', 'w'))
    os.replace(meta + '.tmp', meta)
    return index, d


TOKEN = re.compile(r"[a-z0-9']+")
STOP = set('a an the and or of to in on at is are was were be been it its this that these those i you he she we they '
           'me him her us them my your his our their what which who whom when where why how do does did not no yes '
           'with for from by as but so if then than there here up down out over about into just can could would '
           'should will shall may might must have has had s t'.split())


def tokens(text):
    return [w for w in TOKEN.findall(text.lower()) if w not in STOP]


def search(index, query, top=8):
    segs = index['segments']
    docs = [tokens(' '.join(l['text'] for l in s['lines'])) for s in segs]
    N = len(docs)
    avg = sum(len(x) for x in docs) / max(N, 1) or 1.0
    df = Counter(w for x in docs for w in set(x))
    q = tokens(query)
    scores = []
    for x in docs:
        tf = Counter(x)
        sc = 0.0
        for w in q:
            if tf[w]:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                sc += idf * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * len(x) / avg))
        scores.append(sc)
    # Neighbouring segments share a scene: add a little of each neighbour's score.
    smooth = [scores[i] + 0.3 * ((scores[i - 1] if i else 0) + (scores[i + 1] if i + 1 < N else 0)) for i in range(N)]
    order = sorted(range(N), key=lambda i: -smooth[i])[:top]
    out = []
    for i in order:
        if smooth[i] <= 0:
            break
        s = segs[i]
        hits = [l for l in s['lines'] if set(tokens(l['text'])) & set(q)][:4]
        out.append(dict(segment=i, start=s['start'], end=s['end'], score=round(smooth[i], 2),
                        matching_lines=[f"[{l['start']:.0f}s] {l['text']}" for l in hits],
                        thumbnails=s['thumbnails']))
    return dict(query=query, query_terms=q, results=out,
                note='Ranked by words in the transcript only. Open the best segments (scene N) and look at the frames '
                     'before relying on a match; visual-only events have no transcript and need frame search.')


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    if len(argv) < 3 or argv[1] not in ('build', 'search', 'scene', 'transcript', 'overview'):
        print(__doc__)
        sys.exit(2)
    cmd, video = argv[1], argv[2]
    if not os.path.isfile(video):
        sys.exit(f'No such video: {video}')
    index, d = build(video)
    if cmd == 'build':
        res = dict(cache=d, duration_s=index['duration_s'], transcript=index['transcript'],
                   lines=index['n_lines'], shots=index['n_shots'], segments=len(index['segments']))
    elif cmd == 'search':
        res = search(index, ' '.join(argv[3:]))
    elif cmd == 'scene':
        n = int(argv[3])
        s = index['segments'][n]
        res = dict(segment=n, start=s['start'], end=s['end'], shot_cuts=s['shots'],
                   transcript=[f"[{l['start']:.1f}s] {l['text']}" for l in s['lines']], thumbnails=s['thumbnails'],
                   previous=n - 1 if n else None, next=n + 1 if n + 1 < len(index['segments']) else None)
    elif cmd == 'transcript':
        a, b = float(argv[3]), float(argv[4])
        res = dict(start=a, end=b, lines=[f"[{l['start']:.1f}s] {l['text']}" for s in index['segments']
                                          for l in s['lines'] if a <= l['start'] < b])
    else:
        res = dict(duration_s=index['duration_s'], segments=[
            dict(n=s['n'], start=s['start'], end=s['end'],
                 first_lines=[l['text'] for l in s['lines'][:2]]) for s in index['segments']])
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
