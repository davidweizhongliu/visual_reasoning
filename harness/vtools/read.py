"""vt read: what text and numbers say over time (signs, scoreboards, counters, captions, labels).

Regions: with --what "<description>" (e.g. "countdown display", "street sign", "scoreboard") SAM3 finds that thing on
every sampled frame, so the region follows it as the camera moves; with --roi a fixed box is read; otherwise PP-OCRv5
(RapidOCR, Apache-2.0) finds every text region on the frame. Each region is enlarged and read by GLM-OCR (zai-org/GLM-OCR,
MIT). Glowing displays (LED digits) are read twice: as seen, and reduced to their brightest core, because the glow fills
the gaps between segments (a 3 then looks like a 9). The output is a reading timeline per region: what it says, when
the reading changes, and changes that do not fit counting. Readings are model output; the strips show the crops.
"""
import os
import re

import numpy as np
from PIL import Image

from . import media

GLM = os.environ.get('VT_OCR_MODEL', 'zai-org/GLM-OCR')
MAX_FRAMES = 120
MAX_REGIONS = 6


def _glm():
    import torch
    from transformers import AutoProcessor, GlmOcrForConditionalGeneration
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    return media.cached_model(('glm-ocr', GLM, dev), lambda: (
        AutoProcessor.from_pretrained(GLM),
        GlmOcrForConditionalGeneration.from_pretrained(
            GLM, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32).to(dev).eval(), dev))


def recognise(img):
    import torch
    proc, model, dev = _glm()
    msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': 'Text Recognition:'}]}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors='pt').to(dev)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=48, do_sample=False)
    text = proc.decode(out[0][inp['input_ids'].shape[1]:], skip_special_tokens=True)
    text = re.sub(r'```\w*|\$|\\mathrm|[{}]', ' ', text)            # markdown/LaTeX wrappers the model sometimes adds
    return ' '.join(text.split())[:80]


def _detector():
    def load():
        from rapidocr import ModelType, OCRVersion, RapidOCR
        return RapidOCR(params={'Det.ocr_version': OCRVersion.PPOCRV5, 'Rec.ocr_version': OCRVersion.PPOCRV5,
                                'Det.model_type': ModelType.SERVER, 'Rec.model_type': ModelType.SERVER,
                                'Global.log_level': 'error'})
    return media.cached_model(('ppocrv5',), load)


def text_boxes(img, min_score=0.5):
    r = _detector()(np.asarray(img))
    out = []
    for box, s in zip(r.boxes if r.boxes is not None else [], r.scores or []):
        if s >= min_score:
            b = np.asarray(box)
            out.append([float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 0].max()), float(b[:, 1].max())])
    return out


def _sam_boxes(img, text, threshold=0.35):
    import torch
    from transformers import Sam3Model, Sam3Processor
    from .objects import MODEL, _dev
    dev, dtype = _dev()
    proc, model = media.cached_model(('sam3', MODEL, dev), lambda: (
        Sam3Processor.from_pretrained(MODEL), Sam3Model.from_pretrained(MODEL, dtype=dtype).to(dev).eval()))
    inp = proc(images=img, text=text, return_tensors='pt').to(dev)
    inp = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in inp.items()}
    with torch.no_grad():
        out = model(**inp)
    r = proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=0.5,
                                                target_sizes=[img.size[::-1]])[0]
    return [[float(v) for v in b] for b in r['boxes'].float().cpu().numpy()]


def glow_core(crop):
    """Keep only the brightest, least saturated pixels (the lit segments' cores) as black on white."""
    a = np.asarray(crop.convert('RGB')).astype(np.float32)
    v = a.max(-1)
    sat = (v - a.min(-1)) / np.maximum(v, 1)
    score = v * (1.2 - sat)
    m = score >= np.percentile(score, 88)
    return Image.fromarray(np.where(m, 0, 255).astype(np.uint8)).convert('RGB')


def _is_display(crop):
    """Bright-on-dark with saturated glow (LED/LCD counters): worth reading the glow core too."""
    a = np.asarray(crop.convert('RGB')).astype(np.float32)
    v = a.max(-1)
    sat = (v - a.min(-1)) / np.maximum(v, 1)
    return float(np.percentile(v, 95)) > 200 and float(np.median(sat)) > 0.35


def _enlarge(img, box, height=160, pad=0.12):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    c = img.crop((int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h)),
                  int(min(img.width, x1 + pad * w)), int(min(img.height, y1 + pad * h))))
    s = max(1.0, height / max(1, c.height))
    return c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.LANCZOS)


def _merge(boxes):
    """Drop boxes mostly inside another (SAM3 returns nested boxes for one display)."""
    area = lambda b: max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    keep = []
    for b in sorted(boxes, key=area, reverse=True):
        inside = False
        for k in keep:
            ix = max(0.0, min(b[2], k[2]) - max(b[0], k[0])) * max(0.0, min(b[3], k[3]) - max(b[1], k[1]))
            if ix / area(b) > 0.6:
                inside = True
                break
        if not inside:
            keep.append(b)
    return keep


def _number(s):
    d = re.sub(r'\D', '', s or '')
    return int(d) if d and len(d) <= 6 else None


def read(video, start, end, what=None, roi=None, fps=None):
    info = media.probe(video)
    start, end = max(0.0, start), min(end, info['duration'])
    if end <= start:
        raise SystemExit('end must be after start')
    fps = fps or min(4.0, max(0.5, 80 / (end - start)))   # glowing digits need about 4 reads a second
    if (end - start) * fps > MAX_FRAMES:
        raise SystemExit(f'{int((end - start) * fps)} frames; at most {MAX_FRAMES} (narrow the window or lower --fps)')
    fixed = media.parse_box(roi, info)[:4] if roi else None
    tracks = []                    # {'id', 'last': box, 'obs': [(t, raw, core, crop, core_img)]}
    for t, arr in media.frames_at_rate(video, start, end, fps, info=info):
        img = Image.fromarray(arr)
        boxes = [list(fixed)] if fixed else _merge(_sam_boxes(img, what) if what else text_boxes(img))
        used = set()
        for b in boxes[:12]:
            cx, cy, size = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])
            dist = lambda tr: abs((tr['last'][0] + tr['last'][2]) / 2 - cx) + abs((tr['last'][1] + tr['last'][3]) / 2 - cy)
            near = sorted((tr for tr in tracks if tr['id'] not in used and dist(tr) < 1.2 * size + 30), key=dist)
            tr = near[0] if near else None
            if tr is None:
                if len(tracks) >= MAX_REGIONS * 2:
                    continue
                tr = dict(id=len(tracks) + 1, last=b, obs=[])
                tracks.append(tr)
            tr['last'] = b
            used.add(tr['id'])
            crop = _enlarge(img, b)
            raw = recognise(crop)
            core_img = glow_core(crop) if _is_display(crop) else None
            core = recognise(core_img) if core_img is not None else None
            tr['obs'].append((round(t, 2), raw, core, crop, core_img, [round(v) for v in b]))
    tracks = sorted((tr for tr in tracks if tr['obs']), key=lambda tr: -len(tr['obs']))[:MAX_REGIONS]
    if not tracks:
        return dict(command='read', window=[round(start, 2), round(end, 2)],
                    note='No text regions found' + (f' for "{what}"' if what else '') +
                         '; try another description, --roi, or vt zoom to look yourself.')
    lines, images, series = [], [], {}
    for rk, tr in enumerate(tracks, 1):
        obs = tr['obs']
        # per-second consensus: the most common reading among all reads in that second (as seen and glow core)
        from collections import Counter
        bysec = {}
        for t, raw, core, *_ in obs:
            for r in (raw, core):
                if r:
                    n = _number(r)
                    bysec.setdefault(int(t), []).append(str(n) if n is not None and len(re.sub(r'\D', '', r)) >= 0.6 * len(r.replace(' ', '')) else r)
        consensus = []
        for sec in sorted(bysec):
            c = Counter(bysec[sec])
            val, k = c.most_common(1)[0]
            consensus.append((sec, val, k, len(bysec[sec])))
        changes, prev = [], None
        for sec, val, k, n in consensus:
            if val != prev:
                changes.append(f'{sec}-{sec + 1}s: "{val}" ({k} of {n} reads agree)')
                prev = val
        nums = [(sec, int(val)) for sec, val, k, n in consensus if val.isdigit() and k >= 2]
        flags = []
        for (t0, a), (t1, b) in zip(nums, nums[1:]):
            if a == b:
                continue
            if b > a + 2:
                flags.append(f'{t0}s {a} -> {t1}s {b}: jumps up (a reset to a new value, or a misread)')
            elif abs(abs(b - a) - (t1 - t0)) > 1:
                flags.append(f'{t0}s {a} -> {t1}s {b}: changes by {b - a} in {t1 - t0}s, which does not fit counting '
                             'one per second')
        # per-frame numbers (as seen and glow core agree, or only one of them is a number) for comparing displays on
        # the same frame: two displays changing at different points within a second blur in per-second majorities
        per_frame = {}
        for t, raw, core, *_ in obs:
            a_, b_ = _number(raw) if raw else None, _number(core) if core else None
            v_ = a_ if b_ is None else b_ if a_ is None else a_ if a_ == b_ else None
            if v_ is not None:
                per_frame[t] = v_
        if len(nums) >= 3:
            series[f'R{rk}'] = (dict(nums), per_frame)
        b = obs[0][5]
        lines.append(dict(region=f'R{rk}', first_box=b, frames_read=len(obs),
                          per_second_reading_when_it_changes=changes[:30] + (['...'] if len(changes) > 30 else []),
                          counting_check=(flags[:10] or ['the per-second readings fit counting']) if len(nums) >= 3
                          else None))
        sel = obs[::max(1, len(obs) // 12)][:12]
        tiles = [o[3] for o in sel] + [o[4] for o in sel if o[4] is not None]
        labels = [f'{o[0]}s' for o in sel] + [f'{o[0]}s core' for o in sel if o[4] is not None]
        images.append(media.save(media.sheet(tiles, labels, 6, f'R{rk}: region over time (enlarged; second row: glow core)',
                                             None), f'read_R{rk}_{start:.0f}_{end:.0f}.jpg'))
    # how the numeric displays relate, in the units they show: the difference between two displays' readings in the
    # same seconds (the most common one, and in how many shared seconds it holds; a display that changes within a
    # second can make single seconds differ by one)
    offsets = []
    from collections import Counter
    keys = sorted(series)
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            fa, fb = series[ka][1], series[kb][1]
            shared = sorted(set(fa) & set(fb))
            if len(shared) < 6:
                continue
            c = Counter(fb[s_] - fa[s_] for s_ in shared)
            d, k = c.most_common(1)[0]
            if k < 0.5 * len(shared):
                continue                                  # no consistent relation: different kinds of display
            offsets.append(f'{kb} reads {ka} {"+" if d >= 0 else "-"} {abs(d)} on {k} of {len(shared)} frames read in both'
                           + (f' (others: {", ".join(f"{"+" if x >= 0 else "-"}{abs(x)} on {n}" for x, n in c.most_common()[1:3])}; '
                              'displays that change at different moments within a second differ by one more for part '
                              'of each second)' if len(c) > 1 else ''))
    for k_ in keys:
        ns = series[k_][0]
        sec = sorted(ns)
        steps = [(ns[b_] - ns[a_]) / (b_ - a_) for a_, b_ in zip(sec, sec[1:])
                 if ns[b_] != ns[a_] and abs(ns[b_] - ns[a_]) <= 2 * (b_ - a_)]
        if steps:
            r_ = float(np.median(steps))
            offsets.append(f'{k_} counts {"down" if r_ < 0 else "up"} about {abs(r_):.1f} per second '
                           f'(readings {ns[sec[0]]} at {sec[0]}s ... {ns[sec[-1]]} at {sec[-1]}s)')
    return dict(command='read', window=[round(start, 2), round(end, 2)], fps=round(fps, 2),
                regions_by=('SAM3 "' + what + '"') if what else ('fixed box' if fixed else 'PP-OCRv5 text detection'),
                images=images,
                note=('Readings are OCR model output on enlarged crops (as seen, and reduced to the glow core for '
                      'lit displays, which separates segments that glow blurs together), combined per second by '
                      'majority. "k of n reads agree" says how sure: check the strips when few agree. Regions are '
                      'followed as the camera moves but can swap between nearby displays: the first box says which '
                      'is which.'),
                regions=lines,
                counter_offsets_in_display_units=offsets or None)
