"""Count discrete changes to one object as steps between its settled states.

The object is sampled at a fixed rate; samples where it is moving are skipped. Each pair of
consecutive settled samples is aligned (cancelling whole-object motion) and the fraction of
the object whose colour changed is measured. Steps without measurable change are listed but
not shown; changed steps are shown as large before/after pairs for a verdict each."""
import bisect
import hashlib
import io
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from contact_sheet import _settled

CHANGE_MIN = 0.06   # fraction of the object; unchanged steps cluster below 0.03, changes above 0.15
PAIRS_PER_PAGE = 8
VERDICTS = {'one_change': ('include', 1), 'multiple': ('include', None), 'no_change': ('exclude', 0),
            'whole_object': ('exclude', 0), 'unclear': ('uncertain', 0)}
ALTERNATIVES = dict(one_change='no change, several changes, or a whole-object move',
                    multiple='one change seen across both views', no_change='a change hidden from this view',
                    whole_object='a part change during the move', unclear='one change, none, or several')
LIMITATION = ('A step is the interval between two consecutive settled samples. Measured change is colour '
              'change inside the object after aligning the two views: it cannot tell a part change from a '
              'whole-object reorientation that brings other surfaces into view, and two quick changes in one '
              'step look like one. Steps below the threshold are listed, not shown; spot-check them if they '
              'could matter.')


def _frames(path, wanted):
    capture, frames, index = cv2.VideoCapture(str(path)), {}, 0
    try:
        while len(frames) < len(wanted):
            ok, frame = capture.read()
            if not ok:
                break
            if index in wanted:
                frames[index] = frame
            index += 1
    finally:
        capture.release()
    if len(frames) != len(wanted):
        raise ValueError('Decoder returned fewer frames than expected')
    return frames


def _mask(workspace, results_path, track_ids, roi, frame, shape):
    if results_path:
        root = (workspace / results_path).resolve(strict=True)
        if not root.is_relative_to(workspace):
            raise ValueError('SAM3 results must be inside this session\'s workspace')
        path = root / 'masks' / f'{frame:06d}.npz'
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            names = ([str(x) for x in data['track_ids']] if 'track_ids' in data
                     else [f'ID {int(x)}' for x in data['object_ids']])
            keep = [i for i, n in enumerate(names) if not track_ids or n in track_ids]
            return data['masks'][keep].any(0) if keep else None
    mask = np.zeros(shape, bool)
    x0, y0, x1, y1 = roi
    mask[y0:y1, x0:x1] = True
    return mask


def _change(frame_a, frame_b, mask_a, mask_b):
    """Fraction of the object that changed colour after aligning b onto a, and its box."""
    ys, xs = np.nonzero(mask_a | mask_b)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    gray = lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1].astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    # Start from the shift between the two masks so a moved object aligns reliably.
    (ya, xa), (yb, xb) = (np.argwhere(m).mean(0) for m in (mask_a, mask_b))
    warp[0, 2], warp[1, 2] = xb - xa, yb - ya
    try:
        _, warp = cv2.findTransformECC(gray(frame_a), gray(frame_b), warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4), None, 5)
    except cv2.error:
        pass  # alignment failure leaves the identity warp: a large change is still measured
    size = (x1 - x0, y1 - y0)
    lab_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2LAB)[y0:y1, x0:x1].astype(np.float32)
    lab_b = cv2.warpAffine(cv2.cvtColor(frame_b, cv2.COLOR_BGR2LAB)[y0:y1, x0:x1], warp, size,
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)
    warped = cv2.warpAffine(mask_b[y0:y1, x0:x1].astype(np.uint8), warp, size,
                            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    both = mask_a[y0:y1, x0:x1] & warped
    if both.sum() < 200:
        return None, None
    changed = (np.linalg.norm((lab_b - lab_a)[..., 1:], axis=2) > 25) & both
    box = None
    if changed.any():
        cy, cx = np.nonzero(changed)
        box = [int(x0 + cx.min()), int(y0 + cy.min()), int(x0 + cx.max() + 1), int(y0 + cy.max() + 1)]
    return float(changed.sum() / both.sum()), box


def _analysis(inspector, video, start, end, fps, results_path, track_ids, roi, timeout):
    elapsed = video['elapsed']
    indices = []
    for k in range(int(math.floor((end - start) * fps)) + 1):
        t = start + k / fps
        i = bisect.bisect_left(elapsed, t)
        i = min(range(max(0, i - 1), min(len(elapsed), i + 1)), key=lambda j: abs(elapsed[j] - t))
        if not indices or i != indices[-1]:
            indices.append(i)
    settled = _settled(inspector, video, start, end, results_path, track_ids, roi, indices, timeout)
    if settled is None:
        raise ValueError('Object motion is unavailable for this region; use a complete SAM3 result or an roi')
    calm = [i for i, s in zip(indices, settled) if s]
    frames = _frames(video['decode_path'], set(calm))
    shape = (video['height'], video['width'])
    steps, unchanged, unmeasured = [], [], []
    for a, b in zip(calm, calm[1:]):
        mask_a = _mask(inspector.workspace, results_path, set(track_ids or []), roi, a, shape)
        mask_b = _mask(inspector.workspace, results_path, set(track_ids or []), roi, b, shape)
        if mask_a is None or mask_b is None or not mask_a.any() or not mask_b.any():
            unmeasured.append([a, b])
            continue
        fraction, box = _change(frames[a], frames[b], mask_a, mask_b)
        if fraction is None:
            unmeasured.append([a, b])
        elif fraction < CHANGE_MIN:
            unchanged.append([a, b])
        else:
            ys, xs = np.nonzero(mask_a | mask_b)
            steps.append(dict(step_id=f'S{len(steps) + 1:03d}', before_frame=a, after_frame=b,
                              changed_fraction=round(fraction, 3), changed_box=box,
                              object_box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]))
    # Unmeasured steps (object not found) are shown too: they need a look, not a silent skip.
    for a, b in unmeasured:
        steps.append(dict(step_id=None, before_frame=a, after_frame=b, changed_fraction=None,
                          changed_box=None, object_box=roi or [0, 0, video['width'], video['height']]))
    steps.sort(key=lambda s: s['before_frame'])
    for n, step in enumerate(steps, 1):
        step['step_id'] = f'S{n:03d}'
    return dict(samples=len(indices), settled_samples=len(calm), steps=steps, unchanged=unchanged)


def inspect_settled_steps(inspector, video_path, start_seconds=0, end_seconds=None, fps=4, results_path=None,
                          track_ids=None, roi=None, page=0, tile=200, timeout=300):
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    end = elapsed[-1] if end_seconds is None else end_seconds
    if not (math.isfinite(start_seconds) and math.isfinite(end) and 0 <= start_seconds < end <= video['duration_seconds']):
        raise ValueError('Expected 0 <= start_seconds < end_seconds <= duration')
    if not 2 <= fps <= 4 or not 120 <= tile <= 320 or type(page) is not int or page < 0:
        raise ValueError('fps must be 2..4 (higher rates sample the slow start or end of one action as '
                         'settled and split it into several steps), tile 120..320, page >= 0')
    if bool(results_path) == bool(roi):
        raise ValueError('Give the object as results_path (a SAM3 track; preferred) or roi, exactly one')
    if roi and (len(roi) != 4 or not (0 <= roi[0] < roi[2] <= video['width'] and 0 <= roi[1] < roi[3] <= video['height'])):
        raise ValueError('roi must be [left, top, right, bottom] inside the encoded frame')
    spec = dict(video=video['path'], start=start_seconds, end=end, fps=fps, results_path=results_path,
                track_ids=sorted(track_ids or []), roi=roi, change_min=CHANGE_MIN)
    analysis_id = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    cache = inspector.workspace / 'settled_steps' / f'{analysis_id}.json'
    if cache.is_file():
        analysis = json.loads(cache.read_text())
    else:
        analysis = dict(spec, video_path=video['path'], **_analysis(inspector, video, start_seconds, end, fps,
                                                                    results_path, track_ids, roi, timeout))
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(analysis))
    steps = analysis['steps']
    pages = max(1, math.ceil(len(steps) / PAIRS_PER_PAGE))
    if page >= pages:
        raise ValueError(f'page must be < {pages}')
    chosen = steps[page * PAIRS_PER_PAGE:(page + 1) * PAIRS_PER_PAGE]
    summary = dict(video_path=video['path'], analysis_id=analysis_id, interval_seconds=[start_seconds, round(end, 3)],
                   fps=fps, samples=analysis['samples'], settled_samples=analysis['settled_samples'],
                   changed_steps=len(steps), unchanged_steps=len(analysis['unchanged']), pages=pages, page=page,
                   steps=[dict(s, before_seconds=round(elapsed[s['before_frame']], 3),
                               after_seconds=round(elapsed[s['after_frame']], 3)) for s in chosen],
                   unchanged=[[a, b, round(elapsed[a], 2), round(elapsed[b], 2)] for a, b in analysis['unchanged']]
                   if page == 0 else None,
                   limitation=LIMITATION,
                   note=('Each step S001.. is the interval between two consecutive SETTLED samples of the object '
                         'in which its colour pattern measurably changed (outlined). For every step on every '
                         'page, judge from the before/after pair: one_change (one action, e.g. one part moved), '
                         'multiple (several actions within the step; give the number), whole_object (the object '
                         'was only repositioned or reoriented: the same pattern seen from elsewhere), '
                         'no_change, or unclear (then inspect the frames between with video_frames). If two '
                         'consecutive steps show one action (partly done in the first, completed in the second), '
                         'count it once: one_change on the step that completes it, no_change on the other. Record '
                         'verdicts with video_settled_steps_review. Steps under the change threshold are listed '
                         'in unchanged on page 0; they need no verdict, but spot-check any that could matter.'))
    if not chosen:
        return summary, None, None
    frames = _frames(video['decode_path'], {s[k] for s in chosen for k in ('before_frame', 'after_frame')})
    pair_w = 2 * tile + 6
    sheet = Image.new('RGB', (2 * (pair_w + 14), math.ceil(len(chosen) / 2) * (tile + 34)), '#161616')
    draw = ImageDraw.Draw(sheet)
    mapping = []
    for n, step in enumerate(chosen):
        ox, oy = (n % 2) * (pair_w + 14), (n // 2) * (tile + 34)
        x0, y0, x1, y1 = step['object_box']
        pad = int(0.15 * max(x1 - x0, y1 - y0))
        box = (max(0, x0 - pad), max(0, y0 - pad), min(video['width'], x1 + pad), min(video['height'], y1 + pad))
        scale = tile / max(box[2] - box[0], box[3] - box[1])
        fraction = 'unmeasured' if step['changed_fraction'] is None else f"{100 * step['changed_fraction']:.0f}% changed"
        draw.text((ox + 2, oy + 2), f"{step['step_id']}  {elapsed[step['before_frame']]:.2f}s -> "
                  f"{elapsed[step['after_frame']]:.2f}s  {fraction}", fill='#9cf')
        for k, key in enumerate(('before_frame', 'after_frame')):
            rgb = cv2.cvtColor(frames[step[key]], cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb).crop(box)
            image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                                 Image.Resampling.LANCZOS)
            x, y = ox + k * (tile + 6), oy + 18
            sheet.paste(image, (x, y))
            if k == 1 and step['changed_box']:
                cx0, cy0, cx1, cy1 = step['changed_box']
                draw.rectangle([x + (cx0 - box[0]) * scale, y + (cy0 - box[1]) * scale,
                                x + (cx1 - box[0]) * scale, y + (cy1 - box[1]) * scale], outline='#f90', width=2)
            mapping.append(dict(frame_index=step[key], seconds=elapsed[step[key]], analysis_id=analysis_id,
                                step_id=step['step_id'], view='before' if k == 0 else 'after', roi=list(box),
                                sheet_image_box=[x, y, x + image.width, y + image.height]))
    buffer = io.BytesIO()
    sheet.save(buffer, format='JPEG', quality=90)
    metadata = dict(video_path=video['path'], coordinate_system=video['coordinate_system'], analysis_id=analysis_id,
                    page=page, frames=mapping)
    if results_path:
        metadata['results_path'] = results_path
    return summary, metadata, buffer.getvalue()


def review_settled_steps(events_ledger, video_path, analysis_id, inspection_id, verdicts,
                         object_name, change_type, revision_reason=''):
    """One verdict per viewed step, recorded as a cited observation plus event rows; returns
    the running count and the steps not yet reviewed."""
    workspace = events_ledger.workspace
    if not isinstance(analysis_id, str) or not analysis_id.isalnum():
        raise ValueError('Use the analysis_id returned by video_settled_steps')
    path = workspace / 'settled_steps' / f'{analysis_id}.json'
    if not path.is_file():
        raise ValueError('Unknown analysis_id; call video_settled_steps first')
    steps = {s['step_id']: s for s in json.loads(path.read_text())['steps']}
    with events_ledger.evidence.transaction() as data:
        inspection = data['inspections'].get(inspection_id)
    shown = {f.get('step_id') for f in (inspection or {}).get('frames', []) if f.get('analysis_id') == analysis_id}
    if not inspection or inspection['tool'] != 'video_settled_steps' or not shown:
        raise ValueError('Cite the inspection_id of the video_settled_steps page showing these steps')
    if not verdicts:
        raise ValueError('Give one verdict per step on the page')
    state_path = workspace / 'settled_steps' / f'{analysis_id}.review.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    prefix, errors = analysis_id[:6], []
    for item in verdicts:
        step_id = item.get('step_id')
        try:
            if step_id not in steps:
                raise ValueError('not a step of this analysis')
            if step_id not in shown:
                raise ValueError(f'not shown on {inspection_id}; view its page first')
            verdict, note = item.get('verdict'), str(item.get('note') or '').strip()
            if verdict not in VERDICTS:
                raise ValueError('verdict must be one of ' + ', '.join(VERDICTS))
            if not note:
                raise ValueError('say what differs (or not) between before and after')
            decision, changes = VERDICTS[verdict]
            if verdict == 'multiple':
                changes = item.get('changes')
                if type(changes) is not int or not 2 <= changes <= 10:
                    raise ValueError('multiple needs changes = 2..10')
            previous = state.get(step_id)
            if previous and (previous['verdict'], previous['changes'], previous['note']) == (verdict, changes, note):
                continue
            if previous and not revision_reason.strip():
                raise ValueError('already reviewed; give revision_reason to change the verdict')
            step = steps[step_id]
            observed = events_ledger.observe(video_path, step['before_frame'], step['after_frame'],
                f"{step_id} ({analysis_id}) settled f{step['before_frame']} vs f{step['after_frame']}: {note}",
                interpretation=verdict, inspection_ids=[inspection_id],
                uncertainty='Judged unclear from the before/after pair.' if verdict == 'unclear' else '',
                observation_id=previous['observation_id'] if previous else None,
                revision_reason=revision_reason if previous else '')
            rows = [f'{prefix}-{step_id}'] + [f'{prefix}-{step_id}.{k}' for k in range(2, (changes or 1) + 1)]
            for row in rows:
                events_ledger.resolve(video_path, row, step['before_frame'], step['after_frame'], object_name,
                    change_type, [observed['observation_id']], decision, note, ALTERNATIVES[verdict],
                    f'Settled before/after comparison of {step_id} on {inspection_id}', f'Verdict: {verdict}',
                    next_check='Inspect the frames between with video_frames sequence mode'
                               if verdict == 'unclear' else '',
                    revision_reason=revision_reason if previous else '')
            for row in (previous or {}).get('rows', []):
                if row not in rows:  # fewer changes than before: retire the surplus rows
                    events_ledger.resolve(video_path, row, step['before_frame'], step['after_frame'], object_name,
                        change_type, [observed['observation_id']], 'exclude', 'Revised: fewer changes',
                        ALTERNATIVES[verdict], 'Revised verdict', f'Verdict: {verdict}',
                        revision_reason=revision_reason)
            state[step_id] = dict(verdict=verdict, changes=changes, note=note, rows=rows,
                                  observation_id=observed['observation_id'])
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(dict(step_id=step_id, error=str(exc)))
    state_path.write_text(json.dumps(state, indent=1))
    unreviewed = [s for s in steps if s not in state]
    tally = {}
    for value in state.values():
        tally[value['verdict']] = tally.get(value['verdict'], 0) + 1
    return dict(analysis_id=analysis_id, reviewed=len(state), steps=len(steps),
                counted_changes=sum(v['changes'] or 0 for v in state.values() if VERDICTS[v['verdict']][0] == 'include'),
                verdicts=tally, unclear=[s for s, v in state.items() if v['verdict'] == 'unclear'],
                unreviewed=unreviewed[:40], unreviewed_count=len(unreviewed),
                next_page_to_review=(int(unreviewed[0][1:]) - 1) // PAIRS_PER_PAGE if unreviewed else None,
                errors=errors,
                note=('Each verdict is an observation plus event rows in the event ledger, so submit_evidence_answer '
                      'counts them. The count covers the interval when unreviewed_count is 0 and unclear steps '
                      'are resolved.'))
