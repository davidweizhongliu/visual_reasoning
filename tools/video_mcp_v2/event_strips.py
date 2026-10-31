"""Dense per-event strips for brief events, and a review that takes one verdict per event.

Quick events (a page flip, a hit, a release, a swap) last a fraction of a second, so an
overview sheet shows at most a frame of each and a decision made there is a guess. Here every
candidate window gets its own strip, sampled up to the native frame rate across the window
plus a margin before and after, so each event's start, middle and end are visible. The
review records one verdict per event citing the strip it was decided from, and reports
tallies per label. An optional measurement gives where the motion of each event starts."""
import hashlib
import io
import json
import math

import numpy as np
from PIL import Image, ImageDraw

from change_events import _decode

EVENTS_PER_PAGE = 6
MAX_EVENTS = 60
MAX_FRAMES_PER_EVENT = 12
LIMITATION = ('Each strip covers only its own window (plus the margin); an event outside every listed window is '
              'not shown. The motion_onset hint comes from frame differences in the region and can be '
              'triggered by hands or camera shake: decide from the strip, not from the hint.')


def _event_indices(elapsed, start, end, margin, frames):
    """Up to `frames` source frames spread evenly over [start - margin, end + margin]; every frame
    when the window holds fewer."""
    lo = max(0, next((i for i, t in enumerate(elapsed) if t >= start - margin), 0))
    hi = max(lo, max((i for i, t in enumerate(elapsed) if t <= end + margin), default=lo))
    if hi - lo + 1 <= frames:
        return list(range(lo, hi + 1))
    return sorted({lo + round(k * (hi - lo) / (frames - 1)) for k in range(frames)})


def _onset(frames, indices, box):
    """Where the event's motion starts and when it peaks, from successive frame differences
    inside box: halves compared at the first difference reaching 30% of the peak."""
    x0, y0, x1, y1 = box
    grey = [np.asarray(frames[i].crop(tuple(box)).convert('L'), np.float32) for i in indices]
    if len(grey) < 3:
        return None
    diffs = [np.abs(b - a) for a, b in zip(grey, grey[1:])]
    energy = np.array([d.mean() for d in diffs])
    peak = int(np.argmax(energy))
    first = int(np.argmax(energy >= 0.3 * energy[peak]))
    d = diffs[first]
    h, w = d.shape
    halves = dict(left=d[:, :w // 2].sum(), right=d[:, w // 2:].sum(), top=d[:h // 2].sum(), bottom=d[h // 2:].sum())
    horizontal = 'left' if halves['left'] >= halves['right'] else 'right'
    vertical = 'top' if halves['top'] >= halves['bottom'] else 'bottom'
    share = max(halves['left'], halves['right']) / max(halves['left'] + halves['right'], 1e-6)
    return dict(starts_in=horizontal, starts_vertical=vertical, horizontal_share=round(float(share), 2),
                onset_frame=indices[first + 1], peak_frame=indices[peak + 1])


def inspect_event_strips(inspector, video_path, events, roi=None, margin_seconds=0.15, frames_per_event=8,
                         motion_onset=False, page=0, tile_width=200, timeout=300):
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    if not isinstance(events, list) or not 1 <= len(events) <= MAX_EVENTS:
        raise ValueError(f'events must list 1..{MAX_EVENTS} windows [{{"start_seconds":..,"end_seconds":..}}]')
    windows, names, boxes = [], [], []
    for k, event in enumerate(events):
        start, end = float(event['start_seconds']), float(event['end_seconds'])
        if not (0 <= start <= end <= video['duration_seconds']) or end - start > 10:
            raise ValueError(f'event {k + 1}: need 0 <= start_seconds <= end_seconds <= duration, at most 10 s long')
        windows.append((start, end))
        # Optional per-event name (shown on the row) and roi (crop for that row only).
        names.append(str(event.get('name') or f'E{k + 1:02d}'))
        boxes.append(event.get('roi'))
    if not 0 <= margin_seconds <= 1 or type(frames_per_event) is not int or not 4 <= frames_per_event <= MAX_FRAMES_PER_EVENT:
        raise ValueError(f'margin_seconds 0..1; frames_per_event 4..{MAX_FRAMES_PER_EVENT}')
    if not 120 <= tile_width <= 320 or type(page) is not int or page < 0:
        raise ValueError('tile_width 120..320, page >= 0')
    box = [0, 0, video['width'], video['height']] if roi is None else [int(v) for v in roi]
    boxes = [box if b is None else [int(v) for v in b] for b in boxes]
    for b in [box] + boxes:
        if len(b) != 4 or not (0 <= b[0] < b[2] <= video['width'] and 0 <= b[1] < b[3] <= video['height']):
            raise ValueError('roi must be [left, top, right, bottom] inside the encoded frame')
    pages = math.ceil(len(windows) / EVENTS_PER_PAGE)
    if page >= pages:
        raise ValueError(f'page must be < {pages}')
    identity = dict(video=video['path'], windows=windows, roi=box, margin=margin_seconds, frames=frames_per_event)
    if any(b != box for b in boxes) or names != [f'E{k + 1:02d}' for k in range(len(windows))]:
        identity.update(rois=boxes, names=names)  # Plain calls keep their original strips_id.
    strips_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    plan_path = inspector.workspace / 'event_strips' / f'{strips_id}.json'
    if not plan_path.is_file():
        plan_path.parent.mkdir(exist_ok=True)
        plan_path.write_text(json.dumps(dict(video_path=video['path'], windows=windows, roi=box, pages=pages,
                                             events=len(windows))))
    numbers = range(page * EVENTS_PER_PAGE, min(len(windows), (page + 1) * EVENTS_PER_PAGE))
    per_event = {n: _event_indices(elapsed, *windows[n], margin_seconds, frames_per_event) for n in numbers}
    frames = _decode(video, sorted({i for idx in per_event.values() for i in idx}), timeout)
    heights = {n: max(40, int((boxes[n][3] - boxes[n][1]) * tile_width / (boxes[n][2] - boxes[n][0]))) for n in numbers}
    columns = max(len(v) for v in per_event.values())
    tops, y = {}, 0
    for n in numbers:
        tops[n], y = y, y + heights[n] + 18
    sheet = Image.new('RGB', (columns * (tile_width + 2), y), '#161616')
    draw = ImageDraw.Draw(sheet)
    mapping, listed = [], []
    per_event_roi = any(b != box for b in boxes)
    for n in numbers:
        indices = per_event[n]
        y, tile_h, box = tops[n], heights[n], boxes[n]
        start, end = windows[n]
        hint = _onset(frames, indices, box) if motion_onset else None
        label = f'{names[n]}  {start:.2f}-{end:.2f}s'
        if hint:
            label += f'   motion starts {hint["starts_in"]} ({hint["horizontal_share"]:.0%}), peak {elapsed[hint["peak_frame"]]:.2f}s'
        draw.text((3, y + 2), label, fill='#ffd84a')
        for col, index in enumerate(indices):
            tile = frames[index].crop(tuple(box)).resize((tile_width, tile_h), Image.Resampling.LANCZOS)
            x = col * (tile_width + 2)
            sheet.paste(tile, (x, y + 16))
            draw.text((x + 2, y + 18), f'{elapsed[index]:.2f}', fill='#9cf')
            mapping.append(dict(frame_index=index, seconds=elapsed[index], event=names[n], strips_id=strips_id,
                                roi=box, sheet_image_box=[x, y + 16, x + tile_width, y + 16 + tile_h]))
        listed.append(dict(event=names[n], window_seconds=[start, end], frames=len(indices),
                           **({'roi': box} if per_event_roi else {}),
                           frame_spacing_seconds=round((elapsed[indices[-1]] - elapsed[indices[0]]) / max(1, len(indices) - 1), 3),
                           **({'motion_onset': hint} if hint else {})))
    buffer = io.BytesIO()
    sheet.save(buffer, format='JPEG', quality=90)
    summary = dict(video_path=video['path'], strips_id=strips_id, page=page, pages=pages, events=listed,
                   limitation=LIMITATION,
                   note=('One row per event, left to right in time across that event only. Decide each event from '
                         'its own row (did it happen; which way; who or what), then record every event with '
                         'video_event_review, citing this inspection_id for the events on this page.'))
    metadata = dict(video_path=video['path'], coordinate_system=video['coordinate_system'], strips_id=strips_id,
                    page=page, frames=mapping)
    return summary, metadata, buffer.getvalue()


def review_event_strips(evidence, workspace, strips_id, verdicts, revision_reason=''):
    """One verdict per event, each citing the inspection that showed that event's strip."""
    if not isinstance(strips_id, str) or not strips_id.isalnum():
        raise ValueError('Use the strips_id returned by video_event_strips')
    plan_path = workspace / 'event_strips' / f'{strips_id}.json'
    if not plan_path.is_file():
        raise ValueError('Unknown strips_id; call video_event_strips first')
    plan = json.loads(plan_path.read_text())
    if not isinstance(verdicts, list) or not verdicts:
        raise ValueError('verdicts must list {event, decision, label, note, inspection_id}')
    with evidence.transaction() as data:
        inspections = data['inspections']
        shown = {}
        for inspection_id, inspection in inspections.items():
            if inspection['tool'] == 'video_event_strips':
                for frame in inspection['frames']:
                    if frame.get('strips_id') == strips_id:
                        shown.setdefault(frame['event'], set()).add(inspection_id)
    state_path = workspace / 'event_strips' / f'{strips_id}.review.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    for item in verdicts:
        event, decision = item.get('event'), item.get('decision')
        label, note = str(item.get('label') or '').strip(), str(item.get('note') or '').strip()
        if event not in {f'E{n + 1:02d}' for n in range(plan['events'])}:
            raise ValueError(f'{event!r}: use an event id E01..E{plan["events"]:02d}')
        if item.get('inspection_id') not in shown.get(event, ()):
            raise ValueError(f'{event}: cite the inspection_id of the video_event_strips page that showed {event}')
        if decision not in ('include', 'exclude') or not note or len(label) > 40:
            raise ValueError(f'{event}: decision include/exclude, a note saying what its strip shows, label <= 40 chars')
        if event in state and not revision_reason.strip():
            raise ValueError(f'{event} was already reviewed; give revision_reason to change it')
        state[event] = dict(decision=decision, label=label, note=note, inspection_id=item['inspection_id'])
    state_path.write_text(json.dumps(state, indent=1))
    included = [v for v in state.values() if v['decision'] == 'include']
    tallies = {}
    for v in included:
        tallies[v['label'] or '(no label)'] = tallies.get(v['label'] or '(no label)', 0) + 1
    unreviewed = [f'E{n + 1:02d}' for n in range(plan['events']) if f'E{n + 1:02d}' not in state]
    result = dict(strips_id=strips_id, reviewed=len(state), events=plan['events'], unreviewed=unreviewed,
                  included=len(included), tallies_by_label=tallies)
    if len(included) >= 5 and len(tallies) == 1:
        result['check'] = (f'All {len(included)} included events carry the same label "{next(iter(tallies))}". '
                           'If the label is a direction or identity, re-open several strips and confirm each one '
                           'individually; revise any that differ.')
    return result
