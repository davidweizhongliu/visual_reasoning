"""Dense, time-ordered contact sheets of one object for counting rapid discrete changes.

Frames are sampled at a fixed rate and cropped with ONE box for the whole interval, so
neighbouring tiles are directly comparable; each page repeats the previous page's last
frame as a context tile so changes at a page boundary stay visible."""
import bisect
import hashlib
import io
import json
import math

import numpy as np
from PIL import Image, ImageDraw

from change_events import _decode, motion_rows

TILES_PER_PAGE = 48
# A tile is "moving" when the object's internal or overall motion there exceeds this multiple
# of its median over the interval; a change is counted between consecutive settled tiles.
MOVING_FACTOR = 3.0
COLUMNS = 8
LIMITATION = ('Tiles are samples: changes faster than the sampling interval can fall between two tiles, '
              'and one tile-to-tile difference can contain more than one change. Raise fps or narrow the '
              'interval where a difference is ambiguous.')


def _track_box(workspace, results_path, track_ids, indices, video):
    """Union of the selected SAM3 boxes over the sampled frames, padded."""
    root = (workspace / results_path).resolve(strict=True)
    if not root.is_relative_to(workspace):
        raise ValueError('SAM3 results must be inside this session\'s workspace')
    boxes = []
    for index in indices:
        path = root / 'frames' / f'{index:06d}.json'
        if not path.is_file():
            continue
        for item in json.loads(path.read_text()).get('objects', []):
            if track_ids and item.get('track_id', f"ID {item['object_id']}") not in track_ids:
                continue
            x, y, w, h = item['box_xywh_normalized']
            boxes.append((x * video['width'], y * video['height'], (x + w) * video['width'], (y + h) * video['height']))
    if not boxes:
        raise ValueError('No selected SAM3 boxes in this interval; check track_ids against sam3_tracks')
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    pad = 0.1 * max(x1 - x0, y1 - y0)
    return [max(0, int(x0 - pad)), max(0, int(y0 - pad)),
            min(video['width'], int(math.ceil(x1 + pad))), min(video['height'], int(math.ceil(y1 + pad)))]


def _settled(inspector, video, start, end, results_path, track_ids, roi, indices, timeout):
    """Settled/moving per sampled frame from the shared object-motion signal (None if unavailable)."""
    try:
        rows, _ = motion_rows(inspector, video, start, end, results_path, track_ids, None if results_path else roi, timeout)
    except (ValueError, OSError):
        return None
    signals = []
    for name in ('internal', 'overall'):
        values = np.array([r[name] if r[name] is not None else np.nan for r in rows], float)
        known = np.isfinite(values)
        if known.sum() < 8:
            return None
        filled = np.interp(np.arange(len(values)), np.flatnonzero(known), values[known])
        smooth = np.convolve(filled, np.ones(3) / 3, 'same')
        signals.append(smooth > MOVING_FACTOR * max(float(np.median(smooth)), 1e-3))
    first = rows[0]['frame_index']
    moving = signals[0] | signals[1]
    return [not bool(moving[min(len(moving) - 1, max(0, i - first))]) for i in indices]


def inspect_contact_sheet(inspector, video_path, start_seconds=0, end_seconds=None, fps=4, roi=None,
                          results_path=None, track_ids=None, page=0, tile_width=160, timeout=300):
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    end = elapsed[-1] if end_seconds is None else end_seconds
    if not (math.isfinite(start_seconds) and math.isfinite(end) and 0 <= start_seconds < end <= video['duration_seconds']):
        raise ValueError('Expected 0 <= start_seconds < end_seconds <= duration')
    if not 1 <= fps <= 15 or not 96 <= tile_width <= 320 or type(page) is not int or page < 0:
        raise ValueError('fps must be 1..15, tile_width 96..320, page >= 0')
    if results_path and roi:
        raise ValueError('Use results_path (SAM3 track) OR roi, not both')
    times = [start_seconds + k / fps for k in range(int(math.floor((end - start_seconds) * fps)) + 1)]
    indices = []
    for t in times:
        i = bisect.bisect_left(elapsed, t)
        i = min(range(max(0, i - 1), min(len(elapsed), i + 1)), key=lambda j: abs(elapsed[j] - t))
        if not indices or i != indices[-1]:
            indices.append(i)
    if results_path:
        crop = _track_box(inspector.workspace, results_path, set(track_ids or []), indices, video)
    elif roi:
        if len(roi) != 4 or not (0 <= roi[0] < roi[2] <= video['width'] and 0 <= roi[1] < roi[3] <= video['height']):
            raise ValueError('roi must be [left, top, right, bottom] inside the encoded frame')
        crop = list(roi)
    else:
        crop = [0, 0, video['width'], video['height']]
    pages = max(1, math.ceil(len(indices) / TILES_PER_PAGE))
    if page >= pages:
        raise ValueError(f'page must be < {pages}')
    settled = _settled(inspector, video, start_seconds, end, results_path, track_ids, roi, indices, timeout)
    sheet_id = hashlib.sha256(json.dumps(dict(video=video['path'], start=start_seconds, end=end, fps=fps,
                                              crop=crop), sort_keys=True).encode()).hexdigest()[:12]
    plan = inspector.workspace / 'contact_sheets' / f'{sheet_id}.json'
    if not plan.is_file():
        plan.parent.mkdir(exist_ok=True)
        plan.write_text(json.dumps(dict(video_path=video['path'], interval_seconds=[start_seconds, end], fps=fps,
                                        crop=crop, pages=pages, frame_indices=indices, settled=settled)))
    chosen = indices[page * TILES_PER_PAGE:(page + 1) * TILES_PER_PAGE]
    context = indices[page * TILES_PER_PAGE - 1] if page else None
    shown = ([context] if context is not None else []) + chosen
    frames = _decode(video, sorted(set(shown)), timeout)
    tiles = []
    for index in shown:
        tile = frames[index].crop(tuple(crop))
        tile.thumbnail((tile_width, tile_width), Image.Resampling.LANCZOS)
        tiles.append(tile)
    cell_w, cell_h = max(t.width for t in tiles), max(t.height for t in tiles) + 14
    rows = math.ceil(len(tiles) / COLUMNS)
    sheet = Image.new('RGB', (COLUMNS * (cell_w + 4), rows * (cell_h + 4)), '#161616')
    draw = ImageDraw.Draw(sheet)
    mapping = []
    first = page * TILES_PER_PAGE - (1 if context is not None else 0)
    for n, (index, tile) in enumerate(zip(shown, tiles)):
        number = n  # later pages: tile 0 is the context tile, so tiles #1..#N keep their numbers
        is_context = context is not None and n == 0
        still = True if settled is None else settled[first + n]
        label = (f'prev {elapsed[index]:.2f}s' if is_context else
                 f'{"" if still else "~"}#{number if context is not None else number + 1} {elapsed[index]:.2f}s')
        x, y = (n % COLUMNS) * (cell_w + 4), (n // COLUMNS) * (cell_h + 4)
        draw.text((x + 2, y), label, fill='#888' if is_context else ('#9cf' if still else '#f90'))
        sheet.paste(tile, (x, y + 14))
        if not still:
            draw.rectangle([x, y + 14, x + tile.width - 1, y + 14 + tile.height - 1], outline='#f90', width=2)
        mapping.append(dict(frame_index=index, seconds=elapsed[index], sheet_id=sheet_id, page=page,
                            tile=0 if is_context else
                            (number if context is not None else number + 1), context=is_context, settled=still,
                            roi=crop, sheet_image_box=[x, y + 14, x + tile.width, y + 14 + tile.height]))
    buffer = io.BytesIO()
    sheet.save(buffer, format='JPEG', quality=90)
    summary = dict(video_path=video['path'], sheet_id=sheet_id, page=page, pages=pages, fps=fps, crop=crop,
                   tiles=len(chosen), interval_seconds=[start_seconds, round(end, 3)], limitation=LIMITATION,
                   moving_tiles=None if settled is None else [m['tile'] for m in mapping
                                                              if not m['settled'] and not m['context']],
                   note=('Tiles #1..#N are consecutive samples in time order, all cropped with the same box. '
                         'Orange "~" tiles catch the object in motion (a change in progress); the others are '
                         'settled. Count changes between consecutive SETTLED tiles: compare each settled tile '
                         'with the previous settled one (across any orange tiles between them, and across '
                         'the page break) and record the change at the settled tile where it is complete. '
                         'A change spread over several tiles is one change; a mid-change tile is not a '
                         'separate change. Record each page with video_contact_sheet_review (an empty list '
                         'means none). Review every page; it keeps the running count.'))
    metadata = dict(video_path=video['path'], coordinate_system=video['coordinate_system'], sheet_id=sheet_id,
                    page=page, frames=mapping)
    return summary, metadata, buffer.getvalue()


def review_contact_sheet(events_ledger, video_path, sheet_id, inspection_id, page, changes,
                         object_name, change_type, revision_reason=''):
    """Record every change seen between neighbouring tiles of one viewed page as cited
    observations and event rows; return the running count and the pages not yet reviewed."""
    workspace = events_ledger.workspace
    if not isinstance(sheet_id, str) or not sheet_id.isalnum():
        raise ValueError('Use the sheet_id returned by video_contact_sheet')
    plan_path = workspace / 'contact_sheets' / f'{sheet_id}.json'
    if not plan_path.is_file():
        raise ValueError('Unknown sheet_id; call video_contact_sheet first')
    plan = json.loads(plan_path.read_text())
    if type(page) is not int or not 0 <= page < plan['pages']:
        raise ValueError(f"page must be 0..{plan['pages'] - 1}")
    with events_ledger.evidence.transaction() as data:
        inspection = data['inspections'].get(inspection_id)
    tiles = {f['tile']: f for f in (inspection or {}).get('frames', [])}
    settled = plan.get('settled') or [True] * len(plan['frame_indices'])
    if (not inspection or inspection['tool'] != 'video_contact_sheet' or not tiles
            or any(f.get('sheet_id') != sheet_id or f.get('page') != page for f in inspection['frames'])):
        raise ValueError('Cite the inspection_id of this sheet_id and page from video_contact_sheet')
    if not isinstance(changes, list):
        raise ValueError('changes must be a list; use [] when no tile differs from its predecessor')
    state_path = workspace / 'contact_sheets' / f'{sheet_id}.review.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    previous = state.get(str(page))
    if previous and not revision_reason.strip():
        raise ValueError('This page was already reviewed; give revision_reason to replace its record')
    entries, seen = [], set()
    for item in changes:
        tile, count, note = item.get('tile'), item.get('count', 1), str(item.get('note') or '').strip()
        if type(tile) is not int or tile not in tiles or tile < 1 or (page == 0 and tile == 1):
            raise ValueError(f'tile {tile!r}: use a numbered tile (#1..#{max(tiles)}) on this page; '
                             'tile #1 of the first page has no predecessor')
        if not settled[page * TILES_PER_PAGE + tile - 1]:
            raise ValueError(f'tile {tile} is a moving (orange) tile: record the change at the next settled '
                             'tile, where it is complete')
        if tile in seen:
            raise ValueError(f'tile {tile} listed twice; give its total count once')
        if type(count) is not int or not 1 <= count <= 10 or not note:
            raise ValueError(f'tile {tile}: count must be 1..10 and note must say what changed')
        seen.add(tile)
        entries.append((tile, count, note))
    prefix, rows_now, total_now = f'{sheet_id[:6]}-p{page}', [], 0
    for tile, count, note in entries:
        position = page * TILES_PER_PAGE + tile - 1
        prior = next((j for j in range(position - 1, -1, -1) if settled[j]), position - 1)
        before, after = plan['frame_indices'][prior], tiles[tile]['frame_index']
        observed = events_ledger.observe(video_path, before, after,
            f'Sheet {sheet_id} page {page}: tile #{tile} vs the previous settled tile: {note}',
            interpretation=f'{count} change(s)', inspection_ids=[inspection_id])
        for k in range(1, count + 1):
            row = f'{prefix}-t{tile}' + (f'.{k}' if k > 1 else '')
            events_ledger.resolve(video_path, row, before, after, object_name, change_type,
                [observed['observation_id']], 'include', note, 'no change, or a different number of changes',
                f'Tile #{tile} compared with the previous settled tile on sheet {inspection_id}', f'{count} change(s)',
                revision_reason=revision_reason if previous else '')
            rows_now.append(row)
        total_now += count
    for row, frames in (previous or {}).get('rows', {}).items():
        if row not in rows_now:  # a revision removed this change: keep the row, excluded
            observation = previous['observations'][row]
            events_ledger.resolve(video_path, row, frames[0], frames[1], object_name, change_type, [observation],
                'exclude', 'Revised page review', 'the earlier reading', 'Page reviewed again',
                'Not a change on re-review', revision_reason=revision_reason)
    summary = events_ledger.summary(video_path)
    by_row = {e['event_id']: e for e in summary['events']}
    state[str(page)] = dict(count=total_now, inspection_id=inspection_id,
        rows={r: [by_row[r]['start_frame'], by_row[r]['end_frame']] for r in rows_now},
        observations={r: by_row[r]['observation_ids'][0] for r in rows_now})
    state_path.write_text(json.dumps(state, indent=1))
    unreviewed = [p for p in range(plan['pages']) if str(p) not in state]
    return dict(sheet_id=sheet_id, page=page, page_changes=total_now,
                counted_changes=sum(v['count'] for v in state.values()),
                pages_reviewed=len(state), pages=plan['pages'], unreviewed_pages=unreviewed,
                note=('Each change is a cited observation plus event rows in the event ledger, so '
                      'submit_evidence_answer counts them. The count covers the interval only when '
                      'unreviewed_pages is empty.'))
