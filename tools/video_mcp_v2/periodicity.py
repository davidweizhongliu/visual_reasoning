"""Find when a scene repeats, and show the same phase of every cycle side by side."""
import bisect
import io
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw

THUMB = (48, 27)
MAX_SAMPLES = 1200
MIN_CYCLE_FIT = 0.1
LIMITATION = ('Similarity peaks show that the VIEW recurs (rotation, laps, loops, repeated '
              'framing), not that events repeat. Static scenes and repetitive textures also '
              'score high. Aligned frames are the best match within +/-20% of a period; verify '
              'them visually. Unsampled frames between samples are not inspected.')


def _descriptors(inspector, video, start, end, fps):
    """Low-resolution, mean-removed RGB thumbnails at a fixed sampling rate."""
    width, height = THUMB
    raw = inspector._run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-protocol_whitelist', 'file,pipe',
                          '-noautorotate', '-ss', f'{start:.6f}', '-to', f'{end:.6f}', '-i', video['decode_path'],
                          '-map', '0:v:0', '-vf', f'fps={fps},scale={width}:{height}:flags=area',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3).astype(np.float32)
    flat = frames.reshape(len(frames), -1)
    # Remove what never changes (rig, canopy, overlays) so the recurring view dominates.
    flat -= flat.mean(0, keepdims=True)
    flat -= flat.mean(1, keepdims=True)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6
    times = start + np.arange(len(frames)) / fps
    return flat, times


def _periods(similarity, fps, min_lag, max_lag, top):
    """Peaks of the mean similarity at each lag, scored against the profile's spread."""
    n = len(similarity)
    lags = np.arange(min_lag, max_lag + 1)
    profile = np.array([np.mean(np.diagonal(similarity, int(lag))) for lag in lags])
    median = float(np.median(profile))
    spread = float(np.median(np.abs(profile - median))) or 1e-6
    peaks = [i for i in range(1, len(profile) - 1)
             if profile[i] >= profile[i-1] and profile[i] >= profile[i+1]]
    ranked = sorted(peaks, key=lambda i: -profile[i])[:top]
    return [dict(period_seconds=round(float(lags[i]) / fps, 3), mean_similarity=round(float(profile[i]), 4),
                 score=round((float(profile[i]) - median) / spread, 2), cycles_in_window=round(n / float(lags[i]), 2))
            for i in ranked], profile, lags


def _align(similarity, period, phases):
    """Shift whole cycles: each cycle's start is chained from the previous one (following
    speed drift) and chosen to best match cycle 0 across all phases at once, so phases
    stay ordered and cycles never overlap.
    """
    n = len(similarity)
    window = max(1, int(round(0.2 * period)))
    offsets = [int(round(p * period / phases)) for p in range(phases)]
    rows, start = [[dict(sample=o, similarity=1.0) for o in offsets]], 0
    while True:
        predicted = int(round(start + period))
        candidates = range(max(start + 1, predicted - window), min(n - 1, predicted + window) + 1)
        def fit(s):
            pairs = [(o, s + o) for o in offsets if s + o < n]
            return np.mean([similarity[o, t] for o, t in pairs]) if pairs else -np.inf
        if predicted >= n or not candidates:
            return rows
        start = max(candidates, key=fit)
        if fit(start) < MIN_CYCLE_FIT:
            return rows  # No recognizable repeat of cycle 0 here (e.g. a clipped final pass).
        rows.append([dict(sample=start + o, similarity=round(float(similarity[o, start + o]), 3))
                     if start + o < n else None for o in offsets])


def _decode(inspector, video, indices, roi, tile_width):
    with tempfile.TemporaryDirectory(prefix='video-mcp-') as tmp:
        select = '+'.join(f'eq(n\\,{i})' for i in indices)
        inspector._run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-protocol_whitelist', 'file,pipe',
                        '-noautorotate', '-i', video['decode_path'], '-map', '0:v:0', '-vf', f'select={select}',
                        '-vsync', '0', '-frames:v', str(len(indices)), str(Path(tmp) / '%03d.png')])
        files = sorted(Path(tmp).glob('*.png'))
        if len(files) != len(indices):
            raise ValueError('Decoder returned an unexpected frame count')
        tiles = {}
        for index, file in zip(indices, files):
            with Image.open(file) as raw:
                tile = raw.convert('RGB').crop(tuple(roi))
            tile.thumbnail((tile_width, tile_width), Image.Resampling.LANCZOS)
            tiles[index] = tile
        return tiles


def inspect_periodicity(inspector, video_path, start_seconds=0, end_seconds=None, sample_fps=4,
                        roi=None, min_period_seconds=1, max_period_seconds=None, phases=4, tile_width=160):
    video = inspector._load(video_path)
    elapsed = video['elapsed']
    end = elapsed[-1] if end_seconds is None else end_seconds
    if not (math.isfinite(start_seconds) and math.isfinite(end) and 0 <= start_seconds < end <= video['duration_seconds']):
        raise ValueError('Expected 0 <= start_seconds < end_seconds <= duration')
    if not 0.5 <= sample_fps <= 10:
        raise ValueError('sample_fps must be 0.5..10')
    if not 2 <= phases <= 8 or not 96 <= tile_width <= 240:
        raise ValueError('phases must be 2..8 and tile_width 96..240')
    crop = [0, 0, video['width'], video['height']] if roi is None else list(roi)
    if len(crop) != 4 or not (0 <= crop[0] < crop[2] <= video['width'] and 0 <= crop[1] < crop[3] <= video['height']):
        raise ValueError('roi must be [left, top, right, bottom] inside the encoded frame')
    fps = min(sample_fps, MAX_SAMPLES / (end - start_seconds))
    # The ROI crops rendered tiles only; similarity uses the whole frame as a stable view signature.
    flat, times = _descriptors(inspector, video, start_seconds, end, fps)
    n = len(flat)
    max_period = (end - start_seconds) / 2 if max_period_seconds is None else max_period_seconds
    min_lag, max_lag = max(1, int(round(min_period_seconds * fps))), int(max_period * fps)
    if n < 8 or max_lag <= min_lag:
        raise ValueError('Interval too short for at least two cycles of the requested period range')
    similarity = flat @ flat.T
    candidates, profile, lags = _periods(similarity, fps, min_lag, max_lag, top=3)
    # Multiples of the true period score almost as high: take the shortest near-best peak.
    best = min((c for c in candidates if c['score'] >= 0.8 * candidates[0]['score']),
               key=lambda c: c['period_seconds']) if candidates else None
    # Score is the peak's distance from the lag profile's median in robust spread units;
    # an absolute similarity floor rejects tiny peaks in flat profiles (e.g. noise).
    verdict = ('none' if best is None or best['score'] < 3 or best['mean_similarity'] < 0.15 else
               'clear' if best['score'] >= 5 and best['mean_similarity'] >= 0.2 and best['cycles_in_window'] >= 2
               else 'weak')
    base = dict(video_path=video['path'], interval_seconds=[start_seconds, round(end, 3)],
                sample_fps=round(fps, 3), period_candidates=candidates, verdict=verdict, limitation=LIMITATION)
    if verdict == 'none':
        return dict(base, note='No recurring view in this period range; treat the footage as non-periodic.'), None
    period = best['period_seconds'] * fps
    rows = _align(similarity, period, phases)

    def source_index(t):
        i = bisect.bisect_left(elapsed, t)
        return min(range(max(0, i - 1), min(len(elapsed), i + 1)), key=lambda j: abs(elapsed[j] - t))

    table, indices = [], set()
    for cycle, row in enumerate(rows):
        cells = []
        for phase, cell in enumerate(row):
            if cell is None:
                cells.append(None)
                continue
            index = source_index(float(times[cell['sample']]))
            indices.add(index)
            cells.append(dict(phase=phase, frame_index=index, seconds=round(elapsed[index], 3),
                              similarity_to_cycle0=cell['similarity']))
        table.append(dict(cycle=cycle, cells=cells))
    tiles = _decode(inspector, video, sorted(indices), crop, tile_width)
    cell_w = max(t.width for t in tiles.values())
    cell_h = max(t.height for t in tiles.values()) + 16
    sheet = Image.new('RGB', (phases * cell_w + 60, len(table) * cell_h + 18), '#161616')
    draw = ImageDraw.Draw(sheet)
    for phase in range(phases):
        draw.text((60 + phase * cell_w + 4, 3), f'phase {phase}/{phases}', fill='#9cf')
    mapping, placed = [], set()
    for row in table:
        y = 18 + row['cycle'] * cell_h
        draw.text((4, y + cell_h // 2), f"cycle {row['cycle']}", fill='#9cf')
        for cell in row['cells']:
            if cell is None:
                continue
            x = 60 + cell['phase'] * cell_w
            tile = tiles[cell['frame_index']]
            draw.text((x + 4, y + 2), f"f{cell['frame_index']} {cell['seconds']:.2f}s", fill='white')
            sheet.paste(tile, (x, y + 16))
            if cell['frame_index'] not in placed:
                placed.add(cell['frame_index'])
                mapping.append(dict(frame_index=cell['frame_index'], seconds=elapsed[cell['frame_index']],
                                    source_pts_seconds=video['pts'][cell['frame_index']], roi=crop,
                                    rendered_width=tile.width, rendered_height=tile.height,
                                    sheet_image_box=[x, y + 16, x + tile.width, y + 16 + tile.height]))
    buffer = io.BytesIO()
    sheet.save(buffer, format='JPEG', quality=90)
    metadata = dict(base, coordinate_system=video['coordinate_system'],
                    chosen_period_seconds=best['period_seconds'], cycles=table, frames=mapping,
                    note=('Rows are cycles and columns are phases of the chosen period: each column shows '
                          'the same view on successive passes. For counts over repeated passes, apply one '
                          'criterion to every cycle, then check partial first/last cycles at the clip edges.'))
    return metadata, buffer.getvalue()
