"""Stage explicitly supplied ResTrackNetV2 predictions for their source video."""

import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess

from sam3_stage import file_sha256

ENV_NAMES = ('DEEPSEEK_WASB_SOURCE_VIDEO', 'DEEPSEEK_WASB_CSV', 'DEEPSEEK_WASB_VIDEO')
FIELDS = ['frame', 'time_seconds', 'visible', 'x', 'y', 'blob_area']


def video_metadata(path):
    result = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
         '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames',
         '-of', 'json', str(path)], capture_output=True, text=True, check=True, timeout=60)
    stream = json.loads(result.stdout)['streams'][0]
    return {'width': int(stream['width']), 'height': int(stream['height']),
            'fps': float(Fraction(stream['avg_frame_rate'])),
            'frame_count': int(stream['nb_read_frames'])}


class WasbInputs:
    """The caller explicitly binds predictions to a source; no filename guessing."""

    @classmethod
    def from_environment(cls, env):
        values = [env.get(name, '') for name in ENV_NAMES]
        if not any(values):
            return None
        if not all(values):
            raise ValueError('Set all of ' + ', '.join(ENV_NAMES))
        return cls(*(Path(value) for value in values))

    def __init__(self, source, csv_path, annotated_video):
        self.source = source.resolve(strict=True)
        self.files = {'ball.csv': csv_path.resolve(strict=True),
                      'annotated.mp4': annotated_video.resolve(strict=True)}
        self.source_sha256 = file_sha256(self.source)
        self.hashes = {name: file_sha256(path) for name, path in self.files.items()}
        self.metadata = video_metadata(self.source)
        annotated = video_metadata(self.files['annotated.mp4'])
        if self.metadata != annotated:
            raise ValueError('WASB annotated video must match source dimensions, FPS, and frame count')
        if self.metadata['fps'] <= 0 or self.metadata['frame_count'] <= 0:
            raise ValueError('Source video must have positive FPS and frame count')
        with self.files['ball.csv'].open(newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != FIELDS:
                raise ValueError('WASB CSV must have columns: ' + ','.join(FIELDS))
            rows = list(reader)
        if len(rows) != self.metadata['frame_count']:
            raise ValueError('WASB CSV must contain one row per source frame')
        for index, row in enumerate(rows):
            if int(row['frame']) != index or row['visible'] not in {'0', '1'}:
                raise ValueError('Invalid WASB CSV frame numbering or visibility')
            timestamp = float(row['time_seconds'])
            if not math.isfinite(timestamp) or abs(timestamp - index / self.metadata['fps']) > 0.001:
                raise ValueError('WASB CSV timestamps do not match source frames')
            if row['visible'] == '1':
                if not all(math.isfinite(float(row[key])) for key in ('x', 'y')) or int(row['blob_area']) <= 0:
                    raise ValueError('Invalid WASB detection coordinates or area')
            elif row['x'] or row['y'] or int(row['blob_area']) != 0:
                raise ValueError('Missing WASB detections must have blank coordinates and zero area')

    def stage(self, source, workdir, trace_dir):
        """Copy inputs and provenance to the workspace and durable trace before calls."""
        if file_sha256(source) != self.source_sha256:
            raise ValueError('WASB inputs do not match this evaluation source video')
        destination = workdir / 'wasb_results'
        destination.mkdir()
        manifest = {
            'model': 'ResTrackNetV2', 'source_video': source.name,
            'source_sha256': self.source_sha256, 'video': self.metadata,
            'binding': 'Source and predictions explicitly supplied by the caller; timeline validated.',
            'files': {name: {'path': f'wasb_results/{name}', 'sha256': digest}
                      for name, digest in self.hashes.items()},
            'coordinates': 'Original source pixels, top-left origin; zero-based frames.',
            'limitations': 'Model predictions, not ground truth. Missing detections do not establish absence. '
                           'Blob area is in heatmap pixels, not confidence. No trajectory interpolation.',
        }
        for name, path in self.files.items():
            copied = destination / name
            shutil.copy2(path, copied)
            if file_sha256(copied) != self.hashes[name]:
                raise ValueError('WASB inputs changed after validation')
        (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        shutil.copytree(destination, trace_dir / 'wasb_results')
        return manifest


def add_wasb_prompt(prompt, manifest):
    if manifest is None:
        return prompt
    description = (
        'Supplemental ResTrackNetV2 ball-detection predictions for this source video are provided '
        'in your working directory. These supplied model outputs are permitted analysis inputs:\n'
        '- wasb_results/ball.csv: read with the file/shell tools; columns are frame, time_seconds, '
        'visible, x, y, blob_area. Frames are zero-based; coordinates are original-video pixels. '
        'visible=0 means no detection, with blank coordinates. Blob area is not confidence.\n'
        '- wasb_results/annotated.mp4: the same frame timeline and dimensions, with predicted ball '
        'positions circled in red. Inspect with mcp__video__video_frames using this path.\n'
        '- wasb_results/manifest.json: input hashes, video metadata, and conventions.\n'
        'Use these predictions to guide inspection if helpful. They may miss the ball or mark another '
        'object; gaps do not establish absence or contact. Verify event and identity claims against '
        'the original video. Keep evidence records/reviews tied to the original source video and '
        'cite inspections of its clean frames; annotated-video inspections have their own source '
        'identity and cannot substitute for original-source inspection IDs. No interpolation or '
        'contact labels are supplied.'
    )
    marker = 'End your reply with a final line in exactly this form, nothing after it:'
    if marker not in prompt:
        raise ValueError('answer contract marker missing from prompt')
    return prompt.replace(marker, description + '\n\n' + marker, 1)
