"""Agent-built measurements (v4 build stage): run a measurement script on one video inside a sandbox with no
network, check its output contract, test it under transformations whose effect on the output is known, and gate
the verdict on frame checks and passed tests. Nothing here knows any question or answer.

Script contract: `python3 script.py --video V --out DIR --params P.json [--start-frame S --end-frame E]` writes
DIR/measurement.json:
  {"output_description": str,
   "records": [{"frame_index": int, "status": "ok", "data": {...}}],   # drawn by prediction_overlay
   "series": {name: [[frame_index, number], ...]},                     # optional per-frame values
   "events": [{"frame_index": int, "label": str, ...}],                # optional discrete events
   "summary": {...}}                                                    # optional
`data` uses the overlay field names (box/bbox [x1,y1,x2,y2], point/xy [x,y], keypoints [[x,y],...], line/polyline).
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / 'video_mcp_v2'
if str(V2) not in sys.path:
    sys.path.append(str(V2))
from sam3_jobs import write_json  # noqa: E402

MIN_OUTPUT_BYTES = 20_000_000     # output size scales with the video: at least this, or BYTES_PER_FRAME per frame
BYTES_PER_FRAME = 2_000
MAX_FILES_PER_RUN = 50            # file-count quota protection, independent of video length
MAX_SPAN_SECONDS = 600            # a run covers at most this much video (the SAM3/D4RT budget); long films go by spans
MAX_CODE_BYTES = 200_000
TRANSFORMS = ('mirror_horizontal', 'drop_alternate_frames')
RELATIONS = ('event_count_equal', 'x_mirrored', 'event_frames_halved', 'summary_equal')
VERDICTS = ('useful', 'uncertain', 'unusable')
MIN_FRAME_CHECKS = 3
MIN_FRAME_CHECKS_CHAINED = 5      # tools that take specialist outputs cannot run transformation tests
INPUT_KINDS = ('sam3', 'd4rt', 'external', 'results')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def measure_python(environ=None):
    """The interpreter scripts run under: VR_MEASURE_PYTHON, else the answering agent's own python3 on PATH."""
    environ = os.environ if environ is None else environ
    found = environ.get('VR_MEASURE_PYTHON') or shutil.which('python3', path=environ.get('PATH'))
    if not found:
        raise RuntimeError('No python3 for measurement scripts; set VR_MEASURE_PYTHON')
    # Keep the path as given: a virtual environment's python is a symlink, and only started through that path does it
    # load the environment's packages (resolving it would start the bare base interpreter).
    found = os.path.abspath(found)
    if subprocess.run([found, '-c', 'import numpy, cv2'], capture_output=True, timeout=120).returncode != 0:
        raise RuntimeError(f'{found} cannot import numpy and cv2; set VR_MEASURE_PYTHON to the agent python3')
    return found


def _prefix(python):
    """Every folder the interpreter needs, as the paths it uses: sys.base_prefix and sys.prefix both as given and
    resolved, plus the install folder of each symlink hop from the interpreter path (a virtual environment's python
    links to a base python, possibly through symlinked folders). The sandbox mounts each at that path."""
    out = subprocess.run([python, '-c', 'import sys; print(sys.base_prefix); print(sys.prefix)'],
                         capture_output=True, text=True, timeout=60, check=True).stdout.split()
    dirs = []
    for p in out:
        dirs += [os.path.abspath(p), str(Path(p).resolve())]
    path, seen = os.path.abspath(python), set()
    while path not in seen:
        seen.add(path)
        dirs.append(os.path.dirname(os.path.dirname(path)))       # <prefix>/bin/python -> <prefix>
        if not os.path.islink(path):
            break
        path = os.path.normpath(os.path.join(os.path.dirname(path), os.readlink(path)))
    return [d for d in dict.fromkeys(dirs) if d not in ('/', '')]


def _site_dirs(python):
    """site-packages folders the interpreter normally imports from outside its own prefix (e.g. the user site,
    where the agent's OpenCV may live): mounted read-only at the same path and put on PYTHONPATH."""
    out = subprocess.run([python, '-c', 'import sys\nfor p in sys.path: print(p)'],
                         capture_output=True, text=True, timeout=60, check=True).stdout.split('\n')
    prefixes = _prefix(python)
    dirs = []
    for p in out:
        if p.endswith('site-packages') and Path(p).is_dir():
            real = str(Path(p).resolve())
            if not real.startswith('/usr/') and not any(real.startswith(x + '/') for x in prefixes):
                dirs.append(real)
    return list(dict.fromkeys(dirs))


def resolve_inputs(workspace, inputs):
    """Specialist outputs a script reads: [{kind, results_path} | {kind: 'external', model_id}] -> [(kind, id, dir)].
    Only folders inside this workspace (staged results); nothing else can be mounted."""
    workspace = Path(workspace).resolve()
    resolved = []
    for i, item in enumerate(inputs or []):
        if not isinstance(item, dict) or item.get('kind') not in INPUT_KINDS:
            raise ValueError(f'inputs[{i}] needs kind: one of {", ".join(INPUT_KINDS)}')
        if item['kind'] == 'external':
            manifest = json.loads((workspace / 'external_models.json').read_text())
            model = next((m for m in manifest['models'] if m.get('model_id') == item.get('model_id')), None)
            if not model or not model.get('results_path'):
                raise ValueError(f'inputs[{i}]: unknown model_id or no stored results; see external_model_catalog')
            folder, ident = workspace / model['results_path'], item['model_id']
        else:
            folder, ident = workspace / str(item.get('results_path', '')), str(item.get('results_path', ''))
        folder = folder.resolve()
        if not folder.is_dir() or not folder.is_relative_to(workspace) or any(p.is_symlink() for p in [folder, *folder.parents]):
            raise ValueError(f'inputs[{i}]: results_path must be a results folder inside this workspace')
        resolved.append((item['kind'], ident, folder))
    return resolved


def sandbox_command(python, script, video, out_dir, params, start_frame=None, end_frame=None, inputs_dir=None,
                    inputs=()):
    """bwrap with every namespace unshared (no network) and only a whitelist mounted: system libraries, the
    interpreter's own prefix, the script, the video (read-only), specialist outputs given as inputs (read-only, at
    /job/inputs/<n>, described by /job/inputs/inputs.json) and the output folder. Nothing else exists."""
    mounts = ['--ro-bind', '/usr', '/usr', '--ro-bind', '/bin', '/bin', '--ro-bind', '/lib', '/lib',
              '--ro-bind', '/etc', '/etc']
    if Path('/lib64').exists():
        mounts += ['--ro-bind', '/lib64', '/lib64']
    for prefix in _prefix(python):
        if not prefix.startswith('/usr/') and prefix != '/usr':
            mounts += ['--ro-bind', str(Path(prefix).resolve()), prefix]   # real folder at the path python uses
    sites = _site_dirs(python)
    for site in sites:
        mounts += ['--ro-bind', site, site]
    mounts += ['--ro-bind', str(script), '/job/script.py', '--ro-bind', str(video), '/job/video' + Path(video).suffix,
               '--ro-bind', str(params), '/job/params.json', '--bind', str(out_dir), '/job/out']
    if inputs_dir is not None:
        mounts += ['--ro-bind', str(inputs_dir), '/job/inputs']
        for n, (_, _, folder) in enumerate(inputs):
            mounts += ['--ro-bind', str(folder), f'/job/inputs/{n}']
    argv = ['bwrap', '--die-with-parent', '--unshare-all', '--new-session', *mounts,
            '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--chdir', '/job',
            '--setenv', 'HOME', '/tmp', '--setenv', 'OMP_NUM_THREADS', '4', '--setenv', 'OPENBLAS_NUM_THREADS', '4',
            '--setenv', 'MPLBACKEND', 'Agg', '--setenv', 'PYTHONNOUSERSITE', '1',
            '--setenv', 'PYTHONPATH', ':'.join(sites),
            python, '-s', '/job/script.py', '--video', '/job/video' + Path(video).suffix, '--out', '/job/out',
            '--params', '/job/params.json']
    if start_frame is not None:
        argv += ['--start-frame', str(int(start_frame))]
    if end_frame is not None:
        argv += ['--end-frame', str(int(end_frame))]
    if inputs_dir is not None:
        argv += ['--inputs', '/job/inputs']
    return ['env', '-i', 'PATH=/usr/bin:/bin', *argv]


def execute(code, params, video, run_dir, start_frame=None, end_frame=None, inputs=(), timeout=None):
    """Run a script once in the sandbox; returns (returncode, stdout, stderr, seconds, measurement.json path)."""
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    script = run_dir / 'script.py'; script.write_text(code)
    params_path = run_dir / 'params.json'; write_json(params_path, params)
    out = run_dir / 'out'; out.mkdir(exist_ok=True)
    inputs_dir = None
    if inputs:
        inputs_dir = run_dir / 'inputs'; inputs_dir.mkdir(exist_ok=True)
        for n in range(len(inputs)):
            (inputs_dir / str(n)).mkdir(exist_ok=True)
        write_json(inputs_dir / 'inputs.json', [dict(index=n, kind=k, id=i, path=f'/job/inputs/{n}')
                                                for n, (k, i, _) in enumerate(inputs)])
    argv = sandbox_command(measure_python(), script, video, out, params_path, start_frame, end_frame, inputs_dir, inputs)
    started = time.monotonic()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        code_, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        code_, stdout, stderr = 124, exc.stdout or '', (exc.stderr or '') + '\nStopped at the deadline'
        stdout = stdout.decode(errors='replace') if isinstance(stdout, bytes) else stdout
        stderr = stderr.decode(errors='replace') if isinstance(stderr, bytes) else stderr
    (run_dir / 'stdout.txt').write_text(stdout[-20000:] if isinstance(stdout, str) else '')
    (run_dir / 'stderr.txt').write_text(stderr[-20000:] if isinstance(stderr, str) else '')
    files = [p for p in out.rglob('*') if p.is_file()]
    if len(files) > MAX_FILES_PER_RUN:
        for p in files:
            if p.name != 'measurement.json':
                p.unlink()
        stderr = (stderr or '') + f'\nMore than {MAX_FILES_PER_RUN} output files; extra files were deleted.'
    return code_, stdout, stderr, round(time.monotonic() - started, 1), out / 'measurement.json'


def check_span(info, start_frame, end_frame):
    """Frames in range, and at most MAX_SPAN_SECONDS of video per run; returns (first, last)."""
    n = info['frame_count']
    for v in (start_frame, end_frame):
        if v is not None and (type(v) is not int or not 0 <= v < n):
            raise ValueError(f'Frames must be integers in 0..{n - 1}')
    first = 0 if start_frame is None else start_frame
    last = n - 1 if end_frame is None else end_frame
    if first > last:
        raise ValueError('start_frame must not exceed end_frame')
    budget = int(MAX_SPAN_SECONDS * info['fps'])
    if last - first + 1 > budget:
        raise ValueError(f'A run covers at most {MAX_SPAN_SECONDS} s of video ({budget} frames here); this one '
                         f'covers {last - first + 1} frames. Give start_frame/end_frame for the span needed, '
                         'or run several spans.')
    return first, last


def check_output(path, frame_count):
    """Validate measurement.json against the contract; returns the parsed value."""
    path = Path(path)
    if not path.is_file():
        raise ValueError('The script wrote no out/measurement.json')
    limit = max(MIN_OUTPUT_BYTES, BYTES_PER_FRAME * frame_count)
    if path.stat().st_size > limit:
        raise ValueError(f'measurement.json exceeds {limit} bytes ({BYTES_PER_FRAME} per frame); keep per-frame data compact')
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or not isinstance(value.get('output_description'), str) or not value['output_description'].strip():
        raise ValueError('measurement.json needs a non-empty output_description string')
    records = value.get('records', [])
    if not isinstance(records, list) or len(records) > frame_count:
        raise ValueError('records must be a list with at most one record per frame')
    seen = set()
    for r in records:
        if (not isinstance(r, dict) or type(r.get('frame_index')) is not int or not 0 <= r['frame_index'] < frame_count
                or r.get('status') not in {'ok', 'missing'} or not isinstance(r.get('data', {}), dict)):
            raise ValueError('Each record needs an integer frame_index inside the video, status ok|missing and a data object')
        if r['frame_index'] in seen:
            raise ValueError('One record per frame_index')
        seen.add(r['frame_index'])
    series = value.get('series', {})
    if not isinstance(series, dict):
        raise ValueError('series must map names to [[frame_index, number], ...]')
    for name, rows in series.items():
        if not isinstance(rows, list) or any(not (isinstance(p, list) and len(p) == 2 and type(p[0]) is int
                                                  and 0 <= p[0] < frame_count and isinstance(p[1], (int, float))
                                                  and math.isfinite(p[1])) for p in rows):
            raise ValueError(f'series[{name!r}] must be [[frame_index, finite number], ...] inside the video')
    events = value.get('events', [])
    if not isinstance(events, list) or any(not (isinstance(e, dict) and type(e.get('frame_index')) is int
                                                and 0 <= e['frame_index'] < frame_count) for e in events):
        raise ValueError('events must be [{"frame_index": int, ...}] inside the video')
    # v5: an event may cover a span (a located moment, a shot, a period of activity): end_frame >= frame_index.
    for e in events:
        if 'end_frame' in e and not (type(e['end_frame']) is int and e['frame_index'] <= e['end_frame'] < frame_count):
            raise ValueError('An event end_frame must be an integer from its frame_index to the last frame of the video')
    if not (records or series or events or value.get('summary')):
        raise ValueError('measurement.json is empty: give records, series, events or summary')
    return value


def video_info(video):
    """Size, frame rate and frame count from the shared probe cache (video.py): each video is probed once,
    not reread on every call."""
    from video import VideoInspector
    video = Path(video).resolve()
    v = VideoInspector(video.parent)._load(video.name)
    num, den = (str(v.get('average_frame_rate') or '0/1').split('/') + ['1'])[:2]
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    if not fps > 0:
        fps = (len(v['elapsed']) - 1) / v['elapsed'][-1] if v['elapsed'][-1] > 0 else 25.0
    return dict(width=int(v['width']), height=int(v['height']), fps=fps, frame_count=int(v['frame_count']))


def make_variant(video, kind, folder, start_frame, end_frame, timeout=None):
    """Transformed copy of frames start_frame..end_frame (inclusive; the run's own span), no audio. Only that span
    is encoded; decoding stops after end_frame."""
    if kind not in TRANSFORMS:
        raise ValueError('transform must be one of ' + ', '.join(TRANSFORMS))
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    out = folder / f'{kind}_{start_frame}_{end_frame}.mp4'
    if out.is_file():
        return out
    span = f'select=between(n\\,{start_frame}\\,{end_frame}),setpts=N/FRAME_RATE/TB'
    filters = span + dict(mirror_horizontal=',hflip',
                          drop_alternate_frames=',select=not(mod(n\\,2)),setpts=N/FRAME_RATE/TB')[kind]
    info = video_info(video)
    rate = info['fps'] / 2 if kind == 'drop_alternate_frames' else info['fps']
    tmp = out.with_suffix('.tmp.mp4')
    frames = (end_frame - start_frame + 1 + (1 if kind == 'drop_alternate_frames' else 0)) // (2 if kind == 'drop_alternate_frames' else 1)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(video), '-an', '-vf', filters, '-r', f'{rate:.6f}',
                    '-frames:v', str(frames), '-c:v', 'libx264', '-crf', '12', '-preset', 'veryfast',
                    '-pix_fmt', 'yuv420p', str(tmp)], check=True, timeout=timeout)
    tmp.replace(out)
    return out


def _points(value, field):
    """{frame_index: [x, ...]} for a named point field in records' data (first element of [x, y] pairs)."""
    found = {}
    for r in value.get('records', []):
        v = (r.get('data') or {}).get(field)
        if isinstance(v, list) and len(v) == 2 and all(isinstance(t, (int, float)) for t in v):
            found[r['frame_index']] = [float(v[0])]
        elif isinstance(v, list) and v and all(isinstance(p, list) and len(p) >= 2 for p in v):
            found[r['frame_index']] = sorted(float(p[0]) for p in v)
    if not found:
        raise ValueError(f'No [x, y] values in records[].data[{field!r}]')
    return found


def check_relation(base, variant, relation, frame_count, width, field=None, tolerance=None, offset=0):
    """Compare a run on the original with a run on a transformed copy; returns (passed, measured detail)."""
    if relation not in RELATIONS:
        raise ValueError('relation must be one of ' + ', '.join(RELATIONS))
    if relation == 'event_count_equal':
        a, b = len(base.get('events', [])), len(variant.get('events', []))
        tol = int(tolerance or 0)
        return abs(a - b) <= tol, dict(original_events=a, variant_events=b, tolerance=tol)
    if relation == 'summary_equal':
        if not field:
            raise ValueError('summary_equal needs field (a key of summary)')
        a, b = base.get('summary', {}).get(field), variant.get('summary', {}).get(field)
        if a is None or b is None:
            raise ValueError(f'summary[{field!r}] missing in an output')
        ok = (abs(float(a) - float(b)) <= float(tolerance or 0)) if isinstance(a, (int, float)) else a == b
        return ok, dict(original=a, variant=b, tolerance=tolerance or 0)
    if relation == 'x_mirrored':
        if not field:
            raise ValueError('x_mirrored needs field (a records[].data point field)')
        a, b = _points(base, field), _points(variant, field)
        errors = []
        for f in sorted(f for f in a if f - offset in b):
            mirrored = sorted(width - 1 - x for x in b[f - offset])
            if len(mirrored) == len(a[f]):
                errors += [abs(x - y) for x, y in zip(a[f], mirrored)]
        if len(errors) < 3:
            raise ValueError('Too few frames with the field in both outputs')
        errors.sort(); median = errors[len(errors) // 2]
        need = float(tolerance) if tolerance is not None else max(3.0, 0.01 * width)
        return median <= need, dict(compared_points=len(errors), median_px_error=round(median, 2), allowed_px=need)
    if relation == 'event_frames_halved':
        fa = sorted(e['frame_index'] for e in base.get('events', []))
        fb = sorted(e['frame_index'] for e in variant.get('events', []))
        if len(fa) != len(fb):
            return False, dict(original_events=len(fa), variant_events=len(fb), note='event counts differ')
        tol = float(tolerance) if tolerance is not None else 2.0
        worst = max((abs((x - offset) / 2 - y) for x, y in zip(fa, fb)), default=0.0)
        return worst <= tol, dict(events=len(fa), worst_frame_error=round(worst, 2), allowed_frames=tol)
    raise AssertionError(relation)


class Builder:
    """Per-question build state in workspace/custom_build/: specs, runs, tests, checks, verdicts. What it builds is a
    TOOL (script + parameters + the kinds of specialist inputs it takes) that the answering agent calls later."""

    def __init__(self, workspace, video_name, deadline_epoch=None):
        self.workspace = Path(workspace).resolve()
        self.video_name = video_name
        self.root = self.workspace / 'custom_build'
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / 'state.json'
        self.deadline_epoch = deadline_epoch     # the build stage's deadline; scripts have no other time limit
        self._info = {}

    def remaining(self):
        if self.deadline_epoch is None:
            return None
        left = self.deadline_epoch - time.time()
        if left <= 0:
            raise TimeoutError('The build stage deadline has passed; submit or give up the remaining specs')
        return left

    # -- state -------------------------------------------------------------------------------------
    def state(self):
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        brief = json.loads((self.workspace / 'build_brief.json').read_text())
        return dict(specs={s['spec_id']: s for s in brief['specs']}, runs={}, tests={}, checks={}, verdicts={})

    def save(self, state):
        write_json(self.state_path, state)

    def video(self, video_path=None):
        """A video inside the workspace: the question video, or a segment cut from it."""
        path = (self.workspace / (video_path or self.video_name)).resolve()
        if not path.is_file() or not path.is_relative_to(self.workspace):
            raise ValueError('video_path must be a video inside this workspace (the question video or a segment)')
        return path

    def info(self, video_path=None):
        key = video_path or self.video_name
        if key not in self._info:
            self._info[key] = video_info(self.video(video_path))
        return self._info[key]

    # -- running -----------------------------------------------------------------------------------
    def run(self, spec_id, code, params=None, start_frame=None, end_frame=None, video_path=None, inputs=None):
        state = self.state()
        if spec_id not in state['specs']:
            raise ValueError('Unknown spec_id; see build_brief')
        if not isinstance(code, str) or not code.strip() or len(code.encode()) > MAX_CODE_BYTES:
            raise ValueError(f'code must be a non-empty Python script under {MAX_CODE_BYTES} bytes')
        params = params or {}
        if not isinstance(params, dict):
            raise ValueError('params must be an object (named settings, tuned to this video)')
        info = self.info(video_path)
        first, last = check_span(info, start_frame, end_frame)
        resolved = resolve_inputs(self.workspace, inputs)
        run_id = 'R' + uuid.uuid4().hex[:10]
        code_, stdout, stderr, seconds, out = execute(code, params, self.video(video_path), self.root / 'runs' / run_id,
                                                      start_frame, end_frame, resolved, self.remaining())
        result = dict(run_id=run_id, spec_id=spec_id, returncode=code_, seconds=seconds,
                      video_path=video_path or self.video_name, start_frame=first, end_frame=last,
                      inputs=[dict(kind=k, id=i) for k, i, _ in resolved], input_items=inputs or [],
                      code_sha256=hashlib.sha256(code.encode()).hexdigest(), params=params,
                      stdout_tail=stdout[-1500:] if isinstance(stdout, str) else '',
                      stderr_tail=stderr[-3000:] if isinstance(stderr, str) else '')
        if code_ == 0:
            try:
                value = check_output(out, info['frame_count'])
                result.update(status='ok', output_sha256=sha256_file(out), output_description=value['output_description'],
                              records=len(value.get('records', [])), series=sorted(value.get('series', {})),
                              events=len(value.get('events', [])), summary=value.get('summary'))
            except (ValueError, json.JSONDecodeError) as exc:
                result.update(status='invalid_output', error=str(exc))
        else:
            result.update(status='failed')
        state['runs'][run_id] = {k: v for k, v in result.items() if k not in ('stdout_tail', 'stderr_tail')}
        self.save(state)
        return result

    def output(self, run_id):
        state = self.state()
        run = state['runs'].get(run_id)
        if not run or run.get('status') != 'ok':
            raise ValueError('Unknown run_id or the run did not produce a valid output')
        path = self.root / 'runs' / run_id / 'out' / 'measurement.json'
        if sha256_file(path) != run['output_sha256']:
            raise ValueError('Run output changed after it was recorded')
        return run, json.loads(path.read_text())

    # -- transformation tests ----------------------------------------------------------------------
    def transform_test(self, run_id, transform, relation, field=None, tolerance=None):
        """Rerun the script on a transformed copy of the run's own span and compare with that run."""
        run, base = self.output(run_id)
        if run['inputs']:
            raise ValueError('Transformation tests need specialist outputs for the transformed video, which do not '
                             f'exist: validate a tool that takes inputs with frame checks on at least '
                             f'{MIN_FRAME_CHECKS_CHAINED} frames instead')
        info = self.info(run['video_path'])
        start, end = run['start_frame'], run['end_frame']
        variant = make_variant(self.video(run['video_path']), transform, self.root / 'variants', start, end,
                               timeout=self.remaining())
        code = (self.root / 'runs' / run_id / 'script.py').read_text()
        test_id = 'T' + uuid.uuid4().hex[:10]
        code_, _, stderr, seconds, out = execute(code, run['params'], variant, self.root / 'tests' / test_id,
                                                 timeout=self.remaining())
        detail = dict(test_id=test_id, run_id=run_id, spec_id=run['spec_id'], transform=transform, relation=relation,
                      field=field, tolerance=tolerance, seconds=seconds)
        if code_ != 0:
            detail.update(passed=False, error='script failed on the transformed video: ' + (stderr or '')[-1500:])
        else:
            try:
                vinfo = video_info(variant)
                value = check_output(out, vinfo['frame_count'])
                passed, measured = check_relation(base, value, relation, info['frame_count'], info['width'], field,
                                                  tolerance, offset=start)
                detail.update(passed=bool(passed), measured=measured, span=[start, end])
            except (ValueError, json.JSONDecodeError) as exc:
                detail.update(passed=False, error=str(exc))
        state = self.state(); state['tests'][test_id] = detail; self.save(state)
        return detail

    # -- frame checks and verdict ------------------------------------------------------------------
    def record_check(self, run_id, inspection_id, frame_indices):
        state = self.state()
        state['checks'].setdefault(run_id, {})[inspection_id] = sorted(frame_indices)
        self.save(state)

    def submit(self, spec_id, run_id, verdict, frame_checks, test_ids, limitations='', tool_description='',
               parameters_description=''):
        state = self.state()
        run, _ = self.output(run_id)
        if run['spec_id'] != spec_id:
            raise ValueError('run_id belongs to another spec')
        if verdict not in VERDICTS:
            raise ValueError('verdict must be useful, uncertain or unusable')
        shown = state['checks'].get(run_id, {})
        checks = []
        for c in frame_checks or []:
            if not isinstance(c, dict) or c.get('inspection_id') not in shown or not str(c.get('observation', '')).strip() \
                    or c.get('agrees') not in {True, False}:
                raise ValueError('Each frame check needs an inspection_id from measure_inspect of this run, '
                                 'an observation, and agrees true/false')
            checks.append(dict(inspection_id=c['inspection_id'], frames=shown[c['inspection_id']],
                               observation=str(c['observation']), agrees=c['agrees']))
        frames_checked = {f for c in checks for f in c['frames']}
        tests = []
        for t in test_ids or []:
            detail = state['tests'].get(t)
            if not detail or detail['run_id'] != run_id:
                raise ValueError(f'{t}: not a transformation test of this run')
            tests.append(detail)
        chained = bool(run['inputs'])
        if verdict == 'useful':
            need = MIN_FRAME_CHECKS_CHAINED if chained else MIN_FRAME_CHECKS
            if len(frames_checked) < need or not all(c['agrees'] for c in checks):
                raise ValueError(f'useful needs frame checks covering at least {need} frames, all agreeing'
                                 + (' (a tool taking specialist inputs is validated by frame checks only)' if chained else '')
                                 + '; otherwise submit uncertain or unusable')
            if not chained and (not any(t['passed'] for t in tests) or any(not t['passed'] for t in tests)):
                raise ValueError('useful needs at least one passed transformation test and no failed test cited')
        if verdict == 'uncertain' and not checks:
            raise ValueError('uncertain needs at least one frame check')
        if verdict in {'useful', 'uncertain'} and (len(str(tool_description).strip()) < 20
                                                   or len(str(parameters_description).strip()) < 10):
            raise ValueError('Describe the tool for the answering agent: tool_description (what it computes and '
                             'from which inputs) and parameters_description (what each param and the span mean)')
        info = self.info(run['video_path'])
        record = dict(spec_id=spec_id, run_id=run_id, verdict=verdict, frame_checks=checks,
                      transformation_tests=[{k: t.get(k) for k in ('test_id', 'transform', 'relation', 'field', 'passed', 'measured', 'error')}
                                            for t in tests],
                      limitations=str(limitations), output_sha256=run['output_sha256'], code_sha256=run['code_sha256'],
                      params=run['params'], output_description=run['output_description'],
                      tool=dict(description=str(tool_description), parameters=str(parameters_description),
                                default_params=run['params'], input_kinds=[i['kind'] for i in run['inputs']]),
                      validated_on=dict(video_path=run['video_path'], start_frame=run['start_frame'],
                                        end_frame=run['end_frame'], frame_count=info['frame_count'],
                                        inputs=run['input_items']))
        state['verdicts'][spec_id] = record
        self.save(state)
        return record
