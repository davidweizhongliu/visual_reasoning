"""v4 answer stage: tools the build stage built and validated for this question, callable by the answering agent on
the spans it chooses (with its own parameters and specialist inputs). Runs use the same no-network sandbox as the
build stage. Every tool validated as useful must be run and its output inspected, or dismissed with a reason."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import uuid

BUILD_TOOLS = Path(__file__).resolve().parents[1] / 'video_mcp_build_v1'
if str(BUILD_TOOLS) not in sys.path:
    sys.path.append(str(BUILD_TOOLS))
import measure  # noqa: E402
from prediction_overlay import render_predictions  # noqa: E402
from sam3_jobs import write_json  # noqa: E402
from video import VideoInspector  # noqa: E402
from video_evidence import EvidenceLedger, artifact_path  # noqa: E402

MANIFEST = 'built_tools.json'
RUNS = 'built_tool_runs.json'
DISMISSALS = 'built_tool_dismissals.json'
SERIES_PAGE = 400     # response sizes per query page; every page is reachable through the next_* offsets
EVENTS_PAGE = 200


def sha256(path):
    return measure.sha256_file(path)


def stage(row, workspace):
    """Copy validated tools of a handoff row into the answering workspace; returns the manifest."""
    workspace = Path(workspace)
    staged = []
    for t in row.get('built_tools', []):
        if t.get('status') != 'validated':
            continue
        source = Path(t['results_path']) / 'script.py'
        if sha256(source) != t['script_sha256']:
            raise ValueError('Built tool provenance mismatch for ' + t['spec_id'])
        tool_id = 'B' + hashlib.sha256((row['key'] + t['spec_id'] + t['script_sha256']).encode()).hexdigest()[:15]
        relative = f'built_tools/{tool_id}'
        destination = artifact_path(workspace, relative); destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination / 'script.py')
        staged.append(dict(tool_id=tool_id, spec=t['spec'], verdict=t['verdict'], requirement_id=t['requirement_id'],
                           description=t['tool']['description'], parameters=t['tool']['parameters'],
                           default_params=t['tool']['default_params'], input_kinds=t['tool']['input_kinds'],
                           limitations=t.get('limitations', ''), validated_on=t.get('validated_on'),
                           validation=dict(frame_checks=len(t.get('frame_checks', [])),
                                           transformation_tests=[{k: x.get(k) for k in ('transform', 'relation', 'passed')}
                                                                 for x in t.get('transformation_tests', [])]),
                           script_path=relative + '/script.py', script_sha256=t['script_sha256']))
    manifest = dict(schema_version=1, source_sha256=row['source_sha256'], tools=staged,
                    not_built=[dict(spec=t['spec'], reason=t.get('reason', '')) for t in row.get('built_tools', [])
                               if t.get('status') != 'validated'])
    write_json(workspace / MANIFEST, manifest)
    return manifest


def _read(workspace, name, default):
    path = artifact_path(workspace, name)
    return json.loads(path.read_text()) if path.exists() else default


class BuiltTools:
    def __init__(self, workspace, inspector=None, evidence=None):
        self.workspace = Path(workspace)
        self.inspector = inspector or VideoInspector(self.workspace)
        self.evidence = evidence or EvidenceLedger(self.inspector)

    def manifest(self):
        return _read(self.workspace, MANIFEST, dict(tools=[], not_built=[]))

    def tool(self, tool_id):
        t = next((t for t in self.manifest()['tools'] if t['tool_id'] == tool_id), None)
        if not t:
            raise ValueError('Unknown tool_id; see built_tool_list')
        if sha256(artifact_path(self.workspace, t['script_path'])) != t['script_sha256']:
            raise ValueError('Staged tool script changed')
        return t

    def list(self):
        dismissed = _read(self.workspace, DISMISSALS, {})
        runs = _read(self.workspace, RUNS, {})
        return dict(tools=[dict({k: t[k] for k in ('tool_id', 'spec', 'description', 'parameters', 'default_params',
                                                   'input_kinds', 'verdict', 'limitations', 'validation', 'validated_on')},
                                runs=[r for r, v in runs.items() if v['tool_id'] == t['tool_id']],
                                dismissed=t['tool_id'] in dismissed) for t in self.manifest()['tools']],
                    not_built=self.manifest().get('not_built', []),
                    note='Built and validated for this question on the span shown in validated_on. Outputs on other '
                         'spans are new measurements: inspect them against frames before relying on them.')

    def run(self, video_path, tool_id, start_frame=None, end_frame=None, params=None, inputs=None):
        t = self.tool(tool_id)
        video = self.inspector._load(video_path)
        info = dict(width=video['width'], height=video['height'], frame_count=video['frame_count'],
                    fps=(len(video['elapsed']) - 1) / video['elapsed'][-1] if video['elapsed'][-1] > 0 else 25.0)
        first, last = measure.check_span(info, start_frame, end_frame)
        merged = dict(t['default_params'], **(params or {}))
        resolved = measure.resolve_inputs(self.workspace, inputs)
        kinds = [k for k, _, _ in resolved]
        if sorted(kinds) != sorted(t['input_kinds']):
            raise ValueError(f'This tool takes specialist inputs of kinds {t["input_kinds"]}; got {kinds}. '
                             'Run the specialist on the same video and span first, then pass its results.')
        run_id = 'U' + uuid.uuid4().hex[:10]
        run_dir = artifact_path(self.workspace, f'built_tool_runs/{run_id}')
        code = artifact_path(self.workspace, t['script_path']).read_text()
        rc, _, stderr, seconds, out = measure.execute(code, merged, Path(video['path']), run_dir, start_frame,
                                                      end_frame, resolved)
        result = dict(run_id=run_id, tool_id=tool_id, video_path=video_path, start_frame=first, end_frame=last,
                      params=merged, inputs=inputs or [], seconds=seconds)
        if rc != 0:
            return dict(result, status='failed', stderr_tail=(stderr or '')[-2000:])
        try:
            value = measure.check_output(out, info['frame_count'])
        except (ValueError, json.JSONDecodeError) as exc:
            return dict(result, status='invalid_output', error=str(exc))
        result.update(status='ok', output_sha256=sha256(out))
        runs = _read(self.workspace, RUNS, {}); runs[run_id] = result
        write_json(artifact_path(self.workspace, RUNS), runs)
        return dict(result, output_description=value['output_description'], records=len(value.get('records', [])),
                    series=sorted(value.get('series', {})), events=len(value.get('events', [])), summary=value.get('summary'),
                    note='Inspect this output against frames (built_tool_inspect) before relying on it.')

    def output(self, run_id):
        run = _read(self.workspace, RUNS, {}).get(run_id)
        if not run:
            raise ValueError('Unknown run_id; see built_tool_run results')
        path = artifact_path(self.workspace, f'built_tool_runs/{run_id}') / 'out' / 'measurement.json'
        if sha256(path) != run['output_sha256']:
            raise ValueError('Tool output changed after the run')
        return run, json.loads(path.read_text())

    def query(self, run_id, start_frame=0, end_frame=None, offset=0, limit=30, series_offset=0, events_offset=0):
        run, value = self.output(run_id)
        end_frame = run['end_frame'] if end_frame is None else end_frame
        if not 1 <= int(limit) <= 100 or any(type(o) is not int or o < 0 for o in (offset, series_offset, events_offset)):
            raise ValueError('Use offsets >= 0 and limit 1..100')
        inside = lambda f: start_frame <= f <= end_frame
        records = [r for r in value.get('records', []) if inside(r['frame_index'])]
        page = records[offset:offset + limit]
        while len(json.dumps(page)) > 20000 and len(page) > 1:
            page.pop()
        series_all = {k: [p for p in v if inside(p[0])] for k, v in value.get('series', {}).items()}
        longest = max((len(v) for v in series_all.values()), default=0)
        events_all = [e for e in value.get('events', []) if inside(e['frame_index'])]
        return dict(run_id=run_id, video_path=run['video_path'], output_description=value['output_description'],
                    records=page, matching_records=len(records),
                    next_offset=offset + len(page) if offset + len(page) < len(records) else None,
                    series={k: v[series_offset:series_offset + SERIES_PAGE] for k, v in series_all.items()},
                    next_series_offset=series_offset + SERIES_PAGE if series_offset + SERIES_PAGE < longest else None,
                    events=events_all[events_offset:events_offset + EVENTS_PAGE], matching_events=len(events_all),
                    next_events_offset=events_offset + EVENTS_PAGE if events_offset + EVENTS_PAGE < len(events_all) else None,
                    summary=value.get('summary'), note='Measured values only; querying creates no observation.')

    def inspect(self, run_id, frame_indices, roi=None, zoom=2):
        run, value = self.output(run_id)
        records = {r['frame_index']: r for r in value.get('records', [])}
        missing = [i for i in frame_indices if i not in records]
        if missing:
            raise ValueError(f'No record at frames {missing}; query which frames the run covers')
        metadata, jpeg = render_predictions(self.inspector, run['video_path'], records, frame_indices, roi, zoom)
        metadata.update(run_id=run_id, tool_id=run['tool_id'], records=[records[i] for i in sorted(frame_indices)])
        metadata = self.evidence.register(run['video_path'], 'built_tool_inspect', metadata, jpeg)
        with self.evidence.transaction() as ledger:
            ledger['inspections'][metadata['inspection_id']]['built_tool'] = dict(
                tool_id=run['tool_id'], run_id=run_id, output_sha256=run['output_sha256'])
        return metadata, jpeg

    def dismiss(self, tool_id, reason):
        self.tool(tool_id)
        if len(str(reason).strip()) < 20:
            raise ValueError('Give a concrete reason (what the tool does not establish here, or what frames contradict)')
        dismissals = _read(self.workspace, DISMISSALS, {}); dismissals[tool_id] = str(reason)
        write_json(artifact_path(self.workspace, DISMISSALS), dismissals)
        return dict(tool_id=tool_id, dismissed=True)


def audit_built(workspace, source_hash):
    """Hash checks, and: each tool validated as useful was run and inspected, or dismissed."""
    workspace = Path(workspace)
    path = artifact_path(workspace, MANIFEST)
    if not path.exists():
        return dict(tools=0)
    manifest = json.loads(path.read_text())
    if manifest['source_sha256'] != source_hash:
        raise ValueError('Built tool manifest source mismatch')
    ledger_path = artifact_path(workspace, 'video_evidence.json')
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    inspected = {i.get('built_tool', {}).get('tool_id') for i in ledger.get('inspections', {}).values()
                 if i.get('tool') == 'built_tool_inspect'}
    dismissed = _read(workspace, DISMISSALS, {})
    for t in manifest['tools']:
        if sha256(artifact_path(workspace, t['script_path'])) != t['script_sha256']:
            raise ValueError('Built tool script changed: ' + t['tool_id'])
        if t['verdict'] == 'useful' and t['tool_id'] not in inspected and t['tool_id'] not in dismissed:
            raise ValueError(f"Built tool {t['tool_id']} ({t['spec']['what'][:80]}) was validated as useful but was "
                             'neither run and inspected (built_tool_run, built_tool_inspect) nor dismissed with a '
                             'reason (built_tool_dismiss)')
    return dict(tools=len(manifest['tools']), inspected=len(inspected - {None}), dismissed=len(dismissed))


def preserve_built(workspace, trace):
    """Trace copy: tool definitions and, per run, raw/measurement.json and overlays/ sheets of sampled frames."""
    workspace = Path(workspace); trace = Path(trace)
    path = artifact_path(workspace, MANIFEST)
    if not path.exists():
        return None
    folder = trace / 'built_tools'; folder.mkdir(parents=True, exist_ok=True)
    for name in (MANIFEST, RUNS, DISMISSALS):
        if artifact_path(workspace, name).exists():
            shutil.copy2(artifact_path(workspace, name), folder / name)
    for t in json.loads(path.read_text())['tools']:
        target = folder / t['tool_id']; target.mkdir(exist_ok=True)
        shutil.copy2(artifact_path(workspace, t['script_path']), target / 'script.py')
    saved = []
    inspector = VideoInspector(workspace, timeout=900)
    for run_id, run in _read(workspace, RUNS, {}).items():
        raw = folder / 'runs' / run_id / 'raw'; raw.mkdir(parents=True, exist_ok=True)
        source = artifact_path(workspace, f'built_tool_runs/{run_id}') / 'out' / 'measurement.json'
        shutil.copy2(source, raw / 'measurement.json')
        write_json(raw / 'run.json', run)
        overlays = folder / 'runs' / run_id / 'overlays'
        try:
            records = {r['frame_index']: r for r in json.loads(source.read_text()).get('records', [])}
            indices = sorted(records)
            picks = sorted({indices[round(i * (len(indices) - 1) / 15)] for i in range(min(16, len(indices)))})
            overlays.mkdir(exist_ok=True)
            for number, offset in enumerate(range(0, len(picks), 8), 1):
                _, jpeg = render_predictions(inspector, run['video_path'], records, picks[offset:offset + 8])
                (overlays / f'sheet_{number:02d}.jpg').write_bytes(jpeg)
            status = 'complete' if picks else 'no_records'
        except Exception as exc:
            status = 'failed: ' + type(exc).__name__ + ': ' + str(exc)[:300]
        saved.append(dict(run_id=run_id, overlays=status))
    return dict(runs=saved)
