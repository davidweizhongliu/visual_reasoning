"""Question-scoped external-model outputs with immutable provenance and source inspection."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import shared
from model_builder_worker import validate_predictions
from prediction_overlay import compact_predictions, render_overlay_video, render_predictions
from sam3_stage import file_sha256
from sam3_jobs import write_json
from video import VideoInspector
from video_evidence import EvidenceLedger, artifact_path

GUIDANCE = '''External model measurements from the completed research/acquisition/inference
stages are available through external_model_catalog, external_model_query and
external_model_inspect. Read the catalog before choosing tools. It identifies the
exact model/checkpoint, its output fields, frame coverage, sampled validation and
limitations. Query predictions to locate useful windows, then inspect them:
external_model_inspect shows each frame clean beside the same frame with the
predictions drawn on it (boxes, points, skeletons, lines; one colour per model track
id, which may switch between bodies). It registers ordinary inspection IDs for
record_observation and the event ledger. State what the model predicts separately
from what the source pixels establish. Previous useful/uncertain/unusable ratings
are fallible assessments; uncertain predictions may still guide inspection, while
unusable outputs remain listed with their limitations and are disabled as evidence.
Missing detections, proximity or direction changes do not by themselves prove that
an event did or did not occur. These are additional measurements, not answer keys.
Use the normal inclusion/boundary rules and best-supported reasoning, including
explicit uncertainty when appropriate. External-model use is optional; no lower
count, exclusion or abstention is required by a model's validation status.
Stored predictions may cover only the short validation window run during
integration (each catalog entry's coverage). To measure the span the question needs,
or to sample more densely, external_model_submit runs an already prepared model on a
source-frame interval and frame_step you choose. It reuses the exact checkpoint, adapter
and installed environment (host GPU first, else Slurm). Read the returned
request status; external_model_status can wait without repeated API calls. Wait
for every requested job to finish or fail before answering. Completed reruns return
a new model_id for the same query/inspect tools; inspect their actual frames before
using them as evidence. Reruns do not discover models or change adapter code.
To count actions by one person (strikes, throws, touches, steps) when a pose model
(COCO skeletons) is listed, start with external_model_actor_series: give a point on the
person at a frame where they stand apart, and it tracks them with SAM3, binds each frame's
skeleton to them (pose ids that switch between bodies, merged boxes and missed wrists are
handled: misses become gap candidates) and plots wrist reach over the whole interval with
peak and gap candidates. A validation note about merged boxes or low scores does not make
this route unusable. View every candidate with external_model_actor_sheet and give it a
verdict with external_model_actor_review; a candidate can hold several actions or none.
Track the other people involved with SAM3 too and pass them as other_tracks, so each
person is tinted in their own colour under the white skeletons; external_model_identity_view
shows any window that way. Whose limb moves is read from the tint under it: another person
acting at the same moment does not make an action theirs, and a long stretch summarised as
"guarding" or "turned away" still needs each candidate inside it checked.
Frame-by-frame inspection checks candidates; it does not replace reviewing them.
'''


def question_key(question):
    return hashlib.sha256((question['video_path'] + '::' + question['question']).encode()).hexdigest()


def regular(path):
    path = Path(path)
    if any(p.is_symlink() for p in [path, *path.parents]) or not path.is_file():
        raise ValueError('Expected a regular artifact without symlinks: ' + str(path))
    return path


def read_json(path):
    return json.loads(regular(path).read_text())


class ExternalResultsIndex:
    def __init__(self, path):
        self.path = Path(path).resolve()
        if self.path.is_dir(): self.path /= 'inference.json'
        if not self.path.is_file():
            raise ValueError('Inference report is not available yet; wait for the current inference stage: ' + str(self.path))
        rows = read_json(self.path)
        if not isinstance(rows, list): raise ValueError('Expected question-organized inference.json or pipeline handoff.json')
        self.rows = {}
        for row in rows:
            key = row.get('key', '')
            if not re.fullmatch('[0-9a-f]{64}', key) or key in self.rows:
                raise ValueError('External report contains invalid or duplicate question keys')
            if row.get('status') not in {'complete', 'blocked', 'not_needed', 'no_model_selected'}:
                raise ValueError('External inference is unfinished for question ' + str(row.get('index')))
            self.rows[key] = row
        self.report_sha256 = file_sha256(self.path)

    def _model(self, row, model):
        if model.get('status') == 'blocked':
            return dict(model=model['model'], checkpoint=model.get('checkpoint'), status='blocked',
                reason=model['reason'], next_action=model.get('next_action', '')), None
        if model.get('status') != 'inferred': raise ValueError('Model has no completed inference or explicit blocker')
        validation = model['validation']
        if validation.get('verdict') not in {'useful', 'uncertain', 'unusable'}:
            raise ValueError('Model is missing sampled validation')
        root = Path(model['results_path'])
        prediction = regular(root / 'predictions.json')
        manifest = read_json(root / 'manifest.json')
        build = read_json(root / 'build_manifest.json')
        if (manifest.get('status') != 'complete' or manifest['source_sha256'] != row['source_sha256']
                or model['source_sha256'] != row['source_sha256']
                or file_sha256(prediction) != model['predictions_sha256']
                or manifest['predictions_sha256'] != model['predictions_sha256']
                or validation['predictions_sha256'] != model['predictions_sha256']):
            raise ValueError('External model prediction/source provenance mismatch')
        if file_sha256(root / 'build_manifest.json') != manifest['build_manifest_sha256']:
            raise ValueError('External model build manifest changed')
        if build['repositories'] != manifest['repositories']:
            raise ValueError('External model repository provenance mismatch')
        repository = next((r for r in manifest['repositories'] if r['repository_id'] == model['repository_id']), None)
        if not repository or repository['repo_id'] != model['model']:
            raise ValueError('Model name does not match its pinned repository')
        workspace = Path(row['trace_dir']) / 'workspace'
        requests = read_json(workspace / 'model_builder_requests.json')['requests']
        request = next((r for r in requests if r['request_id'] == validation['request_id']), None)
        if request is None: raise ValueError('Inference request provenance is missing')
        parameters = request['parameters']
        if (parameters.get('plan_sha256') != manifest['plan_sha256']
                or parameters.get('source_sha256') != row['source_sha256']
                or parameters.get('selected_repository_id') != model['repository_id']
                or parameters.get('checkpoint') != model['checkpoint']
                or build['adapter_sha256'] != request['adapter_sha256']
                or parameters.get('cached_artifacts') != manifest.get('cached_artifacts')
                or parameters.get('cached_artifacts') != build.get('cached_artifacts')):
            raise ValueError('External output differs from its submitted adapter/checkpoint plan')
        value = read_json(prediction)
        if not parameters.get('prediction_contract'): raise ValueError('Missing frame-output contract')
        validate_predictions(value, parameters)
        files = {name:file_sha256(regular(root / name)) for name in
                 ('predictions.json','manifest.json','build_manifest.json')}
        model_id = 'M' + hashlib.sha256((model['repository_id'] + ':' + manifest['plan_sha256']).encode()).hexdigest()[:20]
        record = dict(model_id=model_id, model=model['model'], repository=repository,
            checkpoint=model['checkpoint'], status='available' if validation['verdict'] != 'unusable' else 'unusable',
            validation={k:validation[k] for k in ('verdict','observations','limitations')},
            output_description=value['output_description'], record_count=len(value['records']),
            start_frame=parameters['start_frame'], end_frame=parameters['end_frame'], frame_step=parameters['frame_step'],
            files_sha256=files, source_sha256=row['source_sha256'],
            request_id=validation['request_id'], plan_sha256=manifest['plan_sha256'])
        return record, root

    def validate(self, question, source):
        row = self.rows[question_key(question)]
        if file_sha256(source) != row['source_sha256']:
            raise ValueError('External report belongs to a different source video')
        return [self._model(row, model) for model in row.get('models', [])]

    def stage(self, question, source, workspace):
        workspace = Path(workspace)
        row = self.rows[question_key(question)]
        models = []
        for record, root in self.validate(question, source):
            if root is not None:
                relative = 'external_model_results/' + record['model_id']
                destination = artifact_path(workspace, relative); destination.mkdir(parents=True, exist_ok=True)
                for name, expected in record['files_sha256'].items():
                    shutil.copy2(regular(root / name), destination / name)
                    if file_sha256(destination / name) != expected: raise ValueError('External result changed during staging')
                record['results_path'] = relative
            models.append(record)
        manifest = dict(schema_version=1, question_key=question_key(question), source_sha256=row['source_sha256'],
            source_report_sha256=self.report_sha256, status=row['status'], models=models,
            requirements=row.get('requirements', []), remaining_gaps=row.get('remaining_gaps', []))
        from reruns import stage_recipes
        if row.get('trace_dir'):
            manifest['recipes_sha256'] = stage_recipes(Path(row['trace_dir'])/'workspace',workspace,models)
        write_json(workspace / 'external_models.json', manifest)
        # v4: tools the build stage built and validated, staged beside the external models.
        from built_tools import stage as stage_built
        manifest['built_tools'] = [t['tool_id'] for t in stage_built(row, workspace)['tools']]
        return manifest


def coverage(model, frames):
    """Which source frames a stored result covers, stated so a partial window is not mistaken for the video."""
    if 'start_frame' not in model: return {}
    span = (model['start_frame'], model['end_frame'], model['frame_step'])
    whole = span[0] == 0 and span[1] == frames - 1 and span[2] == 1
    return dict(coverage=f"frames {span[0]}-{span[1]} every {span[2]} of {frames} source frames"
                + ('' if whole else '; other frames have no predictions until external_model_submit runs them'))


class ExternalModels:
    def __init__(self, workspace):
        self.workspace = Path(workspace)
        self.inspector = VideoInspector(self.workspace)
        self.evidence = EvidenceLedger(self.inspector)

    def manifest(self, video_path):
        manifest = read_json(artifact_path(self.workspace, 'external_models.json'))
        _, source_hash = self.evidence.source(video_path)
        if source_hash != manifest['source_sha256']: raise ValueError('External predictions do not match this video')
        return manifest

    def catalog(self, video_path):
        manifest = self.manifest(video_path)
        recipes = {}
        recipe_path = self.workspace/'external_model_recipes.json'
        if manifest.get('recipes_sha256') and file_sha256(recipe_path) == manifest['recipes_sha256']:
            recipes = read_json(recipe_path)['recipes']
        requests_path = self.workspace/'model_builder_requests.json'
        requests = read_json(requests_path)['requests'] if requests_path.exists() else []
        frames = self.inspector.info(video_path)['frame_count']
        return dict(status=manifest['status'], models=[dict(m,rerun_available=m.get('prepared_model_id',m.get('model_id')) in recipes,
                **coverage(m, frames)) for m in manifest['models']],
            rerun_requests=[dict(request_id=r['request_id'],status=r['status'],model_id=r['prepared_model_id'],
                **{k:r['parameters'][k] for k in ('start_frame','end_frame','frame_step')})
                for r in requests if r.get('prepared_model_id')],
            requirements=manifest['requirements'], remaining_gaps=manifest['remaining_gaps'],
            guidance='' if os.environ.get('VR_MINIMAL_GUIDANCE') == '1' else GUIDANCE)

    def result(self, video_path, model_id):
        manifest = self.manifest(video_path)
        model = next((m for m in manifest['models'] if m.get('model_id') == model_id), None)
        if not model: raise ValueError('Unknown model_id; use external_model_catalog')
        if model['status'] != 'available': raise ValueError('Model was assessed unusable; inspect source video with normal tools')
        root = artifact_path(self.workspace, model['results_path'])
        for name, expected in model['files_sha256'].items():
            if file_sha256(regular(root / name)) != expected: raise ValueError('Staged external result changed')
        return model, read_json(root / 'predictions.json')

    def query(self, video_path, model_id, start_frame=0, end_frame=None, offset=0, limit=30):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError('Use offset >= 0 and limit 1..100')
        n = self.inspector.info(video_path)['frame_count']
        end_frame = n - 1 if end_frame is None else end_frame
        if not 0 <= start_frame <= end_frame < n: raise ValueError('Invalid source-frame interval')
        model, value = self.result(video_path, model_id)
        records = [r for r in value['records'] if start_frame <= r['frame_index'] <= end_frame]
        page = records[offset:offset+limit]
        while len(json.dumps(page)) > 24000 and len(page) > 1: page.pop()
        if len(json.dumps(page)) > 24000: raise ValueError('Prediction record exceeds the response limit')
        return dict(model_id=model_id, model=model['model'], output_description=value['output_description'],
            matching_records=len(records), records=page, frame_step=model['frame_step'],
            next_offset=offset+len(page) if offset+len(page) < len(records) else None,
            note='Model predictions only. Querying numbers creates no source observation or event.')

    def skeletons(self, video_path, model_id):
        """COCO-17 skeletons per frame (adapter overlay, else derived from keypoint fields)."""
        from prediction_overlay import overlay_for
        model, value = self.result(video_path, model_id)
        video = self.inspector._load(video_path)
        found = {}
        for record in value['records']:
            items, _, _ = overlay_for(record, video['width'], video['height'])
            people = [i['points'] for i in items if i['kind'] == 'keypoints' and len(i['points']) == 17]
            found[record['frame_index']] = people
        if not any(found.values()):
            raise ValueError('This model has no 17-keypoint (COCO) skeletons; actor series needs a pose model')
        return found

    def inspect(self, video_path, model_id, frame_indices, roi=None, zoom=2):
        if not 1 <= len(frame_indices) <= 8 or len(set(frame_indices)) != len(frame_indices):
            raise ValueError('Use 1..8 distinct source-frame indices')
        model, value = self.result(video_path, model_id)
        records = {r['frame_index']:r for r in value['records']}
        if any(i not in records for i in frame_indices): raise ValueError('Requested frame has no inference record; no interpolation is performed')
        rows = compact_predictions([records[i] for i in sorted(frame_indices)])
        metadata, jpeg = render_predictions(self.inspector, video_path, records, frame_indices, roi, zoom)
        metadata.update(results_path=model['results_path'], predictions=rows, model_id=model_id,
            output_description=value['output_description'], validation=model['validation'])
        metadata = self.evidence.register(video_path, 'external_model_inspect', metadata, jpeg)
        with self.evidence.transaction() as ledger:
            ledger['inspections'][metadata['inspection_id']]['external_model'] = dict(model_id=model_id,
                predictions_sha256=model['files_sha256']['predictions.json'], plan_sha256=model['plan_sha256'])
        self.evidence.mark_batch(video_path, [metadata['inspection_id']])
        return [(metadata, jpeg)]


def audit_external(workspace, source_hash, require_terminal=True):
    workspace = Path(workspace)
    path = artifact_path(workspace, 'external_models.json')
    if not path.exists(): return dict(models=0, inspections=0)
    manifest = read_json(path)
    if manifest['source_sha256'] != source_hash: raise ValueError('External manifest source mismatch')
    requests_path = workspace/'model_builder_requests.json'
    if requests_path.exists():
        pending = [r['request_id'] for r in read_json(requests_path)['requests']
                   if r.get('prepared_model_id') and r.get('status') not in {'complete','failed'}]
        if pending and require_terminal: raise ValueError('A model rerun you started has not finished: wait with external_model_status, or withdraw it with external_model_withdraw (request_id, reason) and answer from your other evidence: '+', '.join(pending))
    by_id = {m['model_id']:m for m in manifest['models'] if m.get('model_id')}
    for m in by_id.values():
        for name, expected in m['files_sha256'].items():
            if file_sha256(regular(artifact_path(workspace, m['results_path']) / name)) != expected:
                raise ValueError('External prediction provenance changed')
    ledger_path = artifact_path(workspace, 'video_evidence.json')
    ledger = read_json(ledger_path) if ledger_path.exists() else {}
    count = 0
    for inspection in ledger.get('inspections', {}).values():
        if inspection['tool'] != 'external_model_inspect': continue
        provenance = inspection.get('external_model', {})
        model = by_id.get(provenance.get('model_id'))
        if (not model or model['status'] != 'available' or inspection['source_sha256'] != source_hash
                or provenance.get('predictions_sha256') != model['files_sha256']['predictions.json']
                or provenance.get('plan_sha256') != model['plan_sha256']):
            raise ValueError('External inspection does not match its staged model result')
        count += 1
    return dict(models=len(by_id), inspections=count)


def preserve_external(workspace, trace):
    workspace = Path(workspace); trace = Path(trace)
    path = artifact_path(workspace, 'external_models.json')
    if not path.exists(): return None
    manifest = read_json(path)
    audit = audit_external(workspace, manifest['source_sha256'], require_terminal=False)
    shutil.copy2(path, trace / path.name)
    for name in ('external_model_recipes.json','model_builder_requests.json'):
        extra = workspace/name
        if extra.is_file(): shutil.copy2(extra,trace/name)
    video = next((p for p in sorted(workspace.iterdir()) if p.is_file() and not p.is_symlink()
                  and p.suffix.lower() in {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}
                  and file_sha256(p) == manifest['source_sha256']), None)
    saved = []
    for model in manifest['models']:
        if not model.get('results_path'): continue
        # One folder per model run: raw outputs and drawn overlays kept apart.
        folder = trace/'external_models'/(re.sub(r'[^A-Za-z0-9._-]+', '_', model['model'])[:60] + '__' + model['model_id'])
        raw = folder/'raw'; raw.mkdir(parents=True, exist_ok=True)
        for name in model['files_sha256']:
            shutil.copy2(artifact_path(workspace, Path(model['results_path']) / name), raw / name)
        write_json(raw/'model.json', {k: model.get(k) for k in ('model_id', 'model', 'checkpoint', 'status', 'validation',
            'start_frame', 'end_frame', 'frame_step', 'record_count', 'prepared_model_id', 'output_description')})
        saved.append(dict(model_id=model['model_id'], folder=str(folder.relative_to(trace)),
                          overlays=preserve_overlays(workspace, video, raw/'predictions.json', folder/'overlays')))
    return dict(**audit, models_available=[m['model'] for m in manifest['models'] if m['status']=='available'],
                question_key=manifest['question_key'], source_report_sha256=manifest['source_report_sha256'],
                saved=saved)


def preserve_overlays(workspace, video, predictions, folder):
    """Overlay video of every processed frame plus clean/overlay sheets; failures never lose the trace."""
    if video is None: return dict(status='skipped', reason='Source video not found in the workspace')
    try:
        folder.mkdir(parents=True, exist_ok=True)
        inspector = VideoInspector(workspace, timeout=900)
        records = {r['frame_index']: r for r in read_json(predictions)['records']}
        info = render_overlay_video(inspector, video.name, records, folder/'overlay.mp4')
        indices = sorted(records)
        picks = sorted({indices[round(i*(len(indices)-1)/31)] for i in range(min(32, len(indices)))})
        for number, offset in enumerate(range(0, len(picks), 8), 1):
            _, jpeg = render_predictions(inspector, video.name, records, picks[offset:offset+8])
            (folder/f'sheet_{number:02d}.jpg').write_bytes(jpeg)
        info.update(status='complete', sheets=sorted(p.name for p in folder.glob('sheet_*.jpg')))
    except Exception as exc:
        info = dict(status='failed', error=type(exc).__name__ + ': ' + str(exc)[:500])
    write_json(folder/'overlay_info.json', info)
    return info['status']
