"""Validate acquisition provenance and stage one video without loading gold labels."""
import json
from pathlib import Path
import re
import shutil

import bootstrap
from storage import ModelStore, atomic_json, digest


def verify_files(model, settings):
    store = ModelStore(settings['download'])
    files = model.get('files', [])
    if model.get('status') == 'complete' and model.get('code_only') and not files:
        return files  # Documented as needing no downloaded weights; the adapter builds from source.
    if model.get('status') != 'complete' or not files or not any(f.get('role') == 'weights' for f in files):
        raise ValueError('Only completely downloaded models with weights can run inference')
    names = set()
    for f in files:
        p = store._safe(Path(f['local_path']))
        if not p.is_absolute() or not p.is_relative_to(store.root) or not p.is_file():
            raise ValueError('Checkpoint must be inside the configured managed model store')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}', f['filename']) or f['filename'] in names:
            raise ValueError('Checkpoint filenames must be distinct plain basenames')
        names.add(f['filename'])
        if p.stat().st_size != f['bytes'] or digest(p) != f['sha256']:
            raise ValueError('Downloaded checkpoint changed: ' + f['filename'])
    return files


def select(downloads, settings, index=None, models=None):
    path = Path(downloads).resolve()
    if path.is_dir(): path /= 'downloads.json'
    rows = json.loads(path.read_text())
    if not isinstance(rows, list): raise ValueError('Use the question-organized downloads.json')
    selected = []
    for row in rows:
        if index is not None and row['index'] != index: continue
        chosen = [m for m in row.get('models', []) if not models or m['model'] in models]
        if not chosen: continue
        if row.get('schema_version') != 1 or row.get('status') != 'complete':
            raise ValueError('Finish the acquisition stage before inference')
        probe_path = Path(row['probe_report'])
        if digest(probe_path) != row['probe_sha256']:
            raise ValueError('Source probe report changed since acquisition')
        probes = ([json.loads(line) for line in probe_path.read_text().splitlines() if line.strip()]
                  if probe_path.suffix == '.jsonl' else json.loads(probe_path.read_text()))
        probe = next((p for p in reversed(probes) if p.get('key') == row['key']
                      and p.get('index') == row['index'] and p.get('status') == 'complete'), None)
        if probe is None: raise ValueError('Matching completed probe is missing')
        dataset = Path(settings['dataset'])
        source = (dataset / probe['video_path']).resolve()
        if not source.is_relative_to(dataset) or not source.is_file():
            raise ValueError('Source video is missing or outside the configured dataset directory')
        if digest(source) != probe['source_sha256']:
            raise ValueError('Source video differs from the video inspected by the probe')
        workspace = Path(row['trace_dir']) / 'workspace'
        selection = json.loads((workspace / 'download_selection.json').read_text())
        repo_state = json.loads((workspace / 'model_repositories.json').read_text())
        enriched = []
        for model in chosen:
            verify_files(model, settings)
            repo = repo_state['repositories'].get(model['repository_id'])
            if repo != model['repository']:
                raise ValueError('Downloaded model does not match the pinned documentation repository')
            candidate = next((c for c in selection['candidates'] if c['repository_id'] == model['repository_id']), None)
            if candidate is None: raise ValueError('Downloaded model is absent from acquisition selection')
            enriched.append(dict(model, requirements=candidate['requirements']))
        # Only the selected requirements and question are exposed; no gold labels.
        selected.append(dict(index=row['index'], key=row['key'], question=probe['question'],
            source_video=str(source), source_sha256=probe['source_sha256'], models=enriched,
            source_workspace=str(workspace), download_report=str(path), download_sha256=digest(path),
            settings={k:v for k,v in settings.items() if k not in {'workers','timeout'}}))
    if not selected: raise ValueError('No downloaded models match --index/--model')
    missing = set(models or []) - {m['model'] for r in selected for m in r['models']}
    if missing: raise ValueError('Requested models are absent: ' + ', '.join(sorted(missing)))
    return sorted(selected, key=lambda r: r['index'])


def stage(row, workspace):
    workspace.mkdir(parents=True, exist_ok=True)
    selection = workspace / 'inference_selection.json'
    if selection.exists():
        if json.loads(selection.read_text()) != row: raise ValueError('Cannot resume a changed inference selection')
        if digest(workspace / 'input.mp4') != row['source_sha256']: raise ValueError('Staged video changed')
        return
    source = Path(row['source_workspace'])
    for name in ('model_repositories.json', 'probe_research_policy.json', 'download_repository_access.json'):
        if (source / name).is_file(): shutil.copy2(source / name, workspace / name)
    original = json.loads((source / 'download_selection.json').read_text())
    ids = {m['repository_id'] for m in row['models']}
    atomic_json(workspace / 'download_selection.json', dict(candidates=[c for c in original['candidates'] if c['repository_id'] in ids]))
    shutil.copy2(row['source_video'], workspace / 'input.mp4')
    if digest(workspace / 'input.mp4') != row['source_sha256']: raise ValueError('Video changed while staging')
    atomic_json(selection, row)
