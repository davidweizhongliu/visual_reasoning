"""Restore a failed probe's research and submitted draft, never its final status."""
import json
from pathlib import Path
import shutil

from sam3_stage import file_sha256
from sam3_jobs import write_json
from web_research import RESEARCH_POLICY_VERSION


def select_recovery(out, rows, trace):
    if len(rows) != 1:
        raise ValueError('RECOVER_TRACE must belong to this TAG and select exactly one question')
    records = [json.loads(line) for line in (Path(out) / 'reports.jsonl').read_text().splitlines() if line.strip()]
    if str(trace) == 'latest':
        failed = [r for r in records if r.get('status') == 'failed' and r['key'] == rows[0]['key']]
        if not failed:
            raise ValueError('No failed attempt exists for the selected question in this TAG')
        trace = failed[-1]['trace_dir']
    trace = Path(trace).resolve()
    if not trace.is_relative_to((Path(out) / 'traces').resolve()):
        raise ValueError('RECOVER_TRACE must belong to this TAG and select exactly one question')
    matching = [r for r in records if Path(r.get('trace_dir', '')).resolve() == trace]
    if not matching or matching[-1]['status'] != 'failed' or matching[-1]['key'] != rows[0]['key']:
        raise ValueError('RECOVER_TRACE must name a failed attempt of the selected question')
    if any(r.get('status') == 'complete' and r['key'] == rows[0]['key'] for r in records):
        raise ValueError('This question already has a completed report; use a new TAG for a new run')
    return trace


def recover_draft(trace):
    checkpoint = trace / 'workspace/probe_report_draft.json'
    if checkpoint.exists():
        return json.loads(checkpoint.read_text()), {'source': str(checkpoint), 'kind': 'saved_draft'}
    from compression import zstd
    last = None; provenance = None
    for session in sorted(trace.glob('session-*.jsonl.zstd')):
        with zstd.open(session, 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                if row.get('type') != 'tool/call': continue
                event = row['data']
                if event.get('name') != 'mcp__video__submit_probe_report': continue
                args = event.get('arguments')
                try:
                    value = json.loads(args) if isinstance(args, str) else args
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict) and isinstance(value.get('report'), dict):
                    last = value['report']
                    provenance = {'source': str(session), 'event_seq': row.get('seq'),
                                  'kind': 'last_parseable_submitted_report'}
    if last is None:
        raise ValueError('No saved draft or parseable submitted report was found; original traces are unchanged')
    return last, provenance


def restore_research(trace, workspace):
    trace = Path(trace); workspace = Path(workspace)
    source = trace / 'workspace'
    policy = json.loads((source / 'probe_research_policy.json').read_text())
    if policy.get('version') != RESEARCH_POLICY_VERSION:
        raise ValueError('Recovery requires the current research exclusion policy')
    digest = file_sha256(workspace / 'input.mp4')
    evidence = json.loads((source / 'video_evidence.json').read_text())
    if not evidence.get('inspections') or any(i['source_sha256'] != digest for i in evidence['inspections'].values()):
        raise ValueError('Recovery evidence does not match the current video')
    for item in evidence['inspections'].values():
        image = source / item['image_path']
        if not image.resolve().is_relative_to(source.resolve()) or file_sha256(image) != item['image_sha256']:
            raise ValueError('Recovery inspection image is missing or changed')
    draft, provenance = recover_draft(trace)
    for name in ('video_evidence.json', 'probe_inspections.json', 'model_repositories.json', 'video_evidence_images', 'probe_workflow.json', 'candidate_models.json'):
        path = source / name
        if not path.exists(): continue
        if path.is_symlink() or (path.is_dir() and any(p.is_symlink() for p in path.rglob('*'))):
            raise ValueError('Recovery artifacts must not contain symlinks')
        if path.is_dir(): shutil.copytree(path, workspace / name)
        else: shutil.copy2(path, workspace / name)
    write_json(workspace / 'probe_report_draft.json', draft)
    provenance.update(trace=str(trace), validated=False, source_sha256=digest)
    write_json(workspace / 'probe_recovery.json', provenance)
    return provenance


RECOVERY_GUIDANCE = '''
RECOVERY: Prior source inspections, research documents and an UNVALIDATED report
draft have been restored for this same question and video. Read the draft inventory
with probe_report_read(), then inspect relevant requirements/plans/candidates by
path. Submit the saved draft without a report argument to see validation errors.
Fix them with small probe_report_patch calls; do not retype the full report.
Prior judgments are provisional, not verified facts. Reinspect/research only where
needed, and preserve genuine uncertainty rather than relabeling it for validation.
If candidate_models.json is absent, register the old draft's named models with
probe_candidates_add before continuing, and add any previously proposed but
uninvestigated models as pending. If the draft predates staged research, also add
search_briefs. Complete discover, verify and select checkpoints; reuse saved sources and
searches where valid. Legacy completion is never treated as a passed workflow.
No specialist was run: claims that its masks/tracks succeeded must be presented as
future hypotheses/tests. All normal evidence and quality checks still apply.
'''
