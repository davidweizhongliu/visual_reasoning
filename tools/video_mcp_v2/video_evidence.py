"""Persistent inspection-linked observations; assessments remain model judgments."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import threading
import uuid

from sam3_stage import file_sha256


def ranges(indices):
    result = []
    for index in sorted(set(indices)):
        if result and index == result[-1][1] + 1:
            result[-1][1] = index
        else:
            result.append([index, index])
    return result


def artifact_path(workspace, relative):
    path = workspace / relative
    if path.is_symlink() or not path.resolve().is_relative_to(workspace.resolve()):
        raise ValueError('Evidence artifact escapes the workspace')
    return path


def validate_claim_reviews(data, digest, claims, workspace):
    """Validate references and image integrity, never the meaning of claim findings."""
    if not isinstance(claims, list):
        raise ValueError('claim_reviews must be a list')
    reviewed, hashes = set(), set()
    for claim in claims:
        if not isinstance(claim, dict):
            raise ValueError('Each claim review must be an object')
        for field in ('entry_id', 'alternative', 'check', 'finding'):
            if not isinstance(claim.get(field), str) or not claim[field].strip():
                raise ValueError('Each claim review requires nonempty ' + field)
        key = claim['entry_id']
        entry = data['entries'].get(key)
        if not entry or entry['source_sha256'] != digest or key in reviewed:
            raise ValueError('Claim review entry_id must be unique and belong to this video')
        refs = claim.get('inspection_ids')
        if not isinstance(refs, list) or not refs or any(not isinstance(i, str) for i in refs):
            raise ValueError('Claim review requires inspection_ids')
        for iid in refs:
            inspection = data['inspections'].get(iid)
            if not inspection or inspection['source_sha256'] != digest:
                raise ValueError('Claim review inspection belongs to another source or is unknown')
            if not any(entry['start_frame'] <= f['frame_index'] <= entry['end_frame']
                       for f in inspection['frames']):
                raise ValueError('Claim review inspection must intersect the entry interval')
            if file_sha256(artifact_path(workspace, inspection['image_path'])) != inspection['image_sha256']:
                raise ValueError('Claim review inspection image changed')
            hashes.add(inspection['image_sha256'])
        reviewed.add(key)
    return reviewed, hashes


from counting_policy import validate_count_summary


def validate_answer_support(support, entries, source_sha256):
    """Validate the declared answer basis, not the truth of its derivation."""
    if support is None:
        return
    if not isinstance(support, dict) or support.get('kind') not in {
            'observation', 'inference', 'estimate', 'insufficient'}:
        raise ValueError('answer_support.kind must be observation, inference, estimate, or insufficient')
    if not isinstance(support.get('derivation'), str) or not support['derivation'].strip():
        raise ValueError('answer_support.derivation must explain how cited observations yield the answer')
    validate_count_summary(support.get('count_summary'))
    summary = support.get('count_summary')
    if summary and summary['estimated_total'] != summary['included_count'] and support['kind'] != 'estimate':
        raise ValueError('A total beyond included_count must retain kind=estimate')
    unresolved = support.get('unresolved_entry_ids')
    if not isinstance(unresolved, list) or any(
            not isinstance(key, str) or key not in entries or
            entries[key]['source_sha256'] != source_sha256 for key in unresolved):
        raise ValueError('answer_support.unresolved_entry_ids must reference claims for this video')


def claim_basis(entry):
    """Snapshot claim meaning fields; formatting/inspection metadata is not a new premise."""
    return {key: deepcopy(entry.get(key)) for key in
            ('assessment', 'observation', 'interpretation', 'uncertainty', 'start_frame', 'end_frame')}


def review_basis(data, review):
    """Read an immutable review basis; reconstruct older ledgers from revision history."""
    if 'evidence_snapshot' in review:
        snapshot = deepcopy(review['evidence_snapshot'])
    else:
        historical = {}
        for event in data.get('history', []):
            entry = event['entry']
            if event['revision'] <= review['revision'] and entry['source_sha256'] == review['source_sha256']:
                historical[entry['entry_id']] = entry
        snapshot = {key: claim_basis(historical[key]) for key in review.get('evidence_ids', [])
                    if key in historical}
    return dict(review_id=review.get('review_id'), answer=review.get('answer'),
                conclusion=review.get('conclusion'), evidence_snapshot=snapshot)


class EvidenceLedger:
    def __init__(self, inspector):
        self.inspector = inspector
        self.workspace = inspector.workspace
        self.path = self.workspace / 'video_evidence.json'
        self.lock = threading.RLock()

    @contextmanager
    def transaction(self):
        with self.lock:
            with artifact_path(self.workspace, 'video_evidence.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                artifact_path(self.workspace, self.path.name)
                data = json.loads(self.path.read_text()) if self.path.exists() else dict(
                    schema_version=1, revision=0, inspections={}, entries={}, history=[], reviews=[])
                yield data
                temporary = self.path.with_name(self.path.name + '.' + uuid.uuid4().hex + '.tmp')
                temporary.write_text(json.dumps(data, indent=2) + '\n')
                temporary.replace(self.path)

    def source(self, video_path):
        video = self.inspector._load(video_path)
        return video, file_sha256(Path(video['path']))

    def register(self, video_path, tool, metadata, jpeg):
        """Register images returned by inspection tools, not model assertions."""
        video, digest = self.source(video_path)
        frames = deepcopy(metadata['frames'])
        if not frames:
            raise ValueError('An inspection must contain source frames')
        for frame in frames:
            index = frame['frame_index']
            if type(index) is not int or not 0 <= index < video['frame_count']:
                raise ValueError('Invalid inspection frame')
            if abs(frame['seconds'] - video['elapsed'][index]) > 1e-6:
                raise ValueError('Inspection timestamp does not match source')
        inspection_id = 'I' + uuid.uuid4().hex[:16]
        relative = 'video_evidence_images/' + inspection_id + '.jpg'
        with self.transaction() as data:
            artifact_path(self.workspace, 'video_evidence_images').mkdir(exist_ok=True)
            artifact_path(self.workspace, relative).write_bytes(jpeg)
            inspection = dict(inspection_id=inspection_id, tool=tool,
                              video_path=Path(video['path']).relative_to(self.workspace).as_posix(),
                              source_sha256=digest, frames=frames, image_path=relative,
                              image_sha256=hashlib.sha256(jpeg).hexdigest())
            # Track IDs are meaningful only within their result directory.
            for key in ('results_path', 'track_id', 'track_ids', 'motion_report_id', 'candidate_id',
                        'codec_report_path', 'codec_report_sha256'):
                if key in metadata:
                    value = metadata[key]
                    if key == 'results_path':
                        value = artifact_path(self.workspace, value).resolve().relative_to(self.workspace).as_posix()
                    inspection[key] = value
            inspection['sequence'] = len(data['inspections']) + 1
            data['inspections'][inspection_id] = inspection
            data.setdefault('latest_inspection_batch', {})[digest] = [inspection_id]
        return dict(metadata, inspection_id=inspection_id,
                    evidence_note='Images returned, not semantically verified. Cite this inspection_id in '
                                  'record_observation; separate observations from interpretations.')

    def mark_batch(self, video_path, inspection_ids):
        _, digest = self.source(video_path)
        with self.transaction() as data:
            if any(i not in data['inspections'] or data['inspections'][i]['source_sha256'] != digest for i in inspection_ids):
                raise ValueError('Invalid inspection batch')
            data.setdefault('latest_inspection_batch', {})[digest] = inspection_ids

    def _summary(self, data, digest):
        entries = sorted((e for e in data['entries'].values() if e['source_sha256'] == digest),
                         key=lambda e: (e['start_frame'], e['end_frame'], e['entry_id']))
        active = [e for e in entries if e['assessment'] != 'rejected']
        overlaps = []
        for i, a in enumerate(active):
            for b in active[i+1:]:
                if b['start_frame'] > a['end_frame']:
                    break
                overlaps.append(dict(entry_ids=[a['entry_id'], b['entry_id']],
                                     frame_interval=[b['start_frame'], min(a['end_frame'], b['end_frame'])],
                                     shared_actors=sorted(set(a['actors']) & set(b['actors']))))
        reviews = [r for r in data['reviews'] if r['source_sha256'] == digest]
        latest = reviews[-1] if reviews else None
        return dict(entries=entries, possible_overlaps=overlaps,
                    unresolved_entry_ids=[e['entry_id'] for e in entries if e['assessment'] == 'uncertain'],
                    latest_review=latest,
                    review_matches_current_entries=bool(latest and latest['revision'] == data['revision']),
                    assessment_author='model', semantic_verification='not performed by tool',
                    note='Overlaps flag possible repeated observations, not proven duplicates. '
                         'Compare or update entries; never automatically merge distinct interactions. '
                         'Source timestamps describe the encoded timeline, not necessarily real-time playback.')

    def record(self, video_path, action='list', entry_id=None, start_frame=None, end_frame=None,
               observation=None, interpretation='', actors=None, inspection_ids=None,
               assessment='uncertain', uncertainty='', conclusion=None, evidence_ids=None,
               affects_answer=True, relevance_explanation='', next_check='', resolution_note='',
               answer=None, outcome='answered', claim_reviews=None, decision_entry_ids=None, conclusion_update='', answer_support=None):
        video, digest = self.source(video_path)
        if action not in {'record', 'list', 'review'}:
            raise ValueError('action must be record, list, or review')
        with self.transaction() as data:
            if action == 'record':
                if any(type(i) is not int for i in (start_frame, end_frame)) or not (
                        0 <= start_frame <= end_frame < video['frame_count']):
                    raise ValueError('Provide an inclusive source-frame interval within the video')
                if not isinstance(observation, str) or not observation.strip():
                    raise ValueError('Provide a literal observation separately from its interpretation')
                if assessment not in {'supported', 'uncertain', 'rejected'}:
                    raise ValueError('assessment must be supported, uncertain, or rejected')
                if assessment == 'uncertain' and not uncertainty.strip():
                    raise ValueError('Explain what remains uncertain')
                if not affects_answer and not relevance_explanation.strip():
                    raise ValueError('Explain why this uncertainty cannot change the answer')
                if not inspection_ids:
                    raise ValueError('Cite inspection_ids returned by video_frames, video_motion_inspect, or sam3_inspect')
                seen = set()
                for inspection_id in set(inspection_ids):
                    inspection = data['inspections'].get(inspection_id)
                    if not inspection or inspection['source_sha256'] != digest:
                        raise ValueError('Unknown inspection_id or inspection from a different source video')
                    path = artifact_path(self.workspace, inspection['image_path'])
                    if file_sha256(path) != inspection['image_sha256']:
                        raise ValueError('Saved inspection image changed')
                    matching = {f['frame_index'] for f in inspection['frames']
                                if start_frame <= f['frame_index'] <= end_frame}
                    if not matching:
                        raise ValueError('Each cited inspection must intersect the entry interval')
                    seen.update(matching)
                missing = ranges(set(range(start_frame, end_frame+1)) - seen)
                if assessment == 'supported' and missing:
                    raise ValueError('Supported entries require inspected frames throughout their interval; '
                                     'inspect missing frames or record an uncertain entry: ' + str(missing))
                entry = dict(video_path=Path(video['path']).relative_to(self.workspace).as_posix(),
                             source_sha256=digest, start_frame=start_frame, end_frame=end_frame,
                             start_seconds=video['elapsed'][start_frame], end_seconds=video['elapsed'][end_frame],
                             observation=observation.strip(), interpretation=interpretation.strip(),
                             actors=sorted(set(actors or [])), inspection_ids=sorted(set(inspection_ids)),
                             assessment=assessment, uncertainty=uncertainty.strip(),
                             affects_answer=affects_answer, relevance_explanation=relevance_explanation.strip(),
                             next_check=next_check.strip(), resolution_note=resolution_note.strip(),
                             inspected_frame_ranges=ranges(seen), uninspected_frame_ranges=missing)
                if entry_id is not None:
                    previous = data['entries'].get(entry_id)
                    if not previous or previous['source_sha256'] != digest:
                        raise ValueError('Unknown entry_id for this video')
                    if previous['assessment'] == 'uncertain' and assessment == 'supported':
                        if not resolution_note.strip():
                            raise ValueError('Provide resolution_note explaining the revised interpretation')
                else:
                    # Exact retries are idempotent; semantic duplicates are only flagged.
                    entry_id = next((key for key, old in data['entries'].items()
                                     if {k: v for k, v in old.items() if k not in {'entry_id', 'inspection_sequence_at_update'}} == entry), None)
                    entry_id = entry_id or ('E' + uuid.uuid4().hex[:12])
                entry['entry_id'] = entry_id
                previous = data['entries'].get(entry_id, {})
                comparable = {k: v for k, v in previous.items() if k != 'inspection_sequence_at_update'}
                if comparable != entry:
                    entry['inspection_sequence_at_update'] = len(data['inspections'])
                    data['revision'] += 1
                    data['entries'][entry_id] = entry
                    data['history'].append(dict(revision=data['revision'], entry=deepcopy(entry)))
            elif action == 'review':
                if outcome not in {'answered', 'insufficient_evidence'}:
                    raise ValueError('outcome must be answered or insufficient_evidence')
                if outcome == 'insufficient_evidence' and not (conclusion and conclusion.strip()):
                    raise ValueError('Explain the remaining limitation in conclusion')
                selected = sorted(set(evidence_ids or []))
                if outcome == 'answered' and conclusion and not selected:
                    raise ValueError('A proposed conclusion must cite evidence_ids')
                for key in selected:
                    entry = data['entries'].get(key)
                    if not entry or entry['source_sha256'] != digest or entry['assessment'] not in {'supported', 'uncertain'}:
                        raise ValueError('Conclusion evidence_ids must refer to supported or uncertain entries for this video')
                if decision_entry_ids is not None:
                    if not isinstance(decision_entry_ids, list) or any(
                            not isinstance(key, str) or key not in data['entries'] or
                            data['entries'][key]['source_sha256'] != digest for key in decision_entry_ids):
                        raise ValueError('decision_entry_ids must reference entries for this video')
                claims = [] if claim_reviews is None else claim_reviews
                validate_claim_reviews(data, digest, claims, self.workspace)
                if not isinstance(conclusion_update, str):
                    raise ValueError('conclusion_update must be an explanation string')
                validate_answer_support(answer_support, data['entries'], digest)
                validate_count_summary((answer_support or {}).get('count_summary'), answer=answer)
                data['reviews'].append(dict(answer_support=deepcopy(answer_support), revision=data['revision'], source_sha256=digest,
                                            review_id='R' + uuid.uuid4().hex[:12],
                                            evidence_snapshot={key: claim_basis(data['entries'][key]) for key in selected},
                                            conclusion_update=conclusion_update.strip(),
                                            claim_reviews=deepcopy(claims), decision_entry_ids=deepcopy(decision_entry_ids),
                                            conclusion=conclusion, evidence_ids=selected, answer=answer, outcome=outcome,
                                            check='References checked; conclusion meaning is not verified'))
            result = self._summary(data, digest)
            if action == 'record':
                result['entry_id'] = entry_id
            return deepcopy(result)


def preserve_evidence(workspace, trace_dir):
    """Export the ledger and inspection images before evaluation workdir cleanup."""
    workspace, trace_dir = Path(workspace).resolve(), Path(trace_dir)
    path = artifact_path(workspace, 'video_evidence.json')
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    shutil.copy2(path, trace_dir / path.name)
    for inspection in data['inspections'].values():
        relative = Path(inspection['image_path'])
        if relative.parent != Path('video_evidence_images'):
            raise ValueError('Unexpected evidence image location')
        source = artifact_path(workspace, relative)
        if file_sha256(source) != inspection['image_sha256']:
            raise ValueError('Saved inspection image changed before trace export')
        destination = trace_dir / relative
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(source, destination)
    from codec_motion import preserve_codec_reports
    codec_reports = preserve_codec_reports(workspace, trace_dir, data['inspections'])
    return dict(inspection_count=len(data['inspections']), entry_count=len(data['entries']),
                codec_report_count=codec_reports,
                review_count=len(data['reviews']), revision=data['revision'],
                last_review_revision=data['reviews'][-1]['revision'] if data['reviews'] else None)
