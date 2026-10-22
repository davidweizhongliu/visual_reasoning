"""Question contracts, source observations, and auditable event arithmetic.

State lives inside the existing evidence ledger, so its original provenance
checks and trace preservation also cover the v2 record. No reference answers.
"""
from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math

from video_evidence import EvidenceLedger, artifact_path
from counting_policy import validate_count_summary


def text(value, name, limit=1800):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f'{name} must be nonempty text of at most {limit} characters')
    return value.strip()


def state_for(data, digest):
    return data.setdefault('event_harness', {}).setdefault(digest, dict(
        revision=0, contract=None, events={}, history=[], submissions=[]))


def fingerprint(data, digest):
    state = state_for(data, digest)
    payload = dict(contract=state['contract'], events=state['events'],
        observations={k: v for k, v in data['entries'].items() if v['source_sha256'] == digest})
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def compute(events, operation, ids, decimals=0):
    if type(decimals) is not int or not 0 <= decimals <= 8:
        raise ValueError('decimals must be 0..8')
    if len(ids) != len(set(ids)) or any(e not in events for e in ids):
        raise ValueError('Use distinct known event IDs')
    rows = [events[e] for e in ids]
    if any(r['decision'] != 'include' for r in rows):
        raise ValueError('Arithmetic may use only included events')
    if operation == 'count':
        value = Decimal(len(rows))
    else:
        vals = [Decimal(str(r['value'])) for r in rows]
        if not vals:
            raise ValueError('This operation needs measurements')
        if operation == 'sum': value = sum(vals)
        elif operation == 'mean': value = sum(vals) / len(vals)
        elif operation in {'difference', 'ratio'}:
            if len(vals) != 2 or (operation == 'ratio' and vals[1] == 0):
                raise ValueError('Use two ordered values; ratio denominator must be nonzero')
            value = vals[0] - vals[1] if operation == 'difference' else vals[0] / vals[1]
        else: raise ValueError('operation must be count, sum, mean, difference, ratio, or manual')
    value = value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return format(value, 'f')


class EventLedger:
    def __init__(self, inspector, evidence=None):
        self.evidence = evidence or EvidenceLedger(inspector)
        self.workspace = inspector.workspace

    def contract(self, video_path, task_kind, target, start_frame, end_frame,
                 inclusion_rule, boundary_rule, output_unit, decimals=0,
                 ambiguity='', alternatives=None, revision_reason=''):
        video, digest = self.evidence.source(video_path)
        if task_kind not in {'count', 'numeric', 'mcq', 'open'}:
            raise ValueError('task_kind must be count, numeric, mcq, or open')
        if any(type(v) is not int for v in (start_frame, end_frame)) or not 0 <= start_frame <= end_frame < video['frame_count']:
            raise ValueError('Contract interval must be valid inclusive source frames')
        if type(decimals) is not int or not 0 <= decimals <= 8:
            raise ValueError('decimals must be 0..8')
        if alternatives is not None and (not isinstance(alternatives, list) or len(alternatives) > 4):
            raise ValueError('Use at most four alternate interpretations')
        contract = dict(task_kind=task_kind, target=text(target, 'target'),
            start_frame=start_frame, end_frame=end_frame,
            inclusion_rule=text(inclusion_rule, 'inclusion_rule'),
            boundary_rule=text(boundary_rule, 'boundary_rule'),
            output_unit=text(output_unit, 'output_unit'), decimals=decimals,
            ambiguity=ambiguity, alternatives=[text(a, 'alternative') for a in (alternatives or [])])
        with self.evidence.transaction() as data:
            state = state_for(data, digest)
            if state['contract'] and state['contract'] != contract:
                text(revision_reason, 'revision_reason')
            if state['contract'] != contract:
                state['revision'] += 1
                state['history'].append(dict(action='contract', before=state['contract'], after=contract,
                                             reason=revision_reason))
                state['contract'] = contract
        return contract

    def observe(self, video_path, start_frame, end_frame, observation,
                interpretation='', inspection_ids=None, uncertainty='', observation_id=None,
                revision_reason=''):
        video, digest = self.evidence.source(video_path)
        if any(type(x) is not int for x in (start_frame,end_frame)) or not 0 <= start_frame <= end_frame < video['frame_count']:
            raise ValueError('Invalid source interval')
        with self.evidence.transaction() as data:
            if observation_id is not None:
                text(revision_reason, 'revision_reason')
            if not state_for(data, digest)['contract']:
                raise ValueError('Set question_contract first')
            if inspection_ids is None:
                latest = data.get('latest_inspection_batch', {}).get(digest, [])
                if not latest:
                    matches = [i for i in data['inspections'].values() if i['source_sha256'] == digest]
                    latest = [max(matches, key=lambda i: i['sequence'])['inspection_id']] if matches else []
                inspection_ids = [iid for iid in latest if any(start_frame <= f['frame_index'] <= end_frame
                    for f in data['inspections'][iid]['frames'])]
            seen = {f['frame_index'] for iid in inspection_ids if iid in data['inspections']
                    for f in data['inspections'][iid]['frames']}
            full = set(range(start_frame, end_frame+1)).issubset(seen)
            if not full and not uncertainty:
                uncertainty = 'Sparse source samples; intermediate frames were not inspected.'
        result = self.evidence.record(video_path, action='record', entry_id=observation_id,
            start_frame=start_frame, end_frame=end_frame, observation=text(observation, 'observation'),
            interpretation=interpretation, inspection_ids=inspection_ids,
            assessment='uncertain' if uncertainty else 'supported', uncertainty=uncertainty,
            resolution_note=revision_reason)
        return dict(observation_id=result['entry_id'], inspection_ids=inspection_ids,
                    uncertainty=uncertainty, note='Source references checked; meaning is your assessment.')

    def resolve(self, video_path, event_id, start_frame, end_frame, actor, event_type,
                observation_ids, decision, reason, alternative, check, finding,
                visible_contact='not_applicable', motion_change='', value=1,
                duplicate_of=None, next_check='', revision_reason=''):
        video, digest = self.evidence.source(video_path)
        if any(type(v) is not int for v in (start_frame, end_frame)) or not 0 <= start_frame <= end_frame < video['frame_count']:
            raise ValueError('Invalid source-frame window')
        if decision not in {'include', 'exclude', 'uncertain'}:
            raise ValueError('decision must be include, exclude, or uncertain')
        if visible_contact not in {'yes', 'no', 'unknown', 'not_applicable'}:
            raise ValueError('Invalid visible_contact')
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError('value must be finite')
        if not isinstance(observation_ids, list) or not observation_ids or len(set(observation_ids)) != len(observation_ids):
            raise ValueError('Use distinct source observation IDs')
        with self.evidence.transaction() as data:
            state = state_for(data, digest); contract = state['contract']
            if not contract: raise ValueError('Set question_contract first')
            for eid in observation_ids:
                e = data['entries'].get(eid)
                if not e or e['source_sha256'] != digest or e['assessment'] == 'rejected':
                    raise ValueError('Unknown or rejected source observation')
                if e['end_frame'] < start_frame or e['start_frame'] > end_frame:
                    raise ValueError('Each observation must overlap the candidate window')
            event_id = text(event_id, 'event_id', 60)
            if duplicate_of and (duplicate_of not in state['events'] or duplicate_of == event_id or decision != 'exclude'):
                raise ValueError('Duplicates must be excluded and reference another existing event')
            if decision == 'include' and not contract['start_frame'] <= start_frame <= end_frame <= contract['end_frame']:
                raise ValueError('Included events must fall within the contract interval')
            row = dict(event_id=event_id, start_frame=start_frame, end_frame=end_frame,
                actor=text(actor, 'actor', 200), event_type=text(event_type, 'event_type', 200),
                observation_ids=observation_ids, decision=decision, reason=text(reason, 'reason'),
                alternative=text(alternative, 'alternative'), check=text(check, 'check'),
                finding=text(finding, 'finding'), visible_contact=visible_contact,
                motion_change=motion_change, value=value, duplicate_of=duplicate_of, next_check=next_check)
            old = state['events'].get(event_id)
            if old and old != row: text(revision_reason, 'revision_reason')
            if old != row:
                state['events'][event_id] = row; state['revision'] += 1
                state['history'].append(dict(action='event', event_id=event_id, before=old,
                                             after=row, reason=revision_reason))
            overlaps = [e['event_id'] for e in state['events'].values() if e['event_id'] != event_id
                and e['decision'] == decision == 'include' and e['actor'] == row['actor']
                and e['event_type'] == row['event_type']
                and e['start_frame'] <= end_frame and e['end_frame'] >= start_frame]
        return dict(event=row, possible_duplicates=overlaps)

    def summary(self, video_path):
        _, digest = self.evidence.source(video_path)
        with self.evidence.transaction() as data:
            state = deepcopy(state_for(data, digest))
            state.pop('history')
            state['events'] = sorted(state['events'].values(), key=lambda e: (e['start_frame'], e['event_id']))
            state['submissions'] = state['submissions'][-2:]
            state['observations'] = [dict(observation_id=k, start_frame=e['start_frame'], end_frame=e['end_frame'],
                observation=e['observation'], uncertainty=e['uncertainty']) for k,e in data['entries'].items()
                if e['source_sha256'] == digest]
            return state

    def submit(self, video_path, derivation, coverage, operation='manual', event_ids=None,
               answer=None, observation_ids=None, confidence='low', unresolved_event_ids=None,
               no_further_check_reason='', revision_reason='', alternate_answers=None, count_summary=None):
        _, digest = self.evidence.source(video_path)
        if confidence not in {'low','medium','high'}: raise ValueError('Invalid confidence')
        text(derivation, 'derivation'); text(coverage, 'coverage')
        with self.evidence.transaction() as data:
            state = deepcopy(state_for(data, digest)); contract = state['contract']
            if not contract: raise ValueError('Set question_contract first')
            events = state['events']
            ids = list(event_ids) if event_ids is not None else [k for k,e in events.items() if e['decision'] == 'include']
            if contract['task_kind'] == 'count':
                if operation not in {'count', 'count_estimate'}:
                    raise ValueError('Counting contracts require operation=count or count_estimate')
                if set(ids) != {k for k,e in events.items() if e['decision'] == 'include'}:
                    raise ValueError('Count every included event; explicitly exclude non-counted candidates')
            if any(e not in events for e in ids): raise ValueError('Unknown event ID')
            if operation == 'count_estimate' and contract['task_kind'] != 'count':
                raise ValueError('count_estimate requires a count contract')
            if operation == 'count_estimate':
                if count_summary is None:
                    raise ValueError('count_estimate requires count_summary, including estimate_reason')
                subtotal = int(compute(events, 'count', ids))
                validate_count_summary(count_summary, answer=answer, included_count=subtotal)
                answer = str(count_summary['estimated_total'])
            elif operation != 'manual':
                computed = compute(events, operation, ids, contract['decimals'])
                if answer is not None and str(answer) != computed:
                    raise ValueError('Answer disagrees with event arithmetic: ' + computed)
                answer = computed
            else: answer = text(answer, 'answer', 200)
            if count_summary is not None:
                if operation not in {'count', 'count_estimate'}:
                    raise ValueError('count_summary is only for count operations')
                validate_count_summary(count_summary, answer=answer,
                                       included_count=int(compute(events, 'count', ids)))
            unresolved = list(unresolved_event_ids or [])
            unresolved = sorted(set(unresolved) | {k for k,e in events.items() if e['decision']=='uncertain'})
            if any(k not in events for k in unresolved): raise ValueError('Unknown unresolved event ID')
            # Exclusions are also necessary premises in an exhaustive count.
            relevant = list(events) if contract['task_kind']=='count' else list(dict.fromkeys(ids+unresolved))
            selected = sorted(set(observation_ids or []) | {o for k in relevant for o in events[k]['observation_ids']})
            if not selected: raise ValueError('Cite at least one source observation, including for a zero count')
            for key in selected:
                if key not in data['entries'] or data['entries'][key]['source_sha256'] != digest:
                    raise ValueError('Unknown source observation')
            fp = fingerprint(data, digest)
            previous = state['submissions'][-1] if state['submissions'] else None
            if previous and (previous['answer'] != answer or previous['fingerprint'] != fp
                             or previous.get('count_summary') != count_summary):
                text(revision_reason, 'revision_reason')
            claims = []
            for eid in selected:
                e = data['entries'][eid]
                rows = [events[k] for k in relevant if eid in events[k]['observation_ids']]
                if (e['uncertainty'] or e['assessment']=='uncertain') and rows:
                    claims.append(dict(entry_id=eid, alternative='; '.join(r['alternative'] for r in rows),
                        check='; '.join(r['check'] for r in rows), finding='; '.join(r['finding'] for r in rows),
                        inspection_ids=e['inspection_ids']))
            unresolved_obs = sorted({o for k in unresolved for o in events[k]['observation_ids']})
            targets = sorted({o for k in unresolved if events[k]['next_check'] for o in events[k]['observation_ids']})
        conclusion = derivation + '\nCoverage: ' + coverage
        if contract['ambiguity']: conclusion += '\nInterpretation: ' + contract['ambiguity']
        if count_summary is not None:
            conclusion += '\nCount summary: ' + json.dumps(count_summary, ensure_ascii=False)
        answer_support = dict(kind='estimate' if operation == 'count_estimate' else 'inference',
                              derivation=derivation, unresolved_entry_ids=unresolved_obs)
        if count_summary is not None:
            answer_support['count_summary'] = deepcopy(count_summary)
        self.evidence.record(video_path, action='review', evidence_ids=selected, conclusion=conclusion,
            answer=answer, claim_reviews=claims, decision_entry_ids=targets,
            conclusion_update=revision_reason, answer_support=answer_support)
        submission = dict(answer=answer, operation=operation, event_ids=ids, observation_ids=selected,
            included_count=int(compute(events, 'count', ids)) if operation in {'count', 'count_estimate'} else None,
            answer_basis=answer_support['kind'], count_summary=deepcopy(count_summary),
            confidence=confidence, unresolved_event_ids=unresolved, coverage=coverage,
            no_further_check_reason=no_further_check_reason, alternate_answers=alternate_answers or [],
            fingerprint=fp, revision_reason=revision_reason, state_revision=state['revision'])
        with self.evidence.transaction() as data:
            state_for(data,digest)['submissions'].append(submission)
        return dict(answer=answer, final_line='ANSWER: '+answer, submission=submission,
                    note='Included-event arithmetic and references checked. A count_estimate is a model estimate, not a verified total; event meaning and coverage remain model judgments.')


def audit_events(workspace, digest):
    path = artifact_path(workspace, 'video_evidence.json')
    data = json.loads(path.read_text()) if path.exists() else {'entries':{}}
    state = state_for(data,digest)
    gaps=[]; targets=[]
    if not state['contract']: gaps.append('Set question_contract from the question and source timeline.')
    if not state['submissions']: gaps.append('Use submit_evidence_answer after recording source observations.')
    submission = state['submissions'][-1] if state['submissions'] else {}
    if submission and submission['fingerprint'] != fingerprint(data,digest):
        gaps.append('Evidence changed after submission; recompute and explain the update.')
    if submission.get('unresolved_event_ids') and not submission.get('no_further_check_reason') and not any(state['events'][k]['next_check'] for k in submission['unresolved_event_ids']):
        gaps.append('State no_further_check_reason or name one productive next_check for unresolved events.')
    if (submission and state['contract']['task_kind'] == 'count'
            and submission.get('unresolved_event_ids') and not submission.get('count_summary')):
        gaps.append('Unresolved candidates are not automatically zero. Supply count_summary to audit '
                    'omissions, exclusions and duplicates; use count_estimate if the best total differs '
                    'from the included subtotal. Explain an unchanged total too.')
    for key in submission.get('unresolved_event_ids', []):
        row=state['events'][key]
        if row['next_check']:
            targets.append(dict(event_id=key, frame_interval=[row['start_frame'],row['end_frame']],
                                next_check=row['next_check'], alternative=row['alternative']))
    return dict(gaps=gaps, targets=targets, contract=state['contract'],
        submission=submission, events=list(state['events'].values()), fingerprint=fingerprint(data,digest))
