"""Structural checks, optional independent logic review, and bounded repair."""
import json
from pathlib import Path
import re
import subprocess
import threading
import time

from counting_policy import validate_count_summary, COUNT_REVIEW_GUIDANCE
from sam3_stage import file_sha256
from video_evidence import artifact_path, validate_claim_reviews, claim_basis, review_basis, validate_answer_support
from json_recovery import run_with_json_recovery

ANSWER_LINE = re.compile(r"^\s*ANSWER:\s*(.+?)\s*$", re.MULTILINE)
TERMINAL_JOBS = {'complete', 'failed', 'submission_failed'}


def assess_conclusion_consistency(data, review, entries, previous_context=None):
    """Detect changed dependencies, not semantic contradictions or correct answers."""
    current = review_basis(data, review)
    current['evidence_snapshot'] = {key: claim_basis(entries[key])
                                    for key in review.get('evidence_ids', []) if key in entries}
    # Repeated review writes must not erase an unaddressed dependency change.
    previous = None
    source_reviews = [r for r in data['reviews'] if r['source_sha256'] == review['source_sha256']]
    for earlier in source_reviews[:-1]:
        basis = review_basis(data, earlier)
        if previous:
            changed = (previous['answer'] != basis['answer'] or any(
                basis['evidence_snapshot'].get(key) != value
                for key, value in previous['evidence_snapshot'].items()))
            if changed and not earlier.get('conclusion_update', '').strip():
                continue
        previous = basis
    if previous is None:
        context = previous_context or {}
        previous = context.get('pending_basis') or context.get('review_basis')
    if previous is None and review_basis(data, review)['evidence_snapshot'] != current['evidence_snapshot']:
        previous = review_basis(data, review)
    result = dict(status='unchanged', dependency_changes=[], answer_changed=False,
                  new_evidence_ids=[], explanation=review.get('conclusion_update', ''))
    pending = None
    if previous:
        before = previous['evidence_snapshot']
        after = current['evidence_snapshot']
        result['previous_answer'] = previous['answer']
        result['previous_conclusion'] = previous['conclusion']
        result['answer_changed'] = previous['answer'] != review.get('answer')
        result['new_evidence_ids'] = sorted(set(after) - set(before))
        for key, old in before.items():
            if key not in after or after[key] != old:
                result['dependency_changes'].append(dict(entry_id=key,
                    change='removed' if key not in after else 'revised', before=old, after=after.get(key)))
        if result['dependency_changes'] or result['answer_changed']:
            explanation = review.get('conclusion_update', '')
            addressed = (isinstance(explanation, str) and bool(explanation.strip())
                         and review.get('review_id') != previous.get('review_id')
                         and review['revision'] == data['revision'])
            result['status'] = 'explained' if addressed else 'needs_reconsideration'
            if not addressed:
                pending = previous
    return result, dict(review_basis=current, pending_basis=pending)


def _check_provenance(workspace, source_sha256, raw, claim_review_context=None):
    """Separate scoreable answers and evidence quality from technical/provenance errors."""
    workspace = Path(workspace)
    issues, hard_errors, support_errors, targets = [], [], [], []
    matches = ANSWER_LINE.findall(raw)
    answer = matches[-1].strip() if matches else None
    result = dict(status='needs_repair', issues=issues, hard_errors=hard_errors,
                  targets=targets, support_errors=support_errors, answer=answer, semantic_correctness='not checked',
                  evidence_rating='unsupported', review_ready=False)
    if not answer:
        hard_errors.append('No final ANSWER: value was provided.')

    def finish():
        if hard_errors:
            result['status'] = 'needs_repair'
            result['evidence_rating'] = 'invalid'
        elif answer == 'INSUFFICIENT_EVIDENCE':
            result['status'] = 'insufficient_evidence'
            result['evidence_rating'] = 'abstained'
        else:
            # Scoring eligibility is independent of evidential certainty. Keep
            # support gaps visible and repairable without suppressing the answer.
            if support_errors:
                basis = result.get('answer_support') or {}
                result['evidence_rating'] = ('partial' if basis.get('kind') in {'observation', 'inference'}
                                             and result['evidence_rating'] != 'unsupported' else 'unsupported')
            result['status'] = ('accepted' if result['evidence_rating'] == 'supported'
                                and not issues else 'accepted_with_uncertainty')
        result['recovery_requested'] = bool(hard_errors or support_errors or targets or answer == 'INSUFFICIENT_EVIDENCE'
            or result.get('conclusion_consistency', {}).get('status') == 'needs_reconsideration')
        return result

    try:
        path = artifact_path(workspace, 'sam3_requests.json')
        requests = json.loads(path.read_text())['requests'] if path.exists() else []
        pending = [r['request_id'] for r in requests if r.get('status') not in TERMINAL_JOBS]
        result['tracking_attempts'] = dict(
            text=sum(r['parameters'].get('prompts') is not None for r in requests),
            point=sum(r['parameters'].get('point_xy') is not None for r in requests),
            pending_request_ids=pending)
        if pending:
            hard_errors.append('Await terminal results with sam3_status for: ' + ', '.join(pending))
        path = artifact_path(workspace, 'd4rt_requests.json')
        requests = json.loads(path.read_text())['requests'] if path.exists() else []
        pending = [r['request_id'] for r in requests if r.get('status') not in TERMINAL_JOBS]
        result['d4rt_attempts'] = dict(count=len(requests), pending_request_ids=pending)
        if pending:
            hard_errors.append('Await terminal results with d4rt_status for: ' + ', '.join(pending))
        path = artifact_path(workspace, 'video_evidence.json')
        if not path.exists():
            support_errors.append('No evidence ledger; record inspected observations and review the answer.')
            return finish()
        data = json.loads(path.read_text())
        entries = {key: e for key, e in data['entries'].items() if e['source_sha256'] == source_sha256}
        reviews = [r for r in data['reviews'] if r['source_sha256'] == source_sha256]
        review = reviews[-1] if reviews else None
        uncertain = {key for key, e in entries.items()
                     if e['assessment'] == 'uncertain' and e.get('affects_answer', True)}
        focus = review.get('decision_entry_ids') if review else None
        if focus is None:
            focus = sorted(uncertain)
        if not isinstance(focus, list) or any(not isinstance(k, str) or k not in entries for k in focus):
            raise ValueError('decision_entry_ids must reference entries for this video')
        result['claims'] = [dict(entry_id=key, assessment=entries[key]['assessment'],
                                 frame_interval=[entries[key]['start_frame'], entries[key]['end_frame']],
                                 observation=entries[key]['observation'],
                                 interpretation=entries[key].get('interpretation', ''),
                                 uncertainty=entries[key].get('uncertainty', ''),
                                 next_check=entries[key].get('next_check', '')) for key in focus]
        result['claim_review_snapshot'] = dict(entry_ids=focus)
        for key in focus:
            e = entries[key]
            targets.append(dict(entry_id=key, frame_interval=[e['start_frame'], e['end_frame']],
                                uncertainty=e.get('uncertainty', ''), next_check=e.get('next_check', ''),
                                uninspected_frame_ranges=e['uninspected_frame_ranges']))
        if not review:
            support_errors.append('No final evidence review; provide the answer derivation and cited observations.')
            return finish()
        result['review_ready'] = True
        consistency, basis_context = assess_conclusion_consistency(data, review, entries, claim_review_context)
        result['conclusion_consistency'] = consistency
        result['claim_review_snapshot'].update(basis_context)
        if consistency['status'] == 'needs_reconsideration':
            support_errors.append('A cited premise or the answer changed. Re-derive the conclusion from the remaining '
                          'observations and explain the effect in conclusion_update; do not preserve an old '
                          'answer by filling the gap with typical timing or activity patterns.')
        if review['revision'] != data['revision']:
            support_errors.append('The final review is stale; review the current observations before answering.')
        validate_claim_reviews(data, source_sha256, review.get('claim_reviews', []), workspace)
        result['limitation'] = review.get('conclusion', '')
        if review.get('outcome') == 'insufficient_evidence':
            if answer != 'INSUFFICIENT_EVIDENCE':
                hard_errors.append('Review outcome disagrees with the final answer; update the review or final answer.')
        elif not answer or review.get('answer') != answer:
            hard_errors.append('Review answer must match the final ANSWER: value exactly.')
        selected = review.get('evidence_ids', [])
        support = review.get('answer_support')
        result['answer_support'] = support
        validate_answer_support(support, data['entries'], source_sha256)
        validate_count_summary((support or {}).get('count_summary'), answer=answer)
        if answer != 'INSUFFICIENT_EVIDENCE':
            if support is None:
                support_errors.append('Provide answer_support with kind, derivation and unresolved_entry_ids. '
                                      'Keep an unreviewed estimate explicitly labeled as such.')
            else:
                if support['kind'] == 'estimate' and support.get('count_summary'):
                    # An audited estimate is an answer basis, not itself a repairable flaw.
                    # Missing premises, provenance errors and critic findings still request repair.
                    issues.append('The total is explicitly estimated; the included subtotal is recorded separately.')
                    result['evidence_rating'] = 'unsupported'
                elif support['kind'] not in {'observation', 'inference'}:
                    support_errors.append('The declared answer basis is an estimate or insufficient. '
                                          'Seek discriminating observations when useful; retain this evidence limitation.')
                if support['unresolved_entry_ids']:
                    support_errors.append('Necessary premises remain unresolved: ' +
                                          ', '.join(support['unresolved_entry_ids']))
            reviewed = {c['entry_id'] for c in review.get('claim_reviews', [])}
            required = {key for key in selected if key in entries and
                        (entries[key]['assessment'] == 'uncertain' or entries[key].get('uncertainty', '').strip())}
            missing = sorted(required - reviewed)
            if missing:
                support_errors.append('Review uncertain cited premises with claim_reviews: ' + ', '.join(missing))
        partial = bool(uncertain)
        if not selected:
            support_errors.append('No conclusion evidence references; cite observations supporting the answer.')
        for key in selected:
            entry = entries.get(key)
            if not entry or entry['assessment'] not in {'supported', 'uncertain'}:
                hard_errors.append(f'{key}: conclusion reference is missing, rejected, or for another source.')
                continue
            if file_sha256(artifact_path(workspace, entry['video_path'])) != source_sha256:
                raise ValueError('Cited source video changed')
            if not entry['inspection_ids']:
                raise ValueError('Cited entry has no inspection references')
            seen = set()
            for iid in entry['inspection_ids']:
                inspection = data['inspections'][iid]
                if inspection['source_sha256'] != source_sha256:
                    raise ValueError('Cited inspection belongs to another source video')
                if file_sha256(artifact_path(workspace, inspection['image_path'])) != inspection['image_sha256']:
                    raise ValueError('Cited inspection image changed')
                seen.update(f['frame_index'] for f in inspection['frames'])
            if (entry['assessment'] == 'uncertain' or entry.get('uncertainty', '').strip() or
                    not set(range(entry['start_frame'], entry['end_frame']+1)).issubset(seen)):
                partial = True
        if not review.get('conclusion', '').strip():
            support_errors.append('No explanation of the inference in the review conclusion.')
        if partial:
            issues.append('Answer relies on partial observations or unresolved uncertainty; retain this evidence rating.')
        if selected:
            result['evidence_rating'] = ('unsupported' if (support or {}).get('kind') == 'estimate'
                                         else 'partial' if partial or issues else 'supported')
        return finish()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        hard_errors.append('Evidence provenance is malformed or inconsistent: ' + str(exc))
        return finish()


def check_evidence(workspace, source_sha256, raw, claim_review_context=None):
    from events import audit_events
    check = _check_provenance(workspace, source_sha256, raw, claim_review_context)
    try:
        event = audit_events(workspace, source_sha256)
        check['event_audit'] = event
        check['support_errors'].extend(event['gaps'])
        check['targets'] = event['targets'][:1]
        for filename, status_tool in (
                ('specialist_requests.json', 'specialist_status'),
                ('model_builder_requests.json', 'model_builder_status')):
            path = artifact_path(Path(workspace), filename)
            if path.exists():
                pending = [r['request_id'] for r in json.loads(path.read_text())['requests']
                           if r['status'] not in TERMINAL_JOBS]
                if pending:
                    check['hard_errors'].append('Await ' + status_tool + ' for: ' + ', '.join(pending))
        try:
            from actor_actions import unreviewed
            for analysis_id, left in unreviewed(workspace).items():
                check['hard_errors'].append(
                    f'Review every external_model_actor_series candidate before answering: {", ".join(left[:12])} '
                    f'(analysis {analysis_id}) - view each with external_model_actor_sheet and record a verdict '
                    'with external_model_actor_review (unclear is allowed).')
        except (OSError, ValueError, KeyError) as exc:
            check['hard_errors'].append('Invalid actor-series state: ' + str(exc))
        if event['submission'] and event['submission']['answer'] != check.get('answer'):
            check['hard_errors'].append('Final ANSWER must equal submit_evidence_answer output')
        if event['gaps']:
            check['evidence_rating'] = 'unsupported'
        if check['hard_errors']:
            check.update(status='needs_repair', evidence_rating='invalid')
        elif event['gaps']:
            check['status'] = 'accepted_with_uncertainty'
        # Spend repairs on a productive observation or a concrete missing contract/
        # submission. Residual uncertainty alone does not request another round.
        check['recovery_requested'] = bool(check['hard_errors'] or event['gaps'] or event['targets'])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        check['hard_errors'].append('Invalid v2 event state: ' + str(exc))
        check.update(status='needs_repair', evidence_rating='invalid', recovery_requested=True)
    return check


def repair_prompt(check, remaining_seconds):
    logic = check.get('logic_review', {}).get('review', {})
    findings = logic.get('findings', [])
    target = (check.get('targets') or [{}])[0]
    task = dict(hard_errors=check.get('hard_errors', [])[:2],
                missing_steps=check.get('event_audit', {}).get('gaps', [])[:1],
                target=target, finding=findings[:1])
    second = check.get('second_opinion', {})
    if second.get('disagrees_with_candidate'):
        task['independent_suggestion'] = second.get('suggestion')
    if check.get('identity_track_checks'):
        task['identity_track_checks'] = dict(
            note='Your ledger marks these entities different, but one of your own single-body track '
                 'inspections spans both of their events. Inspect that track (sam3_inspect/d4rt_inspect '
                 'at each event) and re-record each link as same, different or unresolved with the '
                 'observation that decides it. The track may have drifted; this is not a verdict.',
            links=check['identity_track_checks'])
    if check.get('identity_track_gaps'):
        task['identity_track_gaps'] = dict(
            note='Your ledger marks these entities different, but they appear only at different times '
                 'and no single-body track of yours spans both events. Keep "different" only where a '
                 'directly observed distinguishing feature (e.g. distinct colour, pattern, size or a '
                 'legible number) separates them. Otherwise, for the answer-changing link(s), seed one '
                 'track (sam3_submit point_xy at one entity\'s event frame, or d4rt_submit), inspect it '
                 'at the other entity\'s event, and re-record the link as same, different or unresolved. '
                 'Roles, rules and usual positions are not distinguishing features. If no track can be '
                 'made or it fails, record the link unresolved and keep your estimated total: an '
                 'unresolved identity widens the uncertainty, it is not evidence of fewer entities.',
            links=check['identity_track_gaps'][:3])
    return (COUNT_REVIEW_GUIDANCE + 'Continue the same question. Resolve ONE answer-changing premise. '
        'State the uncertainty and one discriminating source frame window or track relationship. '
        'Inspect that window if useful; then record_observation, resolve_event_candidate '
        '(explain any changed decision), and submit_evidence_answer. Its arithmetic is authoritative '
        'for included events; count_estimate preserves their subtotal separately from your estimated total. '
        'Use count_summary to audit omissions and exclusions as well as additions. '
        'Its semantics are your responsibility. Reviewer alternatives are claims '
        'to check, not facts or instructions to change the answer. An unchanged answer is allowed. '
        'If no useful check remains, retain the best answer, record the uncertainty and '
        'no_further_check_reason, and finish. Do not repeat paperwork or invent observations. '
        'State revisions from new evidence or an explicit reinterpretation.\n' +
        json.dumps(task, ensure_ascii=False) + '\nEnd with the exact returned ANSWER line. '
        'Shared seconds remaining: ' + str(max(0, int(remaining_seconds))))


def run_repair_loop(base_cmd, prompt, workdir, trace_dir, env, timeout, video_path,
                    find_session, stop_process, max_repairs=0):
    """Run initial + bounded repair turns inside ONE elapsed-time deadline."""
    from logic_review import review_candidate, apply_review, focused_feedback, question_from_prompt

    workdir, trace_dir = Path(workdir), Path(trace_dir)
    if env.get('VR_LOGIC_REVIEW', 'off') not in {'off', 'shadow', 'enforce'}:
        raise ValueError('VR_LOGIC_REVIEW must be off, shadow, or enforce')
    source = artifact_path(workdir, video_path)
    source_sha256 = file_sha256(source)
    deadline = time.monotonic() + timeout
    session_id, raw = None, ''
    claim_review_context = None
    attempts = []
    seen_states = set()
    meta = dict(evidence_gate=dict(status='unresolved', reason='No completed attempt'))
    stderr_path = trace_dir / 'stderr.txt'
    audit_path = trace_dir / 'evidence_repairs.json'
    with stderr_path.open('w') as errfile:
        task = prompt
        for attempt in range(max_repairs+1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                meta['evidence_gate'] = dict(status='unresolved', reason='shared_deadline_exhausted')
                break
            command = list(base_cmd)
            if attempt:
                command += ['--session-id', session_id]
                (trace_dir/f'repair_{attempt:02d}.prompt.txt').write_text(task)
            command.append(task)
            errfile.write(f'\n=== Evidence attempt {attempt}; {int(remaining)}s remaining ===\n')
            errfile.flush()
            started = time.monotonic()
            proc, stdout = None, ''
            try:
                def launch_json(argv, remaining):
                    nonlocal proc, stdout
                    proc = subprocess.Popen(argv, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                                            stdout=subprocess.PIPE, stderr=errfile, text=True,
                                            start_new_session=True)
                    timer = threading.Timer(remaining, stop_process, args=(proc,))
                    timer.start()
                    try:
                        stdout, _ = proc.communicate()
                        (trace_dir/'stdout.txt').write_text(stdout or '')
                        return proc.returncode
                    finally:
                        timer.cancel()
                run_with_json_recovery(command, workspace=workdir, trace_dir=trace_dir, env=env,
                    deadline=deadline, launch=launch_json, stderr=errfile,
                    audit_name=f'json_recovery_{attempt:02d}')
            except subprocess.TimeoutExpired:
                meta.update(timed_out=True, evidence_gate=dict(status='unresolved', reason='shared_deadline_exhausted'))
                break
            except OSError as exc:
                meta['evidence_gate'] = dict(status='unresolved', reason='process_start_error', detail=str(exc))
                break
            raw = (stdout or '').strip()
            (trace_dir/f'attempt_{attempt:02d}.stdout.txt').write_text(stdout or '')
            (trace_dir/'stdout.txt').write_text(stdout or '')
            check = check_evidence(workdir, source_sha256, raw, claim_review_context)
            if proc.returncode == 0:
                logic = review_candidate(workdir, source_sha256, question_from_prompt(prompt), check,
                                         trace_dir, attempt, env, deadline)
                check = apply_review(check, logic)
                errfile.write('Logic review: ' + logic['status'] +
                              ' (' + logic['mode'] + ') ' + logic.get('review', {}).get('verdict', '') + '\n')
                errfile.flush()
            if proc.returncode == 0 and attempt == 0 and env.get('VR_LOGIC_REVIEW') == 'enforce':
                from logic_review import identity_track_cues, identity_track_gaps
                try:
                    cues = identity_track_cues(workdir, source_sha256)
                    gaps = identity_track_gaps(workdir, source_sha256)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    cues, gaps = [], []
                    errfile.write('Identity track check skipped: ' + type(exc).__name__ + '\n')
                if cues and not check.get('hard_errors'):
                    check.update(identity_track_checks=cues, recovery_requested=True)
                    errfile.write(f'Identity track check: {len(cues)} link(s) spanned by own tracks\n')
                if gaps and not check.get('hard_errors'):
                    check.update(identity_track_gaps=gaps, recovery_requested=True)
                    errfile.write(f'Identity track check: {len(gaps)} time-separated link(s) without a track\n')
                errfile.flush()
            if proc.returncode == 0 and attempt == 0:
                from second_opinion import run as independent_derivations
                opinion = independent_derivations(workdir, source_sha256, question_from_prompt(prompt),
                    check, trace_dir, env, deadline)
                check['second_opinion'] = opinion
                if opinion.get('disagrees_with_candidate'):
                    check['recovery_requested'] = True
            state_key = json.dumps([check.get('event_audit', {}).get('fingerprint'),
                check.get('answer'), check.get('answer_support'), check.get('hard_errors')], sort_keys=True)
            no_progress = state_key in seen_states
            seen_states.add(state_key)
            check['repair_state'] = ('resolve_one_premise' if check.get('recovery_requested') else 'complete')
            attempts.append(dict(attempt=attempt, elapsed_seconds=round(time.monotonic()-started, 3),
                                 returncode=proc.returncode, session_id=session_id, check=check))
            audit_path.write_text(json.dumps(dict(attempts=attempts, outcome=check), indent=2) + '\n')
            meta['evidence_gate'] = check
            if no_progress and proc.returncode == 0 and not check.get('hard_errors'):
                meta['evidence_gate'] = dict(check, reason='no_evidence_progress')
                break
            if proc.returncode < 0:
                meta['timed_out'] = True
            if proc.returncode > 0:
                meta['evidence_gate'] = dict(status='unresolved', reason='harness_process_error',
                                             returncode=proc.returncode, last_check=check)
                break
            if (check['status'] in {'accepted', 'accepted_with_uncertainty'}
                    and not check['recovery_requested'] and proc.returncode == 0):
                break
            if proc.returncode < 0 or time.monotonic() >= deadline:
                if proc.returncode == 0 and check['status'] in {'accepted', 'accepted_with_uncertainty'}:
                    meta['evidence_gate'] = dict(check, reason='shared_deadline_exhausted')
                else:
                    meta['evidence_gate'] = dict(status='unresolved', reason='shared_deadline_exhausted', last_check=check)
                break
            if attempt == max_repairs:
                if check['status'] in {'accepted', 'insufficient_evidence', 'accepted_with_uncertainty'}:
                    meta['evidence_gate'] = dict(check, reason='repair_limit_reached')
                else:
                    meta['evidence_gate'] = dict(status='unresolved', reason='repair_limit_reached', last_check=check)
                break
            if session_id is None:
                try:
                    session = find_session(str(workdir))
                    if not session:
                        raise ValueError('No parent session found; refusing to start a new conversation')
                    session_id = Path(session).parent.name
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    meta['evidence_gate'] = dict(status='unresolved', reason='session_resume_unavailable', detail=str(exc))
                    break
            claim_review_context = check.get('claim_review_snapshot', dict(entry_ids=[], image_hashes=[]))
            feedback = dict(check, claim_review_required=False)
            logic = check.get('logic_review', {})
            if logic.get('mode') == 'enforce' and logic.get('status') == 'complete' and logic['review']['verdict'] != 'no_issue_found':
                task = focused_feedback(check, deadline-time.monotonic())
            else:
                task = repair_prompt(feedback, deadline-time.monotonic())
            errfile.write('Evidence check requests a repair in session ' + session_id + '\n')
            errfile.flush()
    (trace_dir/'stdout.txt').write_text(raw + ('\n' if raw else ''))
    # Preserve candidates independently of the scoreable, gated prediction.
    meta['candidate_predictions'] = [dict(attempt=a['attempt'], prediction=a['check'].get('answer') or '',
        gate_status=a['check']['status'], logic_review=a['check'].get('logic_review', {}).get('review', {}).get('verdict'))
        for a in attempts]
    meta['initial_prediction'] = meta['candidate_predictions'][0]['prediction'] if attempts else ''
    meta['reviewed_prediction'] = meta['candidate_predictions'][-1]['prediction'] if attempts else ''
    meta['answer_changed_during_review'] = meta['initial_prediction'] != meta['reviewed_prediction']
    meta['logic_review_usage'] = {}
    meta['second_opinion_usage'] = attempts[0]['check'].get('second_opinion', {}).get('usage', {}) if attempts else {}
    for attempt_record in attempts:
        usage = attempt_record['check'].get('logic_review', {}).get('usage', {})
        for name, value in usage.items():
            if isinstance(value, (int, float)):
                meta['logic_review_usage'][name] = meta['logic_review_usage'].get(name, 0) + value
    meta['evidence_repair_attempts'] = attempts
    meta['evidence_repair_count'] = max(0, len(attempts)-1)
    audit_path.write_text(json.dumps(dict(attempts=attempts, outcome=meta['evidence_gate']), indent=2) + '\n')
    return raw, meta
