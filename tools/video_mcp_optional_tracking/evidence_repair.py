"""Structural checks, optional independent logic review, and bounded repair."""
import json
from pathlib import Path
import re
import subprocess
import threading
import time

from counting_policy import validate_count_summary
from sam3_stage import file_sha256
from video_evidence import artifact_path, validate_claim_reviews, claim_basis, review_basis, validate_answer_support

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


def check_evidence(workspace, source_sha256, raw, claim_review_context=None):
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


def repair_prompt(check, remaining_seconds):
    from tracking_workflow import REASONING_GUARDRAILS

    # No reference answer, dataset row, or exemplar seed is available here.
    visible = {k: v for k, v in check.items() if k != 'claim_review_snapshot'}
    return (
        'Continue the same task and conversation. This is a focused evidence review, '
        'not a judgment of the correct answer. Your answer and its evidence rating are '
        'recorded separately; give your best answer and honestly label partial support or an estimate.\n' +
        REASONING_GUARDRAILS + json.dumps(visible, ensure_ascii=False, indent=2) +
        '\nCompare the plausible answers and identify the specific claim that distinguishes '
        'them. Revisit a supported or rejected premise if it changes that comparison. '
        'Consider omitted intervals, missed observations and unjustified identity matches, '
        'not only the claims already in the ledger. Source inspection can be sufficient; '
        'SAM3 and D4RT are optional tools for a specific unresolved observation. '
        'Choose a check that could change your answer; skip background observations and '
        'paperwork that cannot. Tracker drift or an empty mask does not disprove the seed '
        'identity. Missing tracking establishes neither an event nor its absence. '
        'Use partial trajectories, actor actions, temporal continuity and before/after '
        'observations together when they justify an inference. An uninterrupted track, '
        'a visible object in every frame, and perfect certainty are not prerequisites. '
        'Explain what was observed, what was inferred, and why the competing explanation '
        'fits less well. Typical activity patterns or expected duration alone are weak '
        'evidence; do not invent observations to support them. '
        'Conclusion consistency: when a cited premise changes or is withdrawn, re-derive '
        'the answer from the retained observations before deciding whether to keep it. '
        'Compare the previous and current bases listed in conclusion_consistency; update '
        'dependent ledger assertions as well as the prose. If the answer stays the same, '
        'identify the surviving evidence that independently supports it. An unchanged '
        'answer is allowed, but the former answer is not itself evidence. Do not fill '
        'lost support with an assumed typical pace, duration, or activity sequence. '
        'Changes in projected image speed alone do not establish a different object '
        "identity: consider camera motion, perspective, and changes in the same object's "
        'motion. Distinguish candidates using source context. Record the effect of changed '
        'premises or a changed answer in conclusion_update in action=review. This uses '
        'existing observations if sufficient; no new image or forced answer change is required. '
        'Inspect consecutive frames, full-frame context or previously excluded regions '
        'at useful resolution only if they can distinguish the alternatives. Map a seed '
        'back to source-frame coordinates when geometric tracking is useful. SAM3 has no '
        'call-count cap, but a new tracking call or image is not required merely to finish. '
        'Existing cited images may support a new interpretation. Update the same entry_ids; '
        'use resolution_note to explain a changed interpretation. Leave genuine uncertainty '
        'recorded rather than relabeling it to pass a check. '
        'Required claim_reviews for each cited uncertain premise (including supported entries with '
        'nonempty uncertainty) contain entry_id, alternative, check, inspection_ids, and '
        'finding explaining why the limitation does or does not prevent the answer. No background claim review '
        'or fresh image is required. In action=review, use evidence_ids for supported or '
        'uncertain observations, explain the inference and limitations in conclusion, and '
        'set answer exactly to your final ANSWER: value. Set decision_entry_ids to claims '
        'whose further inspection could discriminate competing answers; use [] when no '
        'productive discriminating check remains. This does not remove uncertainty from '
        'the evidence rating. Provide answer_support with kind '
        '(observation, inference, estimate, or insufficient), derivation explaining how the '
        'cited observations yield the exact answer and necessary intermediate inferences, '
        'and unresolved_entry_ids for premises still needed to determine it. Do not call '
        'an estimate an inference to pass. Missing support, unreviewed estimates, unresolved necessary '
        'premises and incomplete reviews lower the evidence rating; they do not erase your '
        'best answer at the retry limit. Inspect discriminating evidence when useful. If '
        'uncertainty remains, give the best-supported answer with explicit limitations. '
        'Use INSUFFICIENT_EVIDENCE only if you choose to abstain; partial tracking or '
        'unresolved premises do not require abstention. '
        f'The shared evaluation deadline has about {max(0, int(remaining_seconds))} seconds remaining.'
    )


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
            try:
                proc = subprocess.Popen(command, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=errfile, text=True,
                                        start_new_session=True)
                timer = threading.Timer(max(0, deadline-time.monotonic()), stop_process, args=(proc,))
                timer.start()
                try:
                    stdout, _ = proc.communicate()
                finally:
                    timer.cancel()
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
            attempts.append(dict(attempt=attempt, elapsed_seconds=round(time.monotonic()-started, 3),
                                 returncode=proc.returncode, session_id=session_id, check=check))
            audit_path.write_text(json.dumps(dict(attempts=attempts, outcome=check), indent=2) + '\n')
            meta['evidence_gate'] = check
            if (check.get('logic_review', {}).get('mode') == 'enforce'
                    and check['logic_review']['status'] == 'error'):
                # Network/schema failures aren't reasoning defects the agent can repair.
                meta['evidence_gate'] = dict(check, reason='logic_review_unavailable')
                break
            if (check.get('logic_review', {}).get('mode') == 'enforce'
                    and check['logic_review'].get('review', {}).get('verdict') == 'inconclusive'):
                meta['evidence_gate'] = dict(check, reason='logic_review_inconclusive')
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
    for attempt_record in attempts:
        usage = attempt_record['check'].get('logic_review', {}).get('usage', {})
        for name, value in usage.items():
            if isinstance(value, (int, float)):
                meta['logic_review_usage'][name] = meta['logic_review_usage'].get(name, 0) + value
    meta['evidence_repair_attempts'] = attempts
    meta['evidence_repair_count'] = max(0, len(attempts)-1)
    audit_path.write_text(json.dumps(dict(attempts=attempts, outcome=meta['evidence_gate']), indent=2) + '\n')
    return raw, meta
