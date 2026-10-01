"""Mechanical evidence checks and bounded same-session repair; no answer-key input."""
import json
from pathlib import Path
import re
import subprocess
import threading
import time

from sam3_stage import file_sha256
from video_evidence import artifact_path

ANSWER_LINE = re.compile(r"^\s*ANSWER:\s*(.+?)\s*$", re.MULTILINE)
TERMINAL_JOBS = {'complete', 'failed', 'submission_failed'}


def check_evidence(workspace, source_sha256, raw):
    """Check provenance and workflow completion, not the truth of visual judgments."""
    workspace = Path(workspace)
    issues, targets = [], []
    matches = ANSWER_LINE.findall(raw)
    answer = matches[-1].strip() if matches else None
    result = dict(status='needs_repair', issues=issues, targets=targets, answer=answer,
                  semantic_correctness='not checked')
    try:
        jobs_path = artifact_path(workspace, 'sam3_requests.json')
        requests = json.loads(jobs_path.read_text())['requests'] if jobs_path.exists() else []
        pending = [r['request_id'] for r in requests if r.get('status') not in TERMINAL_JOBS]
        result['tracking_attempts'] = dict(
            text=sum(r['parameters'].get('prompts') is not None for r in requests),
            point=sum(r['parameters'].get('point_xy') is not None for r in requests),
            pending_request_ids=pending)
        if pending:
            issues.append('Await terminal results with sam3_status for: ' + ', '.join(pending))
        path = artifact_path(workspace, 'video_evidence.json')
        if not path.exists():
            issues.append('No evidence ledger. Inspect source frames and record decisive observations.')
            return result
        data = json.loads(path.read_text())
        entries = {key: e for key, e in data['entries'].items() if e['source_sha256'] == source_sha256}
        for key, entry in entries.items():
            if entry['assessment'] == 'uncertain':
                if entry.get('affects_answer', True):
                    targets.append(dict(entry_id=key,
                                        frame_interval=[entry['start_frame'], entry['end_frame']],
                                        uncertainty=entry['uncertainty'],
                                        next_check=entry.get('next_check', ''),
                                        uninspected_frame_ranges=entry['uninspected_frame_ranges']))
                elif not entry.get('relevance_explanation', '').strip():
                    issues.append(f'{key}: explain why this uncertainty cannot change the answer.')
        reviews = [r for r in data['reviews'] if r['source_sha256'] == source_sha256]
        if not reviews:
            issues.append('No final evidence review. Call video_evidence_record(action="review").')
            return result
        review = reviews[-1]
        if review['revision'] != data['revision']:
            issues.append('The final review is stale. Re-review the current entries.')
        if review.get('outcome') == 'insufficient_evidence':
            if not review.get('conclusion', '').strip():
                issues.append('Explain the unresolved limitation in the review conclusion.')
            if answer != 'INSUFFICIENT_EVIDENCE':
                issues.append('An insufficient-evidence outcome must end with ANSWER: INSUFFICIENT_EVIDENCE.')
            if not issues:
                result['status'] = 'insufficient_evidence'
            return result
        if targets:
            issues.append('Resolve answer-relevant uncertain entries, or explain why they cannot affect the conclusion.')
        selected = review.get('evidence_ids', [])
        if not selected:
            issues.append('The conclusion has no supported evidence references.')
        for key in selected:
            entry = entries.get(key)
            if not entry or entry['assessment'] != 'supported':
                issues.append(f'{key}: conclusion reference is absent, for another source, or not supported.')
                continue
            seen = set()
            for iid in entry['inspection_ids']:
                inspection = data['inspections'][iid]
                if inspection['source_sha256'] != source_sha256:
                    raise ValueError('Cited inspection belongs to another source video')
                if file_sha256(artifact_path(workspace, inspection['image_path'])) != inspection['image_sha256']:
                    raise ValueError('Cited inspection image changed')
                seen.update(f['frame_index'] for f in inspection['frames'])
            if not set(range(entry['start_frame'], entry['end_frame']+1)).issubset(seen):
                issues.append(f'{key}: supporting inspections do not cover its claimed frame interval.')
        if not review.get('conclusion', '').strip():
            issues.append('Record the conclusion derived from the cited observations.')
        if not answer or review.get('answer') != answer:
            issues.append('Review answer must match the final ANSWER: value exactly.')
        if not issues:
            result['status'] = 'accepted'
        return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        issues.append('Evidence audit is missing, malformed, or inconsistent: ' + str(exc))
        return result


def repair_prompt(check, remaining_seconds):
    # This function deliberately accepts no dataset row, expected answer, or exemplar seed.
    return (
        'Your attempted final answer was not accepted by the evidence-workflow check. '
        'This is NOT a judgment of the correct answer. Continue the original task in this '
        'same workspace and conversation. Do not replace uncertainty with typical patterns '
        'or guessed quantities.\n'
        'Mechanical issues and your recorded uncertainties:\n' +
        json.dumps(check, ensure_ascii=False, indent=2) +
        '\nFor each answer-relevant gap, identify the missing observable fact and choose a '
        'targeted check: consecutive source frames with actor context, a different crop, '
        'nearby frames around an occlusion, or a visually inspected geometric tracking seed. '
        'The frame intervals identify where you reported uncertainty; they are not known '
        'event locations. Narrow overly broad intervals to the missing fact. '
        'Do not force a seed or automatically trust a motion rank. Use SAM3 when useful; '
        'there is no SAM3 call-count cap. Cached requests and the evidence ledger persist. '
        'After inspecting, update the existing entry_id with complete fields. Promoting '
        'uncertain to supported requires new inspection image content and resolution_note '
        'explaining what it established. Do not merely flip the assessment or replace the '
        'entry to hide its uncertainty. If a gap truly cannot change the answer, keep it '
        'uncertain and set affects_answer=false with relevance_explanation. '
        'Review the chronological table and overlaps. Then call video_evidence_record '
        'with action=review, conclusion, supported evidence_ids, and answer exactly matching '
        'your final ANSWER: value. If targeted inspections cannot resolve a decisive gap, '
        'review with outcome=insufficient_evidence and explain why in conclusion; finish '
        'with ANSWER: INSUFFICIENT_EVIDENCE instead of a guess. '
        f'The shared evaluation deadline has about {max(0, int(remaining_seconds))} seconds remaining.'
    )


def run_repair_loop(base_cmd, prompt, workdir, trace_dir, env, timeout, video_path,
                    find_session, stop_process, max_repairs=3):
    """Run initial + bounded repair turns inside ONE elapsed-time deadline."""
    workdir, trace_dir = Path(workdir), Path(trace_dir)
    source = artifact_path(workdir, video_path)
    source_sha256 = file_sha256(source)
    deadline = time.monotonic() + timeout
    session_id, raw = None, ''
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
            check = check_evidence(workdir, source_sha256, raw)
            attempts.append(dict(attempt=attempt, elapsed_seconds=round(time.monotonic()-started, 3),
                                 returncode=proc.returncode, session_id=session_id, check=check))
            audit_path.write_text(json.dumps(dict(attempts=attempts, outcome=check), indent=2) + '\n')
            meta['evidence_gate'] = check
            if proc.returncode < 0:
                meta['timed_out'] = True
            if proc.returncode > 0:
                meta['evidence_gate'] = dict(status='unresolved', reason='harness_process_error',
                                             returncode=proc.returncode, last_check=check)
                break
            if check['status'] in {'accepted', 'insufficient_evidence'}:
                break
            if proc.returncode < 0 or time.monotonic() >= deadline:
                meta['evidence_gate'] = dict(status='unresolved', reason='shared_deadline_exhausted', last_check=check)
                break
            if attempt == max_repairs:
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
            task = repair_prompt(check, deadline-time.monotonic())
            errfile.write('Evidence check requests a repair in session ' + session_id + '\n')
            errfile.flush()
    (trace_dir/'stdout.txt').write_text(raw + ('\n' if raw else ''))
    meta['evidence_repair_attempts'] = attempts
    meta['evidence_repair_count'] = max(0, len(attempts)-1)
    audit_path.write_text(json.dumps(dict(attempts=attempts, outcome=meta['evidence_gate']), indent=2) + '\n')
    return raw, meta
