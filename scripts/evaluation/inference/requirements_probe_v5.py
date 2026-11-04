"""Run isolated, resumable requirements probes. Never grade or send gold answers.

v4 copy of requirements_probe.py for requirements_probe_ranked_v5.py: identical except that the
ranked-variant resume check also accepts the tools/video_mcp_probe_ranked_v5 server directory."""
import concurrent.futures
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / 'tools/video_mcp_v2'
PROBE = ROOT / 'tools/video_mcp_probe'
sys.path[:0] = [str(PROBE), str(V2)]
from report import GUIDANCE, validate_report
from research_workflow import WORKFLOW_VERSION
from model_quality import QUALITY_POLICY_VERSION, quality_for
from web_research import RESEARCH_POLICY_VERSION
from probe_recovery import select_recovery, restore_research, RECOVERY_GUIDANCE
from verify_profile import verify
from json_recovery import run_with_json_recovery
from model_library import publication_audit, publish_research
import llm_route  # noqa: E402


def select_questions(dataset, *, tasks='', video='', qgrep='', limit=0):
    data = json.loads((dataset / 'vstat_qa_clean.json').read_text())
    selected = []; task_filter = set(filter(None, tasks.split(',')))
    index = 0
    for group in data['data'].values():
        for row in group:
            index += 1
            source = (dataset / row['video_path']).resolve()
            if not source.is_relative_to(dataset.resolve()) or not source.is_file():
                continue
            if task_filter and row['source_task'] not in task_filter:
                continue
            if video and row['video_path'] != video:
                continue
            if qgrep.lower() not in row['question'].lower():
                continue
            # Explicit allowlist: gold answers never enter selected rows or prompts.
            selected.append({'index': index, 'question': row['question'],
                'choices': row.get('choices', []), 'answer_type': row['answer_type'],
                'source_task': row['source_task'], 'video_path': row['video_path'],
                'key': hashlib.sha256((row['video_path'] + '::' + row['question']).encode()).hexdigest()})
    if limit < 0:
        raise ValueError('LIMIT must be nonnegative')
    return selected[:limit] if limit else selected


def prompt_for(row):
    return (GUIDANCE + '\nProvided video: input.mp4\nQuestion to plan for (DO NOT ANSWER):\n' +
            row['question'] + '\nResponse type eventually required: ' + row['answer_type'] +
            ('\nOptions define the distinctions to resolve: ' + json.dumps(row['choices']) if row['choices'] else '') +
            '\nReturn the requirements report with submit_probe_report. Do not compute the requested result.')


def report_markdown(row, result):
    report = result['report']
    lines = ['# Requirements probe', '', row['question'], '',
             'Feasibility (untested): ' + report['feasibility'], '',
             '## Video assessment', '']
    for key, value in report['video_assessment'].items():
        lines.extend([f'- **{key}:** {value}', ''])
    lines.extend(['## Semantics and ambiguities', '', report['question_semantics'], ''])
    lines.extend('- ' + x for x in report['ambiguities'])
    for requirement in report['requirements']:
        lines.extend(['', '## ' + requirement['id'] + ': ' + requirement['fact_or_event_needed'], ''])
        for key, value in requirement.items():
            if key not in {'id', 'fact_or_event_needed'}:
                lines.extend([f'- **{key}:** {value}', ''])
    for candidate in report['external_candidates']:
        repo = candidate['repository']
        lines.extend(['', '## Candidate: ' + repo['repo_id'], '', repo['url'], '',
                      'Pinned revision: `' + repo['revision'] + '`', ''])
        for key, value in candidate.items():
            if key not in {'repository', 'citations'}:
                lines.extend([f'- **{key}:** {value}', ''])
        for citation in candidate['citations']:
            lines.extend([f"- Citation {citation['document_id']}: {citation['supports']}",
                          '> ' + citation['quote'].replace('\n', '\n> '), ''])
    lines.extend(['## Research summary', '', report['research_summary'], '', '## Remaining gaps', ''])
    lines.extend('- ' + gap for gap in report['remaining_gaps'])
    lines.extend(['', '## Discovery audit', '',
                  'Coverage: ' + result.get('research_coverage', {}).get('status', 'not audited'), ''])
    for lead in report.get('discovery_leads', []):
        lines.extend([f"- **{lead['name']}** ({lead['status']}): {lead['finding']}",
                      '  Source: ' + (lead['source_url'] or 'Unverified suggestion; source not located.')])
    lines.extend(['', '## Proposed workflow (not executed)', ''])
    lines.extend(f'{i}. {step}' for i, step in enumerate(report['proposed_workflow'], 1))
    lines.extend(['', result['validation_scope'], ''])
    return '\n'.join(lines)


def preserve_sessions(dsh_home, workspace, destination):
    mangled = '--' + str(workspace).strip('/').replace('/', '-') + '--'
    folder = dsh_home / 'sessions' / mangled
    saved = []
    if folder.exists():
        for source in folder.glob('*/session.v*.jsonl.zstd'):
            target = destination / ('session-' + source.parent.name + '-' + source.name)
            shutil.copy2(source, target); saved.append(target.name)
    return saved


def write_json_atomic(destination, value):
    destination = Path(destination)
    temporary = destination.with_name(f'.{destination.name}.{uuid.uuid4().hex}.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def model_view(records):
    """Resolve internal probe IDs into a compact, name-first research view."""
    questions = []
    unique = {}
    for row in sorted((r for r in records if r.get('status') == 'complete'),
                      key=lambda r: r.get('index', 0)):
        report = row['report']
        requirements = {r['id']: r['fact_or_event_needed'] for r in report['requirements']}
        candidates = {c['repository_id']: c for c in report['external_candidates']}

        def model_name(candidate):
            repository = candidate.get('repository', {})
            return repository.get('repo_id') or candidate.get('repository_id')

        quality_checked = (row.get('quality_policy_version') == QUALITY_POLICY_VERSION
                           and row.get('schema_version') == 4 and row.get('workflow_version') == WORKFLOW_VERSION)

        def assessment(candidate, requirement_id):
            if not quality_checked:
                return {'status': 'unverified_legacy', 'eligible': False,
                        'reasons': ['Legacy report has not passed the model quality gate; new research is required.']}
            return quality_for(candidate, requirement_id)

        def human_quality(value):
            if isinstance(value, list):
                return [human_quality(x) for x in value]
            if not isinstance(value, dict):
                return value
            result = {}
            for key, item in value.items():
                if key in {'document_id', 'source_document_id', 'inspection_ids'}:
                    continue
                if key == 'repository_id':
                    result['model'] = model_name(candidates.get(item, {}))
                elif key == 'requirement_id':
                    result['requirement'] = requirements.get(item, item)
                elif key == 'requirement_ids':
                    result['requirements'] = [requirements.get(x, x) for x in item]
                else:
                    result[key] = human_quality(item)
            return result

        def model_ref(reference):
            if not reference:
                return None
            candidate = candidates.get(reference['repository_id'], {})
            repository = candidate.get('repository', {})
            result = {'model': model_name(candidate), 'url': repository.get('url'),
                      'reason': reference.get('reason') or reference.get('purpose'),
                      'prerequisite_conditions': reference.get('prerequisite_conditions', []),
                      'validation_test': reference.get('validation_test')}
            if reference.get('switch_trigger'):
                result['switch_trigger'] = reference['switch_trigger']
            return result

        models = []
        for candidate in report['external_candidates']:
            repository = candidate.get('repository', {})
            name = model_name(candidate)
            citations = [{'quote': c['quote'], 'supports': c['supports']}
                         for c in candidate.get('citations', [])]
            models.append({'model': name, 'host': repository.get('kind'),
                'url': repository.get('url'), 'revision': repository.get('revision'),
                'capability': repository.get('capability'),
                'decision': candidate['decision'] if quality_checked else 'unverified_legacy',
                'original_decision': candidate['decision'],
                'proposed_for': [requirements.get(r, r) for r in candidate['requirement_ids']],
                'rationale': candidate['rationale'],
                'training_domain_fit': candidate['training_domain_fit'],
                'resolution_and_blur_fit': candidate['resolution_and_blur_fit'],
                'temporal_fit': candidate['temporal_fit'],
                'inputs_and_outputs': candidate['inputs_and_outputs'],
                'weights_availability': candidate['weights_availability'],
                'license_and_compute': candidate['license_and_compute'],
                'integration_or_retraining': candidate['integration_or_retraining'],
                'validation_before_use': candidate['validation_before_use'],
                'unknowns': candidate['unknowns'], 'supporting_citations': citations,
                'quality_evidence': human_quality(candidate.get('quality')),
                'quality_by_requirement': [{'requirement': requirements[r], **assessment(candidate, r)}
                                           for r in candidate['requirement_ids']],
                'assessment_origin': 'quality_checked' if quality_checked else 'legacy_unverified'})
            summary = unique.setdefault(name, {'model': name, 'host': repository.get('kind'),
                'url': repository.get('url'), 'capability': repository.get('capability'),
                'question_indices': [], 'decisions': set(), 'first_choice_for': []})
            summary['question_indices'].append(row['index'])
            summary['decisions'].add(candidate['decision'] if quality_checked else 'unverified_legacy')

        plans = []
        for plan in report.get('requirement_plans', []):
            unverified = []

            def selected(reference, role, requirement_id):
                if not reference:
                    return None
                result = model_ref(reference)
                quality = assessment(candidates[reference['repository_id']], requirement_id)
                result['quality_gate'] = quality
                if not quality['eligible']:
                    unverified.append({'original_role': role, **result})
                    return None
                return result

            first = selected(plan.get('first_candidate'), 'first_model', plan['requirement_id'])
            fallbacks = [x for ref in plan['fallback_candidates']
                         if (x := selected(ref, 'fallback_model', plan['requirement_id'])) is not None]
            if first and first['model'] in unique:
                unique[first['model']]['first_choice_for'].append(row['index'])
            complementary = []
            for item in plan.get('complementary_tools', []):
                candidate = candidates.get(item.get('repository_id'))
                if candidate and not selected(item, 'complementary_tool', item['requirement_id']):
                    continue
                complementary.append({'current_tool': item.get('current_tool'),
                    'model': model_name(candidate) if candidate else None,
                    'purpose': item['purpose']})
            plans.append({'requirement': requirements.get(plan['requirement_id'], plan['requirement_id']),
                'status': ('quality_research_required' if plan['status'] == 'test_external_candidates' and not first else plan['status']),
                'original_status': plan['status'], 'first_model': first,
                'fallback_models': fallbacks, 'unverified_models': unverified,
                'current_tools': plan['current_tools'], 'complementary_tools': complementary,
                'comparison_summary': plan['comparison_summary'],
                'unresolved_gaps': plan['unresolved_gaps']})

        questions.append({'index': row['index'], 'video': row['video_path'],
            'task': row['source_task'], 'question': row['question'],
            'feasibility': report['feasibility'], 'quality_checked': quality_checked, 'testing_plan': plans,
            'models_considered': models, 'research_summary': report['research_summary'],
            'shortlisted_models': [{k: m[k] for k in ('model', 'url', 'proposed_for', 'rationale')}
                                  for m in models if m['decision'] in {'shortlist', 'conditional'}],
            'search_briefs': human_quality(report.get('search_briefs', [])),
            'discovery_leads': human_quality(report.get('discovery_leads', [])),
            'research_coverage': {('incomplete_requirements' if k == 'incomplete_requirement_ids' else k):
                                 ([requirements.get(r, r) for r in v] if k == 'incomplete_requirement_ids' else v)
                                 for k, v in row.get('research_coverage', {'status': 'legacy_not_audited'}).items()},
            'remaining_gaps': report['remaining_gaps']})

    unique_models = []
    for value in sorted(unique.values(), key=lambda v: v['model'].casefold()):
        value['question_indices'] = sorted(set(value['question_indices']))
        value['first_choice_for'] = sorted(set(value['first_choice_for']))
        value['decisions'] = sorted(value['decisions'])
        unique_models.append(value)
    return {'quality_policy_version': QUALITY_POLICY_VERSION,
            'notice': 'Only quality-checked candidates appear in first/fallback/complementary selections. Legacy choices are retained under unverified_models. No candidate has been tested on the video.',
            'question_count': len(questions), 'unique_model_count': len(unique_models),
            'unique_models': unique_models, 'questions': questions}


def write_reports_json(jsonl_path):
    """Atomically mirror JSONL plus a name-first model research view."""
    jsonl_path = Path(jsonl_path)
    records = []
    if jsonl_path.exists():
        for line_number, line in enumerate(jsonl_path.read_text().splitlines(), 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{jsonl_path}:{line_number}: invalid JSONL record') from exc
    destination = write_json_atomic(jsonl_path.with_suffix('.json'), records)
    write_json_atomic(jsonl_path.with_name('models.json'), model_view(records))
    return destination


def main():
    dataset = Path(os.environ.get('DATASET', str(ROOT / 'datasets/fable_test_data'))).resolve()
    workers = int(os.environ.get('WORKERS', '3'))
    timeout = int(os.environ.get('TIMEOUT', '3600'))
    if workers < 1 or timeout < 1:
        raise SystemExit('WORKERS and TIMEOUT must be positive')
    rows = select_questions(dataset, tasks=os.environ.get('TASKS', ''), video=os.environ.get('VIDEO', ''),
        qgrep=os.environ.get('QGREP', ''), limit=int(os.environ.get('LIMIT', '0')))
    if not rows:
        raise SystemExit('No matching questions')
    tag = os.environ.get('TAG') or ('requirements_probe_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', tag) or tag in {'.', '..'}:
        raise SystemExit('TAG must be a safe directory name')
    # VR_STAGE_OUT: an orchestrator's folder for this stage (default results/requirements_probe/<TAG>).
    out = Path(os.environ['VR_STAGE_OUT']) if os.environ.get('VR_STAGE_OUT') else ROOT / 'scripts/evaluation/results/requirements_probe' / tag
    print(f'Requirements probe: {len(rows)} questions; {workers} workers; {timeout}s per question', flush=True)
    print(f'Results: {out}', flush=True)
    print('Video inspection + general model web research; dataset/VSTAT lookup blocked. No answers, model downloads or GPU jobs.', flush=True)
    if os.environ.get('DRY_RUN') == '1':
        return
    if not llm_route.has_key():
        raise SystemExit(f'Export {llm_route.key_name()} in your shell before launching the probe')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('This TAG is already running; use its process or a separate TAG')
        run(rows, dataset, out, workers, timeout)


def run(rows, dataset, out, workers, timeout):
    output = out / 'reports.jsonl'
    recovery = select_recovery(out, rows, os.environ['RECOVER_TRACE']) if os.environ.get('RECOVER_TRACE') else None
    if output.exists():
        for line in output.read_text().splitlines():
            saved = json.loads(line)
            if saved.get('status') == 'complete' and (saved.get('schema_version') != 4 or saved.get('quality_policy_version') != QUALITY_POLICY_VERSION
                    or saved.get('workflow_version') != WORKFLOW_VERSION
                    or saved.get('research_policy_version') != RESEARCH_POLICY_VERSION
                    or saved.get('probe_variant') != ('ranked' if PROBE.name in {'video_mcp_probe_ranked', 'video_mcp_probe_ranked_v2', 'video_mcp_probe_ranked_v5'} else 'unranked')):
                raise ValueError('This TAG contains reports without the current model quality gate or web research policy. Use a new TAG; legacy results are not upgraded by resuming.')
    env = dict(os.environ)
    dsh_home = PROBE / 'dsh_home'
    env.update(VR_VIDEO_TOOL_DIR=str(PROBE), VR_VIDEO_PYTHON=str(V2 / '.venv/bin/python'),
               DSH_HOME=str(dsh_home), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    package = env.get('DSH_PACKAGE', '@deepseek-ai/dsh@0.2.1-rc.2')
    command = [str(Path(__file__).resolve().parents[1] / 'sandboxed_npx_v5'), '-y', package, '--profile', 'headless', '--patch', str(V2 / 'deepseek.patch.yml')] + llm_route.dsh_patch_args(env)
    config_env = {k: v for k, v in env.items() if not any(s in k.upper() for s in ('TOKEN', 'SECRET', 'API_KEY'))}
    checked = subprocess.run(command + ['--dump-config'], env=config_env,
                             capture_output=True, text=True, timeout=90)
    if checked.returncode:
        raise RuntimeError('DSH preflight failed; no paid probe started')
    verify(checked.stdout)
    output = out / 'reports.jsonl'
    completed = set()
    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            if row['status'] == 'complete':
                completed.add(row['key'])
    # Refresh the readable snapshot on every start, including already-complete runs.
    write_reports_json(output)
    pending = [r for r in rows if r['key'] not in completed]
    print(f'{len(completed)} completed keys already recorded; {len(pending)} selected questions pending', flush=True)
    write_lock = threading.Lock(); process_lock = threading.Lock()
    stopping = threading.Event(); processes = set()

    def kill(proc):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def evaluate(row):
        if stopping.is_set():
            return
        trace = out / 'traces' / f"{row['index']:04d}_{row['key'][:12]}" / uuid.uuid4().hex[:12]
        workspace = trace / 'workspace'; workspace.mkdir(parents=True)
        write_json_atomic(workspace / 'probe_research_policy.json', {
            'version': RESEARCH_POLICY_VERSION, 'questions': [row['question']],
            'video_names': [Path(row['video_path']).name],
            'blocked_terms': [dataset.name] + list(filter(None, os.environ.get('VR_PROBE_BLOCKED_TERMS', '').split(',')))})
        video = workspace / 'input.mp4'
        started = time.monotonic()
        record = {**row, 'status': 'failed', 'trace_dir': str(trace),
                  'mode': 'requirements_probe', 'started_at': datetime.now(timezone.utc).isoformat()}
        proc = None
        try:
            shutil.copy2(dataset / row['video_path'], video)
            prompt = prompt_for(row)
            if recovery:
                record['recovery'] = restore_research(recovery, workspace)
                prompt += RECOVERY_GUIDANCE
            (trace / 'prompt.txt').write_text(prompt)
            with (trace / 'stdout.txt').open('w') as stdout, (trace / 'stderr.txt').open('w') as stderr:
                def launch(argv, remaining):
                    with process_lock:
                        if stopping.is_set():
                            raise InterruptedError('Probe stopped')
                        proc = subprocess.Popen(argv, cwd=workspace, env=env,
                            stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True)
                        processes.add(proc)
                    try:
                        return proc.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        kill(proc); proc.wait()
                        raise RuntimeError('Probe timed out; partial research retained, not counted as a completed report')
                    finally:
                        with process_lock:
                            processes.discard(proc)
                code = run_with_json_recovery(command + [prompt], workspace=workspace, trace_dir=trace,
                    env=env, deadline=started+timeout, launch=launch, stdout=stdout, stderr=stderr)
                if code != 0:
                    raise RuntimeError(f'DSH exited {code}; see stderr.txt')
            if re.search(r'^\s*(?:[>*-]\s*)?ANSWER\s*:', (trace / 'stdout.txt').read_text(), re.I | re.M):
                raise RuntimeError('Probe emitted an ANSWER line; inspect trace for instruction noncompliance')
            report_path = workspace / 'probe_report.json'
            if not report_path.exists():
                raise RuntimeError('No validated report submitted; free-text stdout is not accepted as a report')
            value = json.loads(report_path.read_text())
            # Remove server-added repository metadata before validating against the strict model.
            payload = value['report']
            for candidate in payload['external_candidates']:
                candidate.pop('repository', None)
            value = validate_report(payload, workspace)
            record.update(status='complete', **value)
            cache = publication_audit(workspace, 'probe', publish_research, value, env=env)
            if cache: record['research_cache'] = cache
            (trace / 'report.md').write_text(report_markdown(row, value))
        except Exception as exc:
            record['error'] = type(exc).__name__ + ': ' + str(exc)[:1200]
        finally:
            try:
                record['session_files'] = preserve_sessions(dsh_home, workspace, trace)
            except Exception as exc:
                record['session_preservation_error'] = str(exc)[:300]
            video.unlink(missing_ok=True)
            record['wall_seconds'] = round(time.monotonic() - started, 1)
        if not stopping.is_set():
            with write_lock:
                with output.open('a') as stream:
                    stream.write(json.dumps(record) + '\n'); stream.flush()
                write_reports_json(output)
                print(f"[{row['index']}] {row['source_task']}: {record['status']} ({record['wall_seconds']}s)" +
                      (' ' + record['error'] if record.get('error') else ''), flush=True)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    try:
        list(pool.map(evaluate, pending))
    except KeyboardInterrupt:
        stopping.set()
        with process_lock:
            for proc in processes:
                kill(proc)
        print('Interrupted; completed reports preserved. Resume with the same TAG.', flush=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    main()
