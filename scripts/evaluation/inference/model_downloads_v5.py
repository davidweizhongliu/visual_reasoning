# v5 copy of model_downloads.py (with the OpenRouter route): identical except that agents run in sandboxed_npx_v5.
"""Consume completed probe reports and download selected, documented checkpoints.

No dataset loading, gold answers, video inspection, installation or inference.
All persistent output reports are ordinary, indented JSON.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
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
TOOL = ROOT / 'tools/video_mcp_download'
sys.path.insert(0, str(TOOL))
import bootstrap  # noqa: F401,E402
from acquisition import Downloads, GUIDANCE
from storage import atomic_json, config, digest, ModelStore
from verify_profile import verify
from json_recovery import run_with_json_recovery
from model_library import publication_audit, publish_downloads
from model_quality import QUALITY_POLICY_VERSION, license_permits_use, quality_for
from research_workflow import WORKFLOW_VERSION
from web_research import RESEARCH_POLICY_VERSION
import llm_route  # noqa: E402


def runnable(candidate):
    q = candidate.get('quality') or {}
    return (q.get('weights_status') == 'available' and bool(q.get('weights_citations'))
            and q.get('inference_status') == 'documented' and bool(q.get('inference_citations'))
            and license_permits_use(q))


def select(probe, *, index=None, models=None, include_conditional=False):
    path = Path(probe).resolve()
    if path.is_dir():
        path /= 'reports.json'
    if path.suffix == '.jsonl':
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError('Use the probe reports.json (array of question reports), not models.json')
    latest = {}
    for row in rows:
        if row.get('status') == 'complete':
            latest[row['key']] = row
    selected = []
    for row in latest.values():
        if index is not None and row.get('index') != index:
            continue
        if (row.get('schema_version') != 4 or row.get('quality_policy_version') != QUALITY_POLICY_VERSION
                or row.get('workflow_version') != WORKFLOW_VERSION
                or row.get('research_policy_version') != RESEARCH_POLICY_VERSION):
            raise ValueError('Download stage requires a completed probe with the current quality/research policy')
        report = row['report']
        requirements = {r['id']: r for r in report['requirements']}
        referenced = {c['repository_id'] for p in report.get('requirement_plans', [])
                      for c in ([p.get('first_candidate')] + p.get('fallback_candidates', [])
                                + p.get('complementary_tools', [])) if c and c.get('repository_id')}
        candidates = []
        for c in report['external_candidates']:
            if c['decision'] not in ({'shortlist', 'conditional'} if include_conditional else {'shortlist'}):
                continue
            if report.get('requirement_plans') and c['repository_id'] not in referenced:
                continue
            repo = c['repository']
            if models and repo['repo_id'] not in models:
                continue
            if c['decision'] == 'conditional':
                # Inference validation tests uncertain fit; only runnability must be documented.
                if not runnable(c):
                    continue
            elif not any(quality_for(c, rid)['eligible'] for rid in c['requirement_ids']):
                raise ValueError('Selected candidate no longer passes the documented quality checks: ' + repo['repo_id'])
            candidates.append({k: c[k] for k in ['repository_id', 'repository', 'decision', 'rationale',
                'weights_availability', 'inputs_and_outputs', 'training_domain_fit', 'integration_or_retraining']})
            candidates[-1]['requirements'] = [requirements[rid] for rid in c['requirement_ids']]
        if candidates:
            trace = Path(row['trace_dir'])
            if not trace.is_absolute():
                trace = ROOT / trace
            workspace = trace / 'workspace'
            if not (workspace / 'model_repositories.json').is_file():
                raise ValueError('Probe source documents are missing: ' + str(workspace))
            selected.append(dict(index=row['index'], key=row['key'], candidates=candidates,
                                 source_workspace=str(workspace), probe_report=str(path),
                                 probe_sha256=digest(path)))
    if not selected:
        raise ValueError('No selected shortlisted models. Check --index/--model or use --include-conditional explicitly.')
    missing = set(models or []) - {c['repository']['repo_id'] for row in selected for c in row['candidates']}
    if missing:
        raise ValueError('Requested models are absent/ineligible for this selection: ' + ', '.join(sorted(missing)))
    return sorted(selected, key=lambda row: row['index'])


def stage(row, workspace):
    workspace.mkdir(parents=True, exist_ok=True)
    source = Path(row['source_workspace'])
    # Copy documentation state only; no video, dataset or raw answers enter this stage.
    for name in ('model_repositories.json', 'probe_research_policy.json'):
        path = source / name
        if path.is_file():
            shutil.copy2(path, workspace / name)
    atomic_json(workspace / 'download_selection.json', row)


def preserve_session(workspace, trace, dsh_home):
    mangled = '--' + str(workspace).strip('/').replace('/', '-') + '--'
    source = Path(dsh_home) / 'sessions' / mangled
    names = []
    for path in source.glob('*/session.v*.jsonl.zstd'):
        name = 'session-' + path.parent.name + '-' + path.name
        shutil.copy2(path, trace / name)
        names.append(name)
    return names


def run(rows, out, settings, workers, timeout):
    out.mkdir(parents=True, exist_ok=True)
    output = out / 'downloads.json'
    settings_hash = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(dict(rows=rows, config=settings_hash), sort_keys=True).encode()).hexdigest()
    run_path = out / 'run.json'
    if run_path.exists() and json.loads(run_path.read_text())['fingerprint'] != fingerprint:
        raise ValueError('This TAG belongs to different probe selections/config. Use a new TAG.')
    atomic_json(run_path, dict(fingerprint=fingerprint, settings=settings, selections=rows))
    saved = json.loads(output.read_text()) if output.exists() else []
    completed = set()
    for record in saved:
        if record.get('status') == 'complete':
            files = [f for model in record['models'] for f in model.get('files', [])]
            weightless = all(m.get('code_only') for m in record['models'] if m.get('status') == 'complete')
            if (files or weightless) and all(Path(f['local_path']).is_file() and digest(f['local_path']) == f['sha256'] for f in files):
                completed.add(record['key'])
    pending = [r for r in rows if r['key'] not in completed]
    if not pending:
        print('All selected model downloads are already complete and verified.')
        return
    if not llm_route.has_key():
        raise ValueError(f'Export {llm_route.key_name()} in your shell before launching the download agent')
    env = dict(os.environ)
    env.update(VR_VIDEO_TOOL_DIR=str(TOOL), VR_VIDEO_PYTHON=str(ROOT / 'tools/video_mcp_v2/.venv/bin/python'),
               VR_MODEL_DOWNLOAD_CONFIG=settings['path'], DSH_HOME=str(TOOL / 'dsh_home'),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    command = [str(Path(__file__).resolve().parents[1] / 'sandboxed_npx_v5'), '-y', env.get('DSH_PACKAGE', '@deepseek-ai/dsh@0.2.1-rc.2'),
               '--profile', 'headless', '--patch', str(ROOT / 'tools/video_mcp_v2/deepseek.patch.yml')] + llm_route.dsh_patch_args(env)
    checked = subprocess.run(command + ['--dump-config'], capture_output=True, text=True, timeout=90,
        env={k: v for k, v in env.items() if not any(s in k.upper() for s in ('TOKEN', 'SECRET', 'API_KEY'))})
    if checked.returncode:
        raise RuntimeError('Download-agent profile preflight failed; no paid request started')
    verify(checked.stdout)
    lock = threading.Lock(); running = set(); stopping = threading.Event()

    def kill(proc):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def evaluate(row):
        trace = out / 'traces' / f"{row['index']:04d}_{row['key'][:12]}" / uuid.uuid4().hex[:12]
        workspace = trace / 'workspace'
        record = dict(index=row['index'], key=row['key'], status='failed', trace_dir=str(trace),
                      probe_report=row['probe_report'], probe_sha256=row['probe_sha256'])
        started = time.monotonic()
        try:
            if stopping.is_set():
                return
            stage(row, workspace)
            prompt = GUIDANCE + '\nAcquire only the selected models in download_catalog; finish with submit_download_report.'
            (trace / 'prompt.txt').write_text(prompt)
            with (trace / 'stdout.txt').open('w') as stdout, (trace / 'stderr.txt').open('w') as stderr:
                def launch(argv, remaining):
                    with lock:
                        if stopping.is_set():
                            raise InterruptedError('Download runner stopped')
                        proc = subprocess.Popen(argv, cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                                                stdout=stdout, stderr=stderr, start_new_session=True)
                        running.add(proc)
                    try:
                        return proc.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        kill(proc); proc.wait()
                        raise ValueError('Download stage timed out; completed cached files are reusable')
                    finally:
                        with lock:
                            running.discard(proc)
                code = run_with_json_recovery(command + [prompt], workspace=workspace, trace_dir=trace,
                    env=env, deadline=started+timeout, launch=launch, stdout=stdout, stderr=stderr)
            if code:
                raise ValueError(f'DSH exited {code}; see stderr.txt')
            if not (workspace / 'download_report.json').is_file():
                raise ValueError('No tool-validated download report submitted')
            # Re-verify saved hashes rather than trusting the agent final prose.
            report = Downloads(workspace, settings).submit()
            record.update(report)
            cache = publication_audit(workspace, 'download', publish_downloads, report, env=env)
            if cache: record['research_cache'] = cache
        except Exception as exc:
            record.update(status='failed', error=type(exc).__name__ + ': ' + str(exc)[:1200])
        finally:
            record['wall_seconds'] = round(time.monotonic()-started, 1)
            if trace.exists():
                try:
                    record['session_files'] = preserve_session(workspace, trace, env['DSH_HOME'])
                except OSError as exc:
                    record['session_preservation_error'] = str(exc)[:300]
        with lock:
            saved[:] = [r for r in saved if r['key'] != row['key']]
            saved.append(record); saved.sort(key=lambda r: r['index'])
            atomic_json(output, saved)
            print(f"[{row['index']}] downloads: {record['status']} ({record['wall_seconds']}s)", flush=True)

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        list(pool.map(evaluate, pending))
    except KeyboardInterrupt:
        stopping.set()
        with lock:
            for proc in running:
                kill(proc)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if any(r.get('status') != 'complete' for r in saved if r['key'] in {row['key'] for row in rows}):
        raise SystemExit('Some downloads remain blocked/failed; inspect downloads.json and resume with the same TAG.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True, help='Completed probe directory or reports.json')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--index', type=int)
    parser.add_argument('--model', action='append', help='Exact selected owner/repository; repeatable')
    parser.add_argument('--include-conditional', action='store_true', default=None)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--timeout', type=int)
    parser.add_argument('--tag', default=os.environ.get('TAG'))
    parser.add_argument('--dry-run', action='store_true', default=os.environ.get('DRY_RUN') == '1')
    args = parser.parse_args()
    settings = config(args.config)
    rows = select(args.probe, index=args.index, models=args.model,
                  include_conditional=settings['include_conditional'] if args.include_conditional is None else args.include_conditional)
    workers = args.workers if args.workers is not None else int(os.environ.get('WORKERS', settings['workers']))
    timeout = args.timeout if args.timeout is not None else int(os.environ.get('TIMEOUT', settings['agent_timeout']))
    if workers < 1 or timeout < 1:
        raise ValueError('workers and timeout must be positive')
    tag = args.tag or 'model_downloads_' + datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d_%H%M%S')
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', tag):
        raise ValueError('TAG must be a safe directory name')
    # VR_STAGE_OUT: an orchestrator's folder for this stage (default results/model_downloads/<TAG>).
    out = Path(os.environ['VR_STAGE_OUT']) if os.environ.get('VR_STAGE_OUT') else ROOT / 'scripts/evaluation/results/model_downloads' / tag
    print(json.dumps(dict(storage=ModelStore(settings).status(), workers=workers, timeout_seconds=timeout,
        output=str(out / 'downloads.json'), selected=[dict(index=r['index'], models=[
            c['repository']['repo_id'] for c in r['candidates']]) for r in rows]), indent=2))
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('This download TAG is already running')
        run(rows, out, settings, workers, timeout)


if __name__ == '__main__':
    main()
