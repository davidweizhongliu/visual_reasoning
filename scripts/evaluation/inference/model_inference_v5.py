# v5 copy of model_inference.py (with the OpenRouter route): identical except sandboxed_npx_v5 and v5 footage labels.
"""Integrate acquired checkpoints with the existing Slurm executor; no task answering."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / 'tools/video_mcp_inference'
sys.path.insert(0, str(TOOL))
import bootstrap
from handoff import select, stage
from inference_stage import InferenceStage, GUIDANCE
from settings import config
from storage import atomic_json, digest
from verify_profile import verify
from model_downloads import preserve_session
from orchestration import drive
from json_recovery import run_with_json_recovery
from model_library import publication_audit, publish_attempts, publish_inference, publish_ratings
# v5: footage labels '<type>:<activity>' for the ratings published to the research cache (process-local).
sys.path.append(str(ROOT / 'tools/video_mcp_probe_ranked_v5'))
import footage  # noqa: E402
footage.install()
import llm_route  # noqa: E402


def run(rows, out, settings):
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    path = out / 'run.json'
    if path.exists() and json.loads(path.read_text())['fingerprint'] != fingerprint:
        raise ValueError('TAG belongs to different selections/configuration; use a new TAG')
    atomic_json(path, dict(fingerprint=fingerprint, settings=settings, selections=rows))
    output = out / 'inference.json'
    saved = json.loads(output.read_text()) if output.exists() else []
    pending = []
    for row in rows:
        previous = next((r for r in saved if r['key'] == row['key']), {})
        valid = previous.get('status') == 'complete'
        for model in previous.get('models', []):
            if model.get('status') != 'inferred': valid = False; break
            p = Path(model['results_path']) / 'predictions.json'
            if not p.is_file() or p.is_symlink() or digest(p) != model['predictions_sha256']: valid = False; break
        if not valid: pending.append(row)
    if not pending:
        print('All selected inference reports are complete and prediction hashes verified.')
        return
    if not llm_route.has_key():
        raise ValueError(f'Export {llm_route.key_name()} in your shell before launching the inference agent')
    env = dict(os.environ, VR_VIDEO_TOOL_DIR=str(TOOL),
        VR_VIDEO_PYTHON=str(ROOT / 'tools/video_mcp_v2/.venv/bin/python'),
        DSH_HOME=str(TOOL / 'dsh_home'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    command = [str(Path(__file__).resolve().parents[1] / 'sandboxed_npx_v5'), '-y', env.get('DSH_PACKAGE', '@deepseek-ai/dsh@0.2.1-rc.2'),
        '--profile', 'headless', '--patch', str(ROOT / 'tools/video_mcp_v2/deepseek.patch.yml')] + llm_route.dsh_patch_args(env)
    checked = subprocess.run(command + ['--dump-config'], capture_output=True, text=True, timeout=90,
        env={k:v for k,v in env.items() if not any(s in k.upper() for s in ('TOKEN','SECRET','API_KEY'))})
    if checked.returncode: raise RuntimeError('Inference profile preflight failed before any paid request')
    verify(checked.stdout)
    lock = threading.Lock(); running = set(); stopping = threading.Event()

    def kill(proc):
        try: os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError: pass

    def evaluate(row):
        trace = out / 'traces' / f"{row['index']:04d}_{row['key'][:12]}"
        workspace = trace / 'workspace'
        record = dict(index=row['index'], key=row['key'], question=row['question'], status='failed',
            trace_dir=str(trace), download_report=row['download_report'], download_sha256=row['download_sha256'])
        started = time.monotonic()
        try:
            if stopping.is_set(): return
            stage(row, workspace)

            def launch(turn, remaining):
                attempt = 1
                while (trace / f'attempt_{attempt:03d}').exists(): attempt += 1
                log = trace / f'attempt_{attempt:03d}'; log.mkdir()
                prompt = GUIDANCE + '\nInspect inference_catalog and saved requests/validations first. '
                prompt += 'The runner has waited for existing jobs to become terminal. Inspect results or failure logs; '
                prompt += 'finish with submit_inference_report, or yield after submitting jobs that are still pending.'
                (log / 'prompt.txt').write_text(prompt)
                with (log / 'stdout.txt').open('w') as stdout, (log / 'stderr.txt').open('w') as stderr:
                    deadline = time.monotonic() + remaining
                    def execute(argv, budget):
                        with lock:
                            if stopping.is_set(): raise InterruptedError('Runner stopped')
                            proc = subprocess.Popen(argv, cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                                stdout=stdout, stderr=stderr, start_new_session=True)
                            running.add(proc)
                        try:
                            return proc.wait(timeout=budget)
                        except subprocess.TimeoutExpired:
                            kill(proc); proc.wait()
                            raise ValueError('Agent timed out. Slurm jobs are retained; resume the SAME tag to poll them.')
                        finally:
                            with lock: running.discard(proc)
                    try:
                        return run_with_json_recovery(command + [prompt], workspace=workspace, trace_dir=log,
                            env=env, deadline=deadline, launch=execute, stdout=stdout, stderr=stderr)
                    finally:
                        try: preserve_session(workspace, log, env['DSH_HOME'])
                        except OSError as exc: record['session_preservation_error'] = str(exc)[:300]

            record.update(drive(workspace, InferenceStage, launch, stopping,
                started + settings['timeout'], 2 + 2 * (settings['max_attempts'] + settings['max_local_attempts']) * len(row['models']),
                notify=lambda message: print(f"[{row['index']}] {message}", flush=True)))
            if record.get('status') in {'complete', 'blocked'}:
                cache = publication_audit(workspace, 'inference', publish_inference, record, settings['job_root'], env=env)
                if cache: record['research_cache'] = cache
                # Validation verdicts become priors for later runs only (published after this stage).
                ratings = publication_audit(workspace, 'inference_rating', publish_ratings, record, env=env)
                if ratings: record['research_cache_ratings'] = ratings
                # Unfinished integrations: the latest recipe and error, to resume from next time.
                attempts = publication_audit(workspace, 'inference_attempt', publish_attempts, record, settings['job_root'], env=env)
                if attempts: record['research_cache_attempts'] = attempts
        except Exception as exc:
            record.update(status='failed', error=type(exc).__name__ + ': ' + str(exc)[:1500])
        finally:
            record['wall_seconds'] = round(time.monotonic()-started, 1)
            if workspace.exists():
                try: record['session_files'] = preserve_session(workspace, trace, env['DSH_HOME'])
                except OSError as exc: record['session_preservation_error'] = str(exc)[:300]
        with lock:
            saved[:] = [r for r in saved if r['key'] != row['key']]
            saved.append(record); saved.sort(key=lambda r:r['index'])
            atomic_json(output, saved)
            print(f"[{row['index']}] inference: {record['status']} ({record['wall_seconds']}s)", flush=True)

    pool = ThreadPoolExecutor(max_workers=settings['workers'])
    try:
        list(pool.map(evaluate, pending))
    except KeyboardInterrupt:
        stopping.set()
        with lock:
            for proc in running: kill(proc)
        print('Agent stopped; Slurm jobs retained. Resume the same TAG to continue.', flush=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if any(r['status'] != 'complete' for r in saved if r['key'] in {row['key'] for row in rows}):
        raise SystemExit('Some integrations remain blocked/failed. Inspect inference.json and resume with the same TAG.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--downloads', type=Path, required=True, help='Download run directory or downloads.json')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--index', type=int)
    parser.add_argument('--model', action='append', help='Exact downloaded owner/repository, repeatable')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--timeout', type=int)
    parser.add_argument('--tag', default=os.environ.get('TAG'))
    parser.add_argument('--dry-run', action='store_true', default=os.environ.get('DRY_RUN') == '1')
    args = parser.parse_args()
    settings = config(args.config)
    for name, env_key in [('workers','WORKERS'), ('timeout','TIMEOUT')]:
        value = getattr(args, name)
        settings[name] = value if value is not None else int(os.environ.get(env_key, settings[name]))
        if settings[name] < 1: raise ValueError(name + ' must be positive')
    rows = select(args.downloads, settings, args.index, args.model)
    tag = args.tag or 'model_inference_' + datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d_%H%M%S')
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', tag): raise ValueError('TAG must be a safe directory name')
    # VR_STAGE_OUT: an orchestrator's folder for this stage (default results/model_inference/<TAG>).
    out = Path(os.environ['VR_STAGE_OUT']) if os.environ.get('VR_STAGE_OUT') else ROOT / 'scripts/evaluation/results/model_inference' / tag
    print(json.dumps(dict(workers=settings['workers'], queue_mode=settings['queue_mode'],
        timeout_seconds=settings['timeout'], output=str(out / 'inference.json'),
        selected=[dict(index=r['index'], models=[m['model'] for m in r['models']]) for r in rows]), indent=2))
    if args.dry_run: return
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('This inference TAG is already running')
        run(rows, out, settings)


if __name__ == '__main__': main()
