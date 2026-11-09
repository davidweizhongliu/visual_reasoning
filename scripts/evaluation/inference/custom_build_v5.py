"""v4 build stage: for every research plan with status build_custom_measurement, an agent writes, runs and
validates a measurement script (tools/video_mcp_build_v2) on the question's video; validated outputs go to the
answer stage. No answering and no gold: the agent sees the question only through research's measurement specs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / 'tools/video_mcp_build_v2'
sys.path[:0] = [str(TOOL), str(ROOT / 'tools/video_mcp_v2'), str(Path(__file__).resolve().parent)]
from sam3_jobs import write_json  # noqa: E402
from verify_profile import verify  # noqa: E402
from model_downloads import preserve_session  # noqa: E402
import measure  # noqa: E402
# The build server's guidance, loaded by file path: a plain "from server import" would return whichever module named
# server was imported first (model_downloads imports the download server), so the prompt would be the download
# stage's instructions (the v4 bug).
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location('_v5_build_server', TOOL / 'server.py')
_build_server = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_build_server)
GUIDANCE = _build_server.GUIDANCE

MAX_PROMPTS = 3   # the first prompt plus two continuations when specs are still without a verdict


def specs_for(row):
    """The measurement specs research asked for in this question's plans."""
    specs = []
    for plan in row['report'].get('requirement_plans', []):
        if plan.get('status') == 'build_custom_measurement':
            spec = dict(plan['measurement_spec'])
            specs.append(dict(spec, spec_id='S' + plan['requirement_id'], requirement_id=plan['requirement_id']))
    return specs


def selected(probe_rows):
    return [r for r in probe_rows if specs_for(r)]


def sha256(path):
    return measure.sha256_file(path)


def collect(workspace, trace, row, specs):
    """Copy each submitted tool (script, interface, validation record) out of the workspace; one entry per spec."""
    state_path = workspace / 'custom_build' / 'state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(verdicts={})
    found = []
    for spec in specs:
        verdict = state['verdicts'].get(spec['spec_id'])
        entry = dict(spec_id=spec['spec_id'], requirement_id=spec['requirement_id'], spec={k: spec.get(k) for k in SPEC_KEYS})
        if not verdict:
            found.append(dict(entry, status='failed', reason='No verdict was submitted'))
            continue
        if verdict['verdict'] in {'failed', 'unusable'}:
            found.append(dict(entry, status='failed', reason=verdict.get('limitations', '') or verdict['verdict']))
            continue
        run_dir = workspace / 'custom_build' / 'runs' / verdict['run_id']
        if sha256(run_dir / 'out' / 'measurement.json') != verdict['output_sha256']:
            found.append(dict(entry, status='failed', reason='Validated output changed after validation'))
            continue
        destination = trace / 'tools' / spec['spec_id']
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_dir / 'script.py', destination / 'script.py')
        shutil.copy2(run_dir / 'out' / 'measurement.json', destination / 'validation_output.json')
        write_json(destination / 'tool.json', verdict)
        found.append(dict(entry, status='validated', verdict=verdict['verdict'], results_path=str(destination),
                          script_sha256=sha256(destination / 'script.py'), tool=verdict['tool'],
                          limitations=verdict.get('limitations', ''), frame_checks=verdict['frame_checks'],
                          transformation_tests=verdict['transformation_tests'], validated_on=verdict['validated_on'],
                          recipe_id=verdict.get('recipe_id'), source_sha256=row['source_sha256']))
    return found


SPEC_KEYS = ('what', 'inputs', 'parameters', 'output_schema', 'validation_plan', 'specialists')


def stage_specialists(handoff, row, workspace):
    """The acquired models' stored outputs and rerun recipes, staged as in answering (external_model_* tools)."""
    if not handoff:
        return
    sys.path.insert(0, str(ROOT / 'tools/video_mcp_expanded_v5'))
    from external_results import ExternalResultsIndex
    index = ExternalResultsIndex(handoff)
    if row['key'] in index.rows:
        question = dict(video_path=row['video_path'], question=row['question'])
        index.stage(question, workspace / VIDEO_NAME(row), workspace)


def VIDEO_NAME(row):
    return 'input' + Path(row['video_path']).suffix


def run(rows, dataset, out, workers, timeout, handoff=None):
    out.mkdir(parents=True, exist_ok=True)
    output = out / 'builds.json'
    saved = json.loads(output.read_text()) if output.exists() else []
    pending = [r for r in rows if not any(s['key'] == r['key'] and s['status'] == 'complete' for s in saved)]
    if not pending:
        print('All builds complete.', flush=True)
        return
    try:   # the key the chosen LLM route needs (DeepSeek, OpenRouter, OpenAI or the Kaggle proxy)
        import llm_route
        has_key = llm_route.has_key()
    except ImportError:
        has_key = bool(os.environ.get('DEEPSEEK_API_KEY') or os.environ.get('OPENROUTER_API_KEY'))
    if not has_key:
        raise ValueError('Export the model API key in your shell before launching the build agent')
    measure.measure_python()   # fail early if the measurement interpreter lacks numpy/cv2
    env = dict(os.environ, VR_VIDEO_TOOL_DIR=str(TOOL), VR_VIDEO_PYTHON=str(ROOT / 'tools/video_mcp_v2/.venv/bin/python'),
               DSH_HOME=str(TOOL / 'dsh_home'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    # SAM3/D4RT requests from the build agent use the login-node GPU first, as the answer stage's do
    # (expanded_evaluation_v5.py); without these they went straight to the Slurm queue.
    for key, value in dict(VR_LOCAL_GPU_MAX_SECONDS='7200', VR_LOCAL_GPU_WAIT_SECONDS='21600',
                           VR_LOCAL_GPU_SLOTS='2').items():
        env.setdefault(key, value)
    command = [str(ROOT / 'scripts/evaluation/sandboxed_npx_v5'), '-y', env.get('DSH_PACKAGE', '@deepseek-ai/dsh@0.2.1-rc.2'),
               '--profile', 'headless', '--patch', str(ROOT / 'tools/video_mcp_v2/deepseek.patch.yml')]
    try:   # the OpenRouter route, where this checkout has it
        import llm_route
        command += llm_route.dsh_patch_args(env)
    except ImportError:
        pass
    checked = subprocess.run(command + ['--dump-config'], capture_output=True, text=True, timeout=90,
                             env={k: v for k, v in env.items() if not any(s in k.upper() for s in ('TOKEN', 'SECRET', 'API_KEY'))})
    if checked.returncode:
        raise RuntimeError('Build profile preflight failed before any paid request')
    verify(checked.stdout)
    lock = threading.Lock(); running = set(); stopping = threading.Event()

    def build(row):
        specs = specs_for(row)
        trace = out / 'traces' / f"{int(row['index']):04d}_{row['key'][:12]}"
        workspace = trace / 'workspace'
        record = dict(index=row['index'], key=row['key'], status='failed', trace_dir=str(trace),
                      source_sha256=row['source_sha256'])
        started = time.monotonic()
        try:
            workspace.mkdir(parents=True, exist_ok=True)
            video = workspace / VIDEO_NAME(row)
            if not video.exists():
                shutil.copy2(Path(dataset) / row['video_path'], video)
            if sha256(video) != row['source_sha256']:
                raise ValueError('Video differs from the one research inspected')
            # Scripts have no time limit of their own: only this stage's deadline bounds them.
            stage_specialists(handoff, row, workspace)
            write_json(workspace / 'build_brief.json', dict(video=video.name, specs=specs,
                       deadline_epoch=time.time() + timeout - (time.monotonic() - started)))
            for attempt in range(1, MAX_PROMPTS + 1):
                state_path = workspace / 'custom_build' / 'state.json'
                done = set(json.loads(state_path.read_text())['verdicts']) if state_path.exists() else set()
                if {s['spec_id'] for s in specs} <= done or stopping.is_set():
                    break
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 60:
                    break
                prompt = GUIDANCE + ('\nStart with build_brief.' if attempt == 1 else
                                     '\nContinue: earlier work is saved (build_brief shows submitted specs). '
                                     'Submit a verdict or give up for every remaining spec.')
                log = trace / f'attempt_{attempt:03d}'; log.mkdir(parents=True, exist_ok=True)
                (log / 'prompt.txt').write_text(prompt)
                with (log / 'stdout.txt').open('w') as stdout, (log / 'stderr.txt').open('w') as stderr:
                    with lock:
                        proc = subprocess.Popen(command + [prompt], cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                                                stdout=stdout, stderr=stderr, start_new_session=True)
                        running.add(proc)
                    try:
                        proc.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                    finally:
                        with lock: running.discard(proc)
                        try: preserve_session(workspace, log, env['DSH_HOME'])
                        except OSError: pass
            record['tools'] = collect(workspace, trace, row, specs)
            record['status'] = 'complete'
        except Exception as exc:
            record.update(status='failed', error=type(exc).__name__ + ': ' + str(exc)[:1500])
        record['wall_seconds'] = round(time.monotonic() - started, 1)
        with lock:
            saved[:] = [r for r in saved if r['key'] != row['key']]
            saved.append(record); saved.sort(key=lambda r: int(r['index']))
            write_json(output, saved)
            print(f"[{row['index']}] build: {record['status']} "
                  f"({sum(m['status'] == 'validated' for m in record.get('tools', []))} tools validated, {record['wall_seconds']}s)", flush=True)

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        list(pool.map(build, pending))
    except KeyboardInterrupt:
        stopping.set()
        with lock:
            for proc in running:
                try: os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError: pass
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if any(r['status'] != 'complete' for r in saved if r['key'] in {row['key'] for row in rows}):
        raise SystemExit('Some builds failed; inspect builds.json and resume the same stage.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True, help='probe_inputs.json of the pipeline')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--timeout', type=int, default=90000)
    parser.add_argument('--handoff', type=Path, help='Pre-build handoff (acquired models) to stage for the build agent')
    args = parser.parse_args()
    rows = selected(json.loads(args.probe.read_text()))
    out = Path(os.environ['VR_STAGE_OUT']) if os.environ.get('VR_STAGE_OUT') else args.probe.resolve().parent / 'builds'
    print(json.dumps(dict(questions=[r['index'] for r in rows], output=str(out / 'builds.json'))), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('This build stage is already running')
        run(rows, args.dataset, out, args.workers, args.timeout, args.handoff)


if __name__ == '__main__':
    main()
