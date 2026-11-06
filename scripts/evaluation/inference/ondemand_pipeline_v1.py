"""ondemand_v1, one question: a single answering stage whose agent can request capabilities on demand.

  1. empty handoff (nothing is prepared before answering)
  2. the capability broker starts for this question (outside the answering sandbox)
  3. answering: v5 answering stage + capability tools (expanded_evaluation_ondemand_v1.py)
  4. the broker and everything it started are stopped; strict and MRA grading
Folder (--root): pipeline.json, handoff.json, broker.log, capabilities/ (requests, status, per-request stages),
answer/ (trace, predictions, grades). Rerunning resumes: a complete question is skipped.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / 'scripts/evaluation'
PYTHON = ROOT / 'tools/video_mcp_v2/.venv/bin/python'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import expanded_pipeline_v5 as pipeline  # noqa: E402
from sam3_jobs import write_json  # noqa: E402


def prompt_extra(out):
    """The capability text, after any extra text the launcher already set (e.g. --whisper's environment line)."""
    parts = [Path(os.environ['VR_PROMPT_EXTRA_FILE']).read_text().strip()] if os.environ.get('VR_PROMPT_EXTRA_FILE') else []
    parts.append((EVAL / 'inference/ondemand_v1_prompt.txt').read_text().strip())
    path = out / 'prompt_extra.txt'
    path.write_text('\n\n'.join(parts) + '\n')
    return path


def run(args):
    cfg = pipeline.settings(EVAL / 'expanded_pipeline.yaml')
    dataset = args.dataset.resolve()
    question = pipeline.questions(dataset, [args.index])[0]
    out = args.root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'pipeline.json'
    identity = dict(harness='ondemand_v1', dataset=str(dataset), question=question,
                    research_cache=str(args.research_cache.resolve()) if args.research_cache else None)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(fingerprint=fingerprint, stages={})
    if state['fingerprint'] != fingerprint:
        raise ValueError('This folder belongs to a different question or setup; use a new --root')
    if state.get('status') == 'complete':
        print('Already complete: ' + state['predictions'], flush=True)
        return
    handoff = out / 'handoff.json'
    write_json(handoff, [dict(index=question['index'], key=question['key'], status='not_needed', models=[],
                              source_sha256=hashlib.sha256((dataset / question['video_path']).read_bytes()).hexdigest(),
                              trace_dir=None, requirements=[], remaining_gaps=[], built_tools=[], research_brief={})])
    queue = out / 'capabilities'
    queue.mkdir(exist_ok=True)
    broker_argv = [str(PYTHON), '-u', str(EVAL / 'inference/capability_broker_v1.py'), '--queue', str(queue),
                   '--dataset', str(dataset), '--index', str(args.index)]
    if args.research_cache:
        broker_argv += ['--research-cache', str(args.research_cache.resolve())]
    env = dict(os.environ)
    for key in ('VIDEO', 'TASKS', 'QGREP', 'LIMIT', 'RECOVER_TRACE', 'EVAL_INDICES', 'VR_EXTERNAL_REPORT', 'DRY_RUN'):
        env.pop(key, None)
    with (out / 'broker.log').open('a') as log:
        broker = subprocess.Popen(broker_argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    state['stages']['broker'] = dict(pid=broker.pid, started_at=datetime.now(timezone.utc).isoformat())
    write_json(state_path, state)
    try:
        answer_env = dict(env, VR_STAGE_OUT=str(out / 'answer'), VR_CAPABILITY_QUEUE=str(queue),
                          VR_PROMPT_EXTRA_FILE=str(prompt_extra(out)))
        with (out / 'answer.log').open('a') as log:
            code = subprocess.run([str(PYTHON), str(EVAL / 'inference/expanded_evaluation_ondemand_v1.py'),
                                   '--inference', str(handoff), '--dataset', str(dataset), '--index', str(args.index),
                                   '--workers', '1', '--timeout', str(cfg['timeouts']['answer']), '--tag', args.tag],
                                  cwd=ROOT, env=answer_env, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        try:   # the broker and every stage it started share its process group
            os.killpg(broker.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        broker.wait()
    state['stages']['answer'] = dict(returncode=code, log=str(out / 'answer.log'))
    write_json(state_path, state)
    if code:
        raise SystemExit('Answering needs attention; see answer.log. Rerun to resume.')
    predictions = out / 'answer' / f'agent_predictions_deepseek_{args.tag}.jsonl'
    for label, script in (('strict', 'grade.py'), ('mra', 'grade_lmms_eval.py')):
        if cfg['grading'].get(label):
            subprocess.run([str(PYTHON), str(EVAL / 'grading' / script), str(predictions)], cwd=ROOT, check=True)
    state.update(status='complete', predictions=str(predictions))
    write_json(state_path, state)
    print('Pipeline complete: ' + str(predictions), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--index', type=int, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--research-cache', type=Path)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('This question is already running')
        run(args)


if __name__ == '__main__':
    main()
