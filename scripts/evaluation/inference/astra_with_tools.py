"""Arm C: GPT-6 Astra (Codex CLI) answering with the expanded answering-stage tools.

Each question gets a workspace staged exactly as the DeepSeek answering stage stages it (the
source video plus the handoff's external-model outputs). Codex runs with the expanded MCP
tool server attached, in addition to its own shell (ffmpeg included). With --block-ffmpeg,
ffmpeg/ffprobe on its PATH are stubs that refuse and point to the video tools (the tool
server keeps the real PATH), approximating the DeepSeek harness, which has no shell.
No workflow guidance, evidence gate or reviewer: Astra's normal prompt plus one sentence
naming the tools, and its final ANSWER line is scored. Credentials: only Codex's own auth
(CODEX_HOME); the child environment is built explicitly.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / 'scripts/evaluation'
TOOLS = ROOT / 'tools'
PYTHON = TOOLS / 'video_mcp_v2/.venv/bin/python'
CODEX = Path.home() / '.local/bin/codex'
sys.path[:0] = [str(TOOLS / 'video_mcp_expanded'), str(TOOLS / 'video_mcp_v2'), str(TOOLS / 'video_mcp_probe')]

TOOLS_LINE = ('Video tools (mcp__video__*) are available: frame and sequence inspection, dense scans, '
              'SAM3 segmentation/tracking, D4RT point tracking, audio proposals, and outputs of external '
              'models prepared for this video (external_model_catalog). Use any of them.')
TOOLS_LINE_NO_MODELS = ('Video tools (mcp__video__*) are available: frame and sequence inspection, dense scans, '
                        'SAM3 segmentation/tracking, D4RT point tracking and audio proposals. Use any of them.')
ANSWER_LINE = re.compile(r'^\s*ANSWER:\s*(.+?)\s*$', re.M)


def prompt_for(q, video_name, models=True):
    """Astra's normal prompt (as in agent_evaluation.build_prompt, no suffix) plus the tools line."""
    question, instruction = q['question'], 'Answer with a single number.'
    if q['answer_type'] == 'mcq':
        if '(A)' not in question:
            question += '\n\n' + '\n'.join(f'({chr(65 + i)}) {c}' for i, c in enumerate(q['choices']))
        instruction = 'Answer with the letter of the correct option.'
    return (f'The video file {video_name} is in your working directory.\n\n'
            f'Watch it and answer this question:\n\n{question}\n\n{instruction}\n\n'
            f'{TOOLS_LINE if models else TOOLS_LINE_NO_MODELS}\n\n'
            'End your reply with a final line in exactly this form, nothing after it:\nANSWER: <your answer>')


BLOCKED = ('ffmpeg', 'ffprobe', 'ffplay', 'gst-launch-1.0', 'python', 'python3')
BYPASS = re.compile(r'(/usr/bin/(?:ffmpeg|ffprobe|ffplay|python3?[0-9.]*)|import cv2|cv2\.VideoCapture|imageio|import av\b|'
                    r'av\.open|gst-launch|decord|moviepy|pyav)', re.I)


def full_harness_prompt(q, video_name):
    """What the DeepSeek answering stage sends: question, the integrity/exact-count suffix, and the
    answering-stage tool intro plus workflow guidance before the answer contract."""
    import yaml
    import tracking_workflow  # the expanded package's version (external models + v2 guidance)
    suffix = (yaml.safe_load((EVAL / 'config_v2.yaml').read_text())['agents']['deepseek'].get('prompt_suffix') or '').strip()
    question, instruction = q['question'], 'Answer with a single number.'
    if q['answer_type'] == 'mcq':
        if '(A)' not in question:
            question += '\n\n' + '\n'.join(f'({chr(65 + i)}) {c}' for i, c in enumerate(q['choices']))
        instruction = 'Answer with the letter of the correct option.'
    guidance = tracking_workflow.VIDEO_TOOLS_INTRO + tracking_workflow.TRACKING_GUIDANCE
    return (f'The video file {video_name} is in your working directory.\n\n'
            f'Watch it and answer this question:\n\n{question}\n\n{instruction}\n\n{suffix}\n\n{guidance}\n\n'
            'End your reply with a final line in exactly this form, nothing after it:\nANSWER: <your answer>')


def child_env(stub_dir, block=False):
    """Explicit environment: no API keys except what Codex reads from CODEX_HOME itself. In tools-only
    mode the shell's PATH has no ~/.local/bin and stubs shadow every video decoder."""
    keep = ('HOME', 'USER', 'LANG', 'TERM', 'CODEX_HOME', 'TMPDIR')
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env['PATH'] = f'{stub_dir}:/usr/bin:/bin' if block else f'{stub_dir}:{Path.home()}/.local/bin:/usr/bin:/bin'
    return env


def server_env():
    env = dict(PATH='/usr/bin:/bin', HOME=os.environ['HOME'], VR_MINIMAL_GUIDANCE='1',
               VR_LOCAL_GPU_MAX_SECONDS='7200', VR_LOCAL_GPU_SLOTS='2', VR_SAM3_QUEUE_MODE='triple',
               VR_D4RT_QUEUE_MODE='triple', VR_SAM3_WAIT_SECONDS='1800', VR_D4RT_WAIT_SECONDS='1800',
               VR_EXTERNAL_WAIT_SECONDS='1800', HF_HOME='/scratch/gpfs/KARTHIKN/dl3533/hf_cache', HF_HUB_OFFLINE='1')
    return env


def toml(value):
    return json.dumps(value)  # JSON strings/arrays/inline tables are valid TOML for these values


def run_one(q, index, handoff, trace_root, timeout, prompt_override=None, block_ffmpeg=False, dataset=None,
            full_harness=False, model='gpt-6-astra'):
    from external_results import ExternalResultsIndex
    from v2_preserve import preserve_v2
    work = EVAL / 'agent_tmp' / f'astra_tools_{uuid.uuid4().hex}'
    work.mkdir(parents=True)
    source = Path(dataset) / q['video_path']
    shutil.copy2(source, work / source.name)
    # Questions without a handoff row (no research/inference run) get the video tools only.
    models = False
    if handoff:
        index_rows = ExternalResultsIndex(handoff)
        from external_results import question_key
        if question_key(q) in index_rows.rows:
            index_rows.stage(q, work / source.name, work); models = True
    stubs = work.parent / f'{work.name}_stubs'
    stubs.mkdir()
    for name in (BLOCKED if block_ffmpeg else ()):
        stub = stubs / name
        stub.write_text('#!/bin/sh\necho "' + name + ' is not available here; use the mcp__video tools." >&2\nexit 1\n')
        stub.chmod(0o755)
    trace = trace_root / f'{index:04d}__{q["source_task"]}__{source.stem}'
    trace.mkdir(parents=True, exist_ok=True)
    prompt = prompt_override or (full_harness_prompt(q, source.name) if full_harness else prompt_for(q, source.name, models))
    (trace / 'initial_prompt.txt').write_text(prompt + '\n')
    senv = server_env()
    if full_harness:
        senv.pop('VR_MINIMAL_GUIDANCE')
    config = [
        '-c', 'mcp_servers.video.command=' + toml(str(PYTHON)),
        '-c', 'mcp_servers.video.args=' + toml([str(TOOLS / 'video_mcp_expanded/server.py'), '--workspace', str(work)]),
        '-c', 'mcp_servers.video.cwd=' + toml(str(work)),
        '-c', 'mcp_servers.video.env={' + ', '.join(f'{k} = {toml(v)}' for k, v in senv.items()) + '}',
        '-c', 'mcp_servers.video.startup_timeout_sec=120',
        '-c', 'mcp_servers.video.tool_timeout_sec=2400',
        '-c', 'model_reasoning_summary="detailed"',
    ]
    final = work / '_final.txt'
    cmd = [str(CODEX), 'exec', prompt, '-m', model, '-C', str(work),
           '--dangerously-bypass-approvals-and-sandbox', '--skip-git-repo-check', '--ignore-user-config',
           '--json', '-o', str(final), *config]
    started = datetime.now(timezone.utc)
    gate = None
    if full_harness:
        # The DeepSeek answering stage's evidence gate, logic reviewer and one repair turn, driving
        # Codex through a wrapper that resumes its thread. Codex's own env stays key-free.
        from evidence_repair import run_repair_loop
        options = ['-m', model, '--dangerously-bypass-approvals-and-sandbox', '--skip-git-repo-check',
                   '--ignore-user-config', *config]
        loop_env = dict(os.environ, VR_LOGIC_REVIEW='enforce', VR_EVIDENCE_MAX_REPAIRS='1', VR_SECOND_OPINIONS='off',
                        CODEX_AGENT_BIN=str(CODEX), CODEX_AGENT_ARGS=json.dumps(options),
                        CODEX_AGENT_ENV=json.dumps(child_env(stubs, block_ffmpeg)),
                        CODEX_AGENT_EVENTS=str(trace / 'events.jsonl'))
        def session(workdir):
            path = Path(workdir) / '_codex_thread.txt'
            return str(Path(path.read_text().strip()) / 'session') if path.is_file() else None
        stop = lambda proc: proc.kill()
        raw, meta = run_repair_loop([str(PYTHON), str(Path(__file__).with_name('codex_session_agent.py'))], prompt,
                                    work, trace, loop_env, timeout, source.name, session, stop, 1)
        gate = meta.get('evidence_gate', {})
        code = 0
    else:
        with (trace / 'events.jsonl').open('w') as out, (trace / 'stderr.txt').open('w') as err:
            try:
                code = subprocess.run(cmd, cwd=work, env=child_env(stubs, block_ffmpeg), stdin=subprocess.DEVNULL,
                                      stdout=out, stderr=err, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
        raw = final.read_text() if final.exists() else ''
    (trace / 'stdout.txt').write_text(raw)
    try:
        preserve_v2(work, trace)
    except (OSError, ValueError, KeyError) as exc:
        (trace / 'preserve_error.txt').write_text(str(exc))
    for name in ('video_evidence.json', 'video_evidence_images'):
        src = work / name
        if src.is_dir():
            shutil.copytree(src, trace / name, dirs_exist_ok=True)
        elif src.is_file():
            shutil.copy2(src, trace / name)
    shutil.rmtree(work, ignore_errors=True); shutil.rmtree(stubs, ignore_errors=True)
    tools = {}
    for line in (trace / 'events.jsonl').read_text().splitlines():
        for name in re.findall(r'"tool":\s*"([a-z_0-9]+)"', line):
            tools[name] = tools.get(name, 0) + 1
    commands = [c for c in re.findall(r'"command":\s*"((?:[^"\\]|\\.)*)"', (trace / 'events.jsonl').read_text())]
    bypass = sorted({m.group(0) for c in commands for m in [BYPASS.search(c)] if m}) if block_ffmpeg else []
    matches = ANSWER_LINE.findall(raw)
    prediction = matches[-1] if matches else raw
    if full_harness and gate.get('status') not in {'accepted', 'accepted_with_uncertainty'}:
        prediction = ''  # as in the DeepSeek answering stage: an unresolved evidence gate is not scored
    return dict(evidence_gate=dict(status=(gate or {}).get('status'), reason=(gate or {}).get('reason')) if full_harness else None,
                full_harness=full_harness,index=index, key=q['video_path'] + '::' + q['question'], agent='astra_tools', model=model,
                external_models_staged=models, tools_only=block_ffmpeg, possible_bypass=bypass,
                video_path=q['video_path'], video_source=q.get('video_source', 'unknown'),
                source_task=q['source_task'], answer_type=q['answer_type'],
                answer=q['answer'], prediction=prediction, raw_response=raw,
                returncode=code, wall_seconds=round((datetime.now(timezone.utc) - started).total_seconds(), 1),
                tool_calls=tools, trace_dir=str(trace))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--handoff', type=Path, help='Answer-stage handoff with external-model outputs (optional)')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/fable_test_data')
    parser.add_argument('--index', type=int, action='append', default=[])
    parser.add_argument('--task', help='Select every question of this source_task (e.g. boxing)')
    parser.add_argument('--tag', required=True)
    parser.add_argument('--timeout', type=int, default=5400)
    parser.add_argument('--prompt-override', help='Smoke tests only')
    parser.add_argument('--full-harness', action='store_true',
                        help='Full DeepSeek answering harness: workflow guidance, evidence gate, logic reviewer '
                             '(deepseek-flash; needs DEEPSEEK_API_KEY in this shell) and one repair turn')
    parser.add_argument('--tools-only', '--block-ffmpeg', dest='block_ffmpeg', action='store_true',
                        help='Our tools only: stub every video decoder on the shell PATH (ffmpeg, ffprobe, ffplay, '
                             'gst-launch, python) and drop ~/.local/bin, so frames come through the video tools; '
                             'decoder use by absolute path is flagged as possible_bypass')
    parser.add_argument('--model', default='gpt-6-astra', help='Codex model id (default gpt-6-astra)')
    args = parser.parse_args()
    if not CODEX.exists():
        raise SystemExit('codex CLI not found at ' + str(CODEX))
    manifest = json.loads((args.dataset / 'vstat_qa_clean.json').read_text())
    questions = [q for group in manifest['data'].values() for q in group]
    if args.task:
        args.index += [i for i, q in enumerate(questions, 1) if q['source_task'] == args.task and i not in args.index]
    if not args.index:
        parser.error('Give --index and/or --task')
    out = EVAL / 'results/expanded/agent_traces' / f'astra_tools_{args.tag}'
    out.mkdir(parents=True, exist_ok=True)
    predictions = out / f'agent_predictions_astra_tools_{args.tag}.jsonl'
    for index in args.index:
        q = questions[index - 1]
        if not (args.dataset / q['video_path']).is_file():
            print(f"[{index}] skipped: video {q['video_path']} is not in {args.dataset}", flush=True)
            continue
        record = run_one(q, index, args.handoff, out, args.timeout, args.prompt_override, args.block_ffmpeg,
                         args.dataset, args.full_harness, args.model)
        with predictions.open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        print(f"[{index}] {q['source_task']}: prediction {record['prediction']!r} (gold {q['answer']}); "
              + (f"POSSIBLE BYPASS {record['possible_bypass']}; " if record['possible_bypass'] else '')
              + f"{record['wall_seconds']} s; tools {record['tool_calls']}", flush=True)
    if not args.prompt_override:
        for script in ('grade.py', 'grade_lmms_eval.py'):
            subprocess.run([str(PYTHON), str(EVAL / 'grading' / script), str(predictions)], cwd=ROOT, check=False)


if __name__ == '__main__':
    main()
