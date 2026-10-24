"""Bounded same-session recovery after DSH exhausts malformed tool-JSON retries."""
from compression import zstd
import json
from pathlib import Path
import re
import subprocess
import time

from sam3_jobs import write_json

TOOL_JSON_ERROR = 'DeepSeek Messages stream: tool input is invalid JSON'

GUIDANCE = '''
The previous model response failed JSON parsing before its tool calls could execute,
and the provider's automatic retries were exhausted. Continue this SAME task using
the conversation history and saved workspace; do not restart completed research,
downloads, builds or Slurm jobs. Inspect saved state/status before repeating work.
The parser diagnostics below describe syntax errors, not evidence or answer quality.
Do not repair JSON by changing claims, evidence, model choices or uncertainty.

Change how you serialize the unfinished call: issue small, shallow tool arguments,
one field or small list item at a time. Avoid retransmitting a large nested object.
For a probe report, read probe_report_read() and the affected path first. If adding
a nested candidate, append an empty object at its array index, initialize nested
objects with {} and arrays with [], then fill their fields/items in separate
probe_report_patch calls. An object value ends with }, not an extra array bracket.
Finish with submit_probe_report() without retransmitting the full report. For other
tools, use their documented incremental operations where available; otherwise
produce the smallest complete arguments satisfying their schema. All existing task
restrictions and validators still apply. No failed tool argument has been repaired
or applied by the runner.
'''


def session_files(workspace, env):
    if not env.get('DSH_HOME'):
        return {}
    folder = '--' + str(Path(workspace).resolve()).strip('/').replace('/', '-') + '--'
    root = Path(env['DSH_HOME'])/'sessions'/folder
    found = {}
    for version in (3, 4):
        for path in root.glob(f'*/session.v{version}.jsonl.zstd'):
            found[path.parent.name] = path
    return found


def invalid_calls(value):
    """Read syntax diagnostics only; never repair or execute model arguments."""
    if isinstance(value, dict):
        block = value.get('block', {})
        if value.get('type') == 'block-end' and block.get('type') == 'tool-call':
            try:
                json.loads(block['arguments'])
            except json.JSONDecodeError as exc:
                yield dict(tool=block.get('name'), error=exc.msg, position=exc.pos,
                           line=exc.lineno, column=exc.colno, characters=len(block['arguments']))
        for item in value.values():
            yield from invalid_calls(item)
    elif isinstance(value, list):
        for item in value:
            yield from invalid_calls(item)


def failed_session(workspace, env, before, requested=None):
    files = session_files(workspace, env)
    candidates = [files[requested]] if requested in files else []
    if requested is None:
        candidates = [path for name, path in files.items() if name not in before]
    matches = []
    for path in candidates:
        with zstd.open(path, 'rt') as stream:
            header = json.loads(next(stream))
            if (header.get('type') != 'session' or header.get('id') != path.parent.name
                    or header.get('parentSession') or header.get('delegationDepth', 0)
                    or Path(header.get('cwd', '')).resolve() != Path(workspace).resolve()):
                continue
            final = None
            diagnostics = []
            for line in stream:
                row = json.loads(line)
                if row.get('type') == 'turn/end':
                    final = row['data'].get('reason', {})
                for item in invalid_calls(row):
                    diagnostics.append(item)
                    diagnostics = diagnostics[-8:]
            error = (final or {}).get('error', {})
            if ((final or {}).get('kind') == 'error' and error.get('code') == 'MALFORMED_RESPONSE'
                    and error.get('message') == TOOL_JSON_ERROR):
                matches.append(dict(session_id=header['id'], session_file=str(path),
                                    diagnostics=diagnostics[-1:]))
    if len(matches) != 1:
        raise ValueError('Cannot identify exactly one failed parent session for this invocation')
    return matches[0]


def run_with_json_recovery(command, *, workspace, trace_dir, env, deadline, launch,
                           stderr, stdout=None, audit_name='json_recovery'):
    """launch(argv, remaining_seconds) retains the caller's process/cancellation handling.

    stdout/stderr must be real trace files. For PIPE-based callers, launch writes
    stdout.txt before returning. Recovery gets the remaining original time budget.
    """
    limit = int(env.get('VR_JSON_RECOVERY_ATTEMPTS', '2'))
    if limit < 0 or limit > 5:
        raise ValueError('VR_JSON_RECOVERY_ATTEMPTS must be between 0 and 5')
    trace_dir = Path(trace_dir)
    original = list(command)
    base = original[:-1]
    requested = None
    if '--session-id' in base:
        position = base.index('--session-id')
        requested = base[position+1]
        del base[position:position+2]
    before = set(session_files(workspace, env))
    audit = dict(max_continuations=limit, attempts=[], status='running')
    audit_path = trace_dir/(audit_name+'.json')
    archive = trace_dir/audit_name
    current = original
    try:
        for attempt in range(limit+1):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(current, 0)
            stderr.flush()
            offset = Path(stderr.name).stat().st_size
            record = dict(attempt=attempt, session_id=requested, stderr_offset=offset)
            audit['attempts'].append(record)
            write_json(audit_path, audit)
            code = launch(current, remaining)
            stderr.flush()
            if stdout is not None:
                stdout.flush()
            record['returncode'] = code
            with Path(stderr.name).open('rb') as stream:
                stream.seek(offset)
                error_text = stream.read().decode('utf-8', errors='replace')
            errors = re.findall(r'^dsh: ([A-Z_]+): (.*)$', error_text, re.M)
            malformed = code > 0 and errors and errors[-1] == ('MALFORMED_RESPONSE', TOOL_JSON_ERROR)
            if attempt or malformed:
                archive.mkdir(exist_ok=True)
                (archive/f'attempt_{attempt:02d}.stderr.txt').write_text(error_text)
                path = trace_dir/'stdout.txt'
                if path.exists():
                    (archive/f'attempt_{attempt:02d}.stdout.txt').write_bytes(path.read_bytes())
            if not malformed:
                audit['status'] = 'complete' if code == 0 else 'process_failed'
                return code
            if attempt == limit:
                audit['status'] = 'recovery_limit_reached'
                return code
            try:
                details = failed_session(workspace, env, before, requested)
            except (OSError, EOFError, ValueError, StopIteration, zstd.ZstdError) as exc:
                audit.update(status='session_unavailable', error=str(exc))
                return code
            requested = details['session_id']
            record['failure'] = details
            task = GUIDANCE + '\nParser diagnostics: ' + json.dumps(details['diagnostics'])
            (archive/f'continuation_{attempt+1:02d}.prompt.txt').write_text(task)
            current = base + ['--session-id', requested, task]
            stderr.write(f'\n=== JSON recovery {attempt+1}/{limit}; continuing session {requested} ===\n')
            stderr.flush()
            if stdout is not None:
                stdout.seek(0)
                stdout.truncate()
    except BaseException as exc:
        audit.update(status='interrupted' if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else 'failed',
                     error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        write_json(audit_path, audit)
