"""Make `codex exec` look like the dsh agent to evidence_repair.run_repair_loop.

  codex_session_agent.py [--session-id THREAD] PROMPT
runs `codex exec PROMPT` (or `codex exec resume THREAD PROMPT`) with the options given in
CODEX_AGENT_ARGS (a JSON list), appends Codex's JSON events to CODEX_AGENT_EVENTS, records the
thread id in ./_codex_thread.txt, and prints the final message on stdout. Codex gets an explicit
environment without API keys or tokens; the repair loop's own environment (which carries the
reviewer's key) never reaches it.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SECRET = re.compile(r'(API_KEY|TOKEN|SECRET|DEEPSEEK|PASSWORD)', re.I)


def main():
    argv = sys.argv[1:]
    session = None
    if argv[:1] == ['--session-id']:
        session, argv = argv[1], argv[2:]
    prompt = argv[-1]
    options = json.loads(os.environ['CODEX_AGENT_ARGS'])
    codex = os.environ['CODEX_AGENT_BIN']
    final = Path.cwd() / '_final.txt'
    final.unlink(missing_ok=True)
    cmd = [codex, 'exec'] + (['resume', session] if session else []) + [prompt, '--json', '-o', str(final)] + options
    env = {k: v for k, v in json.loads(os.environ['CODEX_AGENT_ENV']).items() if not SECRET.search(k)}
    with open(os.environ['CODEX_AGENT_EVENTS'], 'a') as events:
        proc = subprocess.run(cmd, cwd=Path.cwd(), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=sys.stderr, text=True)
        events.write(proc.stdout)
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('type') == 'thread.started' and event.get('thread_id'):
            (Path.cwd() / '_codex_thread.txt').write_text(event['thread_id'])
    sys.stdout.write(final.read_text() if final.exists() else '')
    sys.exit(proc.returncode)


if __name__ == '__main__':
    main()
