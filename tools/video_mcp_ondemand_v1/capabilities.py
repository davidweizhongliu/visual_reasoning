"""On-demand capabilities (ondemand_v1): the files the answering agent's tools and the broker exchange.

One answering stage. When the agent needs a measurement it cannot make, it asks for a capability:
  capability_request -> the broker runs research on the agent's stated NEED (never the question) and returns options
  capability_acquire -> the broker downloads + prepares a model, or builds + validates a tool, in the background
  capability_run     -> the prepared capability runs on a span; outputs are inspected with the existing tools

Layout (VR_CAPABILITY_QUEUE, a folder the agent's sandbox can write and the broker watches):
  requests/<id>.json   written by the answering tools (kind research | acquire)
  status/<id>.json     written by the broker (queued, researching, options, rejected, acquiring, ready, failed)
  <id>/                the broker's stage folders for that request (research/, downloads/, inference/, builds/)
"""
import fcntl
import json
import os
from pathlib import Path
import re
import time
import uuid

TERMINAL = {'options', 'rejected', 'ready', 'failed'}


def queue_dir():
    value = os.environ.get('VR_CAPABILITY_QUEUE')
    if not value:
        raise ValueError('Capabilities are unavailable: VR_CAPABILITY_QUEUE is not set for this session')
    path = Path(value)
    for sub in ('requests', 'status'):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{uuid.uuid4().hex}.tmp')
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True))
    tmp.replace(path)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def submit(queue, kind, payload, request_id=None):
    request_id = request_id or ('C' + uuid.uuid4().hex[:12])
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', request_id):
        raise ValueError('Invalid request id')
    if (Path(queue) / 'requests' / f'{request_id}.json').exists():
        raise ValueError('This request was already submitted; poll capability_status')
    write_json(Path(queue) / 'status' / f'{request_id}.json', dict(request_id=request_id, kind=kind, status='queued',
                                                                     updated=time.time()))
    write_json(Path(queue) / 'requests' / f'{request_id}.json', dict(payload, request_id=request_id, kind=kind,
                                                                       submitted=time.time()))
    return request_id


def status(queue, request_id, wait_seconds=0):
    path = Path(queue) / 'status' / f'{request_id}.json'
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', request_id) or not path.is_file():
        raise ValueError('Unknown request id')
    deadline = time.monotonic() + max(0, min(int(wait_seconds or 0), 20))
    while True:
        value = read_json(path)
        if value['status'] in TERMINAL or time.monotonic() >= deadline:
            return value
        time.sleep(1)


def set_status(queue, request_id, **fields):
    path = Path(queue) / 'status' / f'{request_id}.json'
    value = read_json(path, {}) or {}
    value.update(fields, request_id=request_id, updated=time.time())
    write_json(path, value)
    return value


class workspace_lock:
    """Serialises the broker's staging into a live answering workspace."""
    def __init__(self, workspace):
        self.path = Path(workspace) / '.capabilities.lock'

    def __enter__(self):
        self.handle = self.path.open('a')
        fcntl.flock(self.handle, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.handle.close()


# Leakage rule: research has the web, so it must never see the question or its options - only what the agent says
# it needs measured. A request is refused when it carries the question's wording (a run of 5+ consecutive question
# words) or an option's text.
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = {'the', 'a', 'an', 'of', 'to', 'in', 'on', 'and', 'or', 'is', 'are', 'it', 'its', 'this', 'that', 'with', 'for',
        'by', 'at', 'as', 'be', 'from', 'video', 'clip'}


def _words(text):
    return WORD.findall(str(text).lower())


def leak_reason(need, questions):
    """questions: [{'question': str, 'choices': [str]}] for every question on this video. None if the need is clean."""
    need_words = _words(need)
    need_text = ' ' + ' '.join(need_words) + ' '
    for q in questions:
        words = _words(q.get('question', ''))
        for i in range(len(words) - 4):
            window = words[i:i + 5]
            if sum(w not in STOP for w in window) >= 3 and ' ' + ' '.join(window) + ' ' in need_text:
                return ('The request repeats the question\'s wording ("' + ' '.join(window) + '"). Describe only the '
                        'measurement you need (what to track, detect or measure, and on which span), not the question.')
        for choice in q.get('choices') or []:
            option = _words(choice)
            content = [w for w in option if w not in STOP]
            if (len(content) >= 2 or (len(content) == 1 and len(content[0]) >= 6)) and \
                    ' ' + ' '.join(option) + ' ' in need_text:
                return ('The request contains an answer option\'s text. Describe only the measurement you need, not '
                        'the options.')
    return None
