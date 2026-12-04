"""Server side of the agents' faster_whisper stand-in (harness/agent_remote/faster_whisper_init.py): one transcription on this server's GPU.

The request names the model, the audio (a path inside the agent's working folder, or the bytes of a file or of a
float32 array) and the caller's transcribe() options; the reply is the segments and info as JSON. Models stay loaded between calls.
"""
import dataclasses
import json
import os

_models = {}


class Cancelled(Exception):
    """The client was stopped by a signal (vtools.server.signal_job): stop transcribing."""


def _model(name, compute_type):
    import faster_whisper
    key = (name, compute_type)
    if key not in _models:
        _models[key] = faster_whisper.WhisperModel(name, device='cuda', compute_type=compute_type,
                                                   local_files_only=os.environ.get('HF_HUB_OFFLINE') == '1')
    return _models[key]


def run(spec, cwd, cancelled=lambda: False):
    import base64
    import tempfile
    import faster_whisper
    tmp = None
    if spec.get('data') is not None:                     # the audio's bytes, sent with the request
        raw = base64.b64decode(spec['data'])
        if spec.get('kind') == 'f32':
            import numpy as np
            audio = np.frombuffer(raw, dtype=np.float32)
        else:
            fd, tmp = tempfile.mkstemp(prefix='vt_whisper_')
            with os.fdopen(fd, 'wb') as f:
                f.write(raw)
            audio = tmp
    else:                                                # a file inside the agent's working folder
        path = os.path.realpath(os.path.join(cwd, spec['audio']))
        base = os.path.realpath(cwd)
        if not (path == base or path.startswith(base + os.sep)):
            raise ValueError('the audio must be inside the working directory')
        audio = path
    try:
        return _transcribe(spec, audio, cancelled)
    finally:
        if tmp:
            os.unlink(tmp)


def _transcribe(spec, audio, cancelled):
    import faster_whisper
    model = _model(spec['model'], 'default')
    options = dict(spec.get('options') or {})
    if spec.get('batch_size'):
        segments, info = faster_whisper.BatchedInferencePipeline(model).transcribe(
            audio, batch_size=int(spec['batch_size']), **options)
    else:
        segments, info = model.transcribe(audio, **options)
    segs = []
    for s in segments:                                  # lazy: decoding happens here, segment by segment
        if cancelled():
            raise Cancelled()
        segs.append(dataclasses.asdict(s))
    return json.dumps(dict(segments=segs, info=dataclasses.asdict(info)), default=str)
