from faster_whisper.audio import decode_audio
from faster_whisper.transcribe import BatchedInferencePipeline, WhisperModel
from faster_whisper.utils import available_models, download_model, format_timestamp
from faster_whisper.version import __version__

__all__ = [
    "available_models",
    "decode_audio",
    "WhisperModel",
    "BatchedInferencePipeline",
    "download_model",
    "format_timestamp",
    "__version__",
]


def _vt_remote_patch():
    # --slurm runs only: this file is mounted over faster_whisper/__init__.py inside the agent's sandbox
    # (harness/agent_remote, run_eval.sandbox_cmd). The lines above are the package's own; this function swaps
    # WhisperModel and BatchedInferencePipeline (here and in faster_whisper.transcribe) for subclasses whose
    # transcribe() runs on the vt server's GPU and returns the package's own Segment/Word/TranscriptionInfo objects.
    # Everything else is the real package. Nothing is left in the package namespace.
    import dataclasses
    import functools
    import os
    import types
    import faster_whisper.transcribe as tr

    remote = types.ModuleType('_vt_remote')
    exec(compile(_LIB, '<vt remote>', 'exec'), remote.__dict__)
    if not remote.serve_all():
        return                                      # no SLURM job behind VT_SERVER: the real package, unchanged

    def jsonable(x):
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            return dataclasses.asdict(x)
        if isinstance(x, (list, tuple)):
            return [jsonable(v) for v in x]
        if isinstance(x, dict):
            return {k: jsonable(v) for k, v in x.items()}
        return x

    def build(cls, d):
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def audio_spec(audio):
        """The audio as the server can read it: a path inside the working folder, else its bytes in the request."""
        import base64
        cwd = os.getcwd()
        if isinstance(audio, (str, os.PathLike)):
            p = os.path.abspath(os.fspath(audio))
            if remote.inside(p, cwd):
                return dict(audio=os.path.relpath(p, cwd), kind='file')
            with open(p, 'rb') as f:
                return dict(data=base64.b64encode(f.read()).decode(), kind='file')
        if hasattr(audio, 'read'):
            return dict(data=base64.b64encode(audio.read()).decode(), kind='file')
        import numpy as np
        arr = np.ascontiguousarray(audio, dtype=np.float32)
        return dict(data=base64.b64encode(arr.tobytes()).decode(), kind='f32')

    def remote_transcribe(model_name, audio, options, batch_size=None):
        import json
        spec = dict(model=model_name, options=jsonable(options), batch_size=batch_size, **audio_spec(audio))
        try:
            res = remote.call(['_whisper', json.dumps(spec)], on_signal='raise')
        except remote.Refused:
            return None
        if res.get('code'):
            return None                             # run it here instead: the agent gets the package's own error
        d = json.loads(res['stdout'])
        segments = []
        for s in d['segments']:
            if s.get('words') is not None:
                s['words'] = [build(tr.Word, w) for w in s['words']]
            segments.append(build(tr.Segment, s))
        info = d['info']
        try:
            info['transcription_options'] = build(tr.TranscriptionOptions, info.get('transcription_options') or {})
        except Exception:
            pass
        try:
            from faster_whisper.vad import VadOptions
            if info.get('vad_options'):
                info['vad_options'] = build(VadOptions, info['vad_options'])
        except Exception:
            pass
        return (s for s in segments), build(tr.TranscriptionInfo, info)

    real_model, real_batched = tr.WhisperModel, tr.BatchedInferencePipeline

    class Model(real_model):
        @functools.wraps(real_model.__init__)
        def __init__(self, model_size_or_path, *args, **kwargs):
            # the real model loads only if something needs it here (local fallback, other methods), on 2 threads
            self.__dict__['_vt'] = dict(name=model_size_or_path, args=args, kwargs=kwargs, real=None)

        def _vt_real(self):
            vt = self.__dict__['_vt']
            if vt['real'] is None:
                kw = dict(vt['kwargs'], device='cpu', cpu_threads=min(vt['kwargs'].get('cpu_threads') or 2, 2))
                vt['real'] = real_model(vt['name'], **kw)
            return vt['real']

        @functools.wraps(real_model.transcribe)
        def transcribe(self, audio, *args, **kwargs):
            if not args:
                out = remote_transcribe(self.__dict__['_vt']['name'], audio, kwargs)
                if out is not None:
                    return out
            return self._vt_real().transcribe(audio, *args, **kwargs)

        def __getattr__(self, name):
            if name.startswith('__'):
                raise AttributeError(name)
            return getattr(self._vt_real(), name)

    class Batched(real_batched):
        @functools.wraps(real_batched.__init__)
        def __init__(self, model, *args, **kwargs):
            self.__dict__['_vt'] = dict(model=model, args=args, kwargs=kwargs, real=None)
            self.model = model

        def _vt_real(self):
            vt = self.__dict__['_vt']
            if vt['real'] is None:
                m = vt['model']._vt_real() if isinstance(vt['model'], Model) else vt['model']
                vt['real'] = real_batched(m, *vt['args'], **vt['kwargs'])
            return vt['real']

        @functools.wraps(real_batched.transcribe)
        def transcribe(self, audio, *args, batch_size=8, **kwargs):
            if not args and isinstance(self.__dict__['_vt']['model'], Model):
                out = remote_transcribe(self.__dict__['_vt']['model'].__dict__['_vt']['name'], audio, kwargs,
                                        batch_size=batch_size)
                if out is not None:
                    return out
            return self._vt_real().transcribe(audio, *args, batch_size=batch_size, **kwargs)

        def __getattr__(self, name):
            if name.startswith('__'):
                raise AttributeError(name)
            return getattr(self._vt_real(), name)

    for cls, real in ((Model, real_model), (Batched, real_batched)):
        cls.__name__, cls.__qualname__, cls.__module__, cls.__doc__ = (real.__name__, real.__qualname__,
                                                                       real.__module__, real.__doc__)
    tr.WhisperModel, tr.BatchedInferencePipeline = Model, Batched
    globals().update(WhisperModel=Model, BatchedInferencePipeline=Batched)


_LIB = r'''# @REMOTE_LIB@'''
try:
    _vt_remote_patch()
finally:
    del _vt_remote_patch, _LIB
