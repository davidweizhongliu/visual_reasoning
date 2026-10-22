"""A shared, byte-enforced model store. All downloader writers use one flock.

Transfers serialize under the lock so unknown-length responses, partial files,
and concurrent questions cannot overcommit the same capacity. Existing files
are never evicted. This is an application quota, not a filesystem quota against
unrelated processes writing into the directory.
"""
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import threading

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'scripts/evaluation/model_downloads.yaml'
_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def config(path=None):
    path = Path(path or os.environ.get('VR_MODEL_DOWNLOAD_CONFIG') or DEFAULT_CONFIG).resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get('storage'), dict):
        raise ValueError('Config requires storage.directory and storage.max_gb')
    value = data['storage'].get('directory')
    if not isinstance(value, str) or not value.strip():
        raise ValueError('storage.directory must be a nonempty path')
    root = Path(value).expanduser()
    root = (path.parent / root).absolute() if not root.is_absolute() else root
    # Normalize .. without following symlinks, which are checked before use.
    root = Path(os.path.abspath(root))
    try:
        gb = Decimal(str(data['storage']['max_gb']))
        if not gb.is_finite() or gb <= 0:
            raise ValueError('storage.max_gb must be finite and positive')
        maximum = int(gb * 1_000_000_000)
    except (KeyError, InvalidOperation, TypeError) as exc:
        raise ValueError('storage.max_gb must be a positive number') from exc
    if maximum < 1:
        raise ValueError('storage.max_gb is smaller than one byte')
    timeout = data.get('network', {}).get('timeout_seconds', 120)
    workers = data.get('agent', {}).get('workers', 3)
    agent_timeout = data.get('agent', {}).get('timeout_seconds', 3600)
    for name, number in [('network.timeout_seconds', timeout), ('agent.workers', workers),
                         ('agent.timeout_seconds', agent_timeout)]:
        if type(number) is not int or number < 1:
            raise ValueError(name + ' must be a positive integer')
    include = data.get('selection', {}).get('include_conditional', False)
    if type(include) is not bool:
        raise ValueError('selection.include_conditional must be boolean')
    return dict(path=str(path), directory=str(root), max_bytes=maximum, max_gb=str(gb),
                network_timeout=timeout, workers=workers, agent_timeout=agent_timeout,
                include_conditional=include)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path, value):
    import uuid
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class CapacityError(ValueError):
    pass


class ModelStore:
    def __init__(self, settings):
        self.root = Path(settings['directory'])
        self.maximum = settings['max_bytes']
        with _LOCKS_GUARD:
            self.thread_lock = _LOCKS.setdefault(str(self.root), threading.Lock())

    def _safe(self, path):
        path = Path(path)
        for part in [path, *path.parents]:
            if part.is_symlink():
                raise ValueError('Model store paths may not traverse symlinks')
        return path

    def used(self):
        self._safe(self.root)
        total = 0
        if not self.root.exists():
            return 0
        for base, directories, names in os.walk(self.root, followlinks=False):
            for name in directories + names:
                path = Path(base) / name
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    # A concurrent status read can observe a partial being renamed.
                    continue
                if stat.S_ISLNK(info.st_mode):
                    raise ValueError('Model store may not contain symlinks')
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
                elif not stat.S_ISDIR(info.st_mode):
                    raise ValueError('Model store contains a non-regular file')
        return total

    def status(self):
        used = self.used()
        return dict(directory=str(self.root), max_bytes=self.maximum, used_bytes=used,
                    available_bytes=max(0, self.maximum-used), units='GB = 1,000,000,000 bytes',
                    scope='All files in this managed directory, including partials and manifests; no automatic eviction')

    @contextmanager
    def locked(self):
        self._safe(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        lock_path = self._safe(self.root / '.download.lock')
        with self.thread_lock, lock_path.open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def acquire(self, source, filename, open_stream, expected_sha256=None, expected_bytes=None):
        """open_stream yields (readable response, declared length, metadata).

        Only bytes that fit are written. A failed transfer removes its own partial;
        abrupt termination leaves a counted partial that its next attempt replaces.
        """
        identity = json.dumps(dict(source=source, filename=filename), sort_keys=True)
        key = hashlib.sha256(identity.encode()).hexdigest()
        with self.locked():
            folder = self._safe(self.root / key)
            folder.mkdir(exist_ok=True)
            target = self._safe(folder / filename)
            manifest_path = self._safe(folder / 'manifest.json')
            temporary = self._safe(folder / '.partial')
            if manifest_path.exists() and target.exists():
                saved = json.loads(manifest_path.read_text())
                actual = digest(target)
                if (actual != saved.get('sha256') or saved.get('source') != source
                        or target.stat().st_size != saved.get('bytes')
                        or (expected_sha256 and actual != expected_sha256)
                        or (expected_bytes is not None and saved['bytes'] != expected_bytes)):
                    raise ValueError('Cached artifact failed verification; no cached file was overwritten')
                return dict(saved, reused=True, artifact_id=key, local_path=str(target))
            # Only this artifact's disposable partial is replaced, under the shared lock.
            temporary.unlink(missing_ok=True)
            if target.exists() or manifest_path.exists():
                raise ValueError('Incomplete published artifact; inspect the store before retrying')
            used = self.used()
            # Account for bounded manifest text as well as payload, even at the cap.
            reserve = 16_384
            available = self.maximum-used-reserve
            if available < 0 or (expected_bytes is not None and expected_bytes > available):
                raise CapacityError('Model storage limit reached; raise storage.max_gb or choose fewer weights')
            try:
                with open_stream() as (stream, declared, metadata):
                    if declared is not None and declared > available:
                        raise CapacityError('Download exceeds remaining model storage capacity')
                    count = 0
                    checksum = hashlib.sha256()
                    with temporary.open('xb') as output:
                        while True:
                            chunk = stream.read(min(1024 * 1024, available-count+1))
                            if not chunk:
                                break
                            if count + len(chunk) > available:
                                raise CapacityError('Streaming download exceeds remaining model storage capacity')
                            if count == 0 and (chunk.lstrip().lower().startswith((b'<!doctype html', b'<html'))
                                               or chunk.startswith(b'version https://git-lfs.github.com/spec/')):
                                raise ValueError('Server returned HTML or a Git LFS pointer instead of model bytes')
                            output.write(chunk); checksum.update(chunk); count += len(chunk)
                        output.flush(); os.fsync(output.fileno())
                if not count or (declared is not None and count != declared):
                    raise ValueError('Empty or truncated download')
                if expected_bytes is not None and count != expected_bytes:
                    raise ValueError('Downloaded size differs from pinned metadata')
                if expected_sha256 and checksum.hexdigest() != expected_sha256:
                    raise ValueError('Downloaded checksum differs from expected SHA-256')
                saved = dict(source=source, filename=filename, bytes=count, sha256=checksum.hexdigest(),
                             expected_sha256=expected_sha256, transport=metadata)
                content = json.dumps(saved, indent=2).encode() + b'\n'
                if len(content) > reserve or self.used() + len(content) > self.maximum:
                    raise CapacityError('Artifact manifest exceeds remaining storage capacity')
                # The manifest is the commit marker; target rename allocates no extra bytes.
                temporary.replace(target)
                try:
                    with manifest_path.open('xb') as output:
                        output.write(content); output.flush(); os.fsync(output.fileno())
                except BaseException:
                    target.unlink(missing_ok=True); manifest_path.unlink(missing_ok=True)
                    raise
                return dict(saved, reused=False, artifact_id=key, local_path=str(target))
            finally:
                temporary.unlink(missing_ok=True)
