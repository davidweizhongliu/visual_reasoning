"""Host-side deduplication of finished model build environments.

Each build installs its own interpreter and packages (build/python, build/venv), so the same
torch/numpy files are stored once per build. After a build reaches a final state, the trusted
host links its files into a content store: a file whose content and permission bits are
already stored becomes a hardlink to the stored copy (one inode, no extra file count), and a
new file is added to the store. Only finished builds are linked, and every later sandbox
mounts builds read-only, so no sandboxed process can write to a shared inode. The store is
never mounted into a sandbox. Environments of failed builds are deleted instead.

  env_store.py STORE BUILD_DIR [BUILD_DIR ...]          link finished builds into STORE
  env_store.py --discard BUILD_DIR [BUILD_DIR ...]      delete failed builds' environments
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ENVIRONMENT_DIRS = ("venv", "python")
MAX_LINKS = 1000  # Stay far below filesystem hardlink limits (empty __init__.py files are common).
MARKER = "environment_store.json"


_digests = {}  # (device, inode, size, mtime) -> sha256; a file shared by many builds is read once.


def _digest(path):
    status = path.lstat()
    key = (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns)
    if key not in _digests:
        _digests[key] = _read_digest(path)
    return _digests[key]


def _read_digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def _files(build):
    for name in ENVIRONMENT_DIRS:
        root = Path(build) / name
        if not root.is_dir() or root.is_symlink():
            continue
        for directory, _, names in os.walk(root):
            for file_name in names:
                path = Path(directory) / file_name
                if path.is_file() and not path.is_symlink():
                    yield path


def link_build(store, build):
    """Link one finished build's environment into the store; returns counts."""
    store, build = Path(store), Path(build)
    marker = build / MARKER
    store.mkdir(parents=True, exist_ok=True)
    counts = dict(files=0, linked=0, added=0)
    with (store / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # One writer at a time; builds may finish together.
        if marker.exists():
            return json.loads(marker.read_text())
        for path in _files(build):
            counts["files"] += 1
            status = path.lstat()
            key = f"{_digest(path)}-{status.st_mode & 0o7777:o}"
            stored = store / key[:2] / key
            if not stored.exists():
                stored.parent.mkdir(exist_ok=True)
                os.link(path, stored)
                counts["added"] += 1
                continue
            stored_status = stored.lstat()
            if stored_status.st_ino == status.st_ino:
                continue
            if stored_status.st_nlink >= MAX_LINKS or stored_status.st_uid != status.st_uid:
                continue
            temporary = path.with_name(path.name + ".env_store_tmp")
            os.link(stored, temporary)
            os.replace(temporary, path)  # Atomic: the name never disappears.
            counts["linked"] += 1
    marker.write_text(json.dumps(counts, indent=2))
    return counts


def discard_environment(build):
    """Delete a failed build's interpreter and packages; its manifests, adapter and logs stay."""
    build = Path(build)
    for name in ENVIRONMENT_DIRS:
        path = build / name
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
    (build / MARKER).write_text(json.dumps(dict(discarded=True), indent=2))


def main(argv):
    if argv[:1] == ["--discard"]:
        for build in argv[1:]:
            discard_environment(build)
        return
    store, *builds = argv
    for build in builds:
        print(build, json.dumps(link_build(store, build)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
