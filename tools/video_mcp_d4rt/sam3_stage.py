"""Index completed SAM3 artifacts and safely stage hash-matched results."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import tempfile


def file_sha256(path: Path) -> str:
    # The D4RT GPU environment uses Python 3.10 (no hashlib.file_digest).
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_tree(root: Path) -> list[Path]:
    files = []
    for current, directories, names in os.walk(root, followlinks=False):
        current = Path(current)
        for name in [*directories, *names]:
            path = current / name
            if path.is_symlink():
                raise ValueError(f"SAM3 result contains a symlink: {path}")
        files.extend(current / name for name in names)
    if not files or any(not path.is_file() for path in files):
        raise ValueError(f"SAM3 result contains a non-file entry: {root}")
    return files


def copy_result(source: Path, destination: Path, video_name: str):
    """Copy a completed tree atomically, removing private source/checkpoint paths."""
    _safe_tree(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Result destination already exists")
    with tempfile.TemporaryDirectory(prefix=".sam3-stage-", dir=destination.parent) as tmp:
        copied = Path(tmp) / "result"
        subprocess.run(["cp", "--archive", "--reflink=auto", "--no-preserve=ownership",
                        str(source), str(copied)], check=True, stdin=subprocess.DEVNULL,
                       capture_output=True)
        manifest_path = copied / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") != "complete":
            raise ValueError("Only complete SAM3 results can be staged")
        manifest["source_video"] = video_name
        manifest.pop("checkpoint", None)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        copied.rename(destination)


class Sam3ResultIndex:
    """Immutable process-local index; safe to use from evaluator worker threads."""

    def __init__(self, results_root: Path):
        self.results_root = results_root.expanduser().resolve(strict=True)
        self.by_hash: dict[str, list[Path]] = {}
        self.skipped: list[str] = []
        self._hash_cache: dict[tuple, str] = {}
        self._lock = threading.Lock()
        self._scan()

    def _scan(self):
        for manifest_path in sorted(self.results_root.glob("*/manifest.json")):
            try:
                result = manifest_path.parent.resolve(strict=True)
                if result.parent != self.results_root or manifest_path.is_symlink():
                    raise ValueError("result or manifest escapes the configured root")
                manifest = json.loads(manifest_path.read_text())
                if not isinstance(manifest, dict):
                    raise ValueError("manifest must be an object")
                if manifest.get("status") != "complete":
                    continue
                digest = manifest.get("source_sha256")
                if not isinstance(digest, str) or len(digest) != 64:
                    raise ValueError("missing source_sha256")
                int(digest, 16)
                _safe_tree(result)
                self.by_hash.setdefault(digest.lower(), []).append(result)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                self.skipped.append(f"{manifest_path}: {exc}")

    def video_hash(self, video_path: Path) -> str:
        video_path = video_path.resolve(strict=True)
        stat = video_path.stat()
        key = (str(video_path), stat.st_size, stat.st_mtime_ns)
        with self._lock:
            digest = self._hash_cache.get(key)
        if digest is None:
            digest = file_sha256(video_path)
            with self._lock:
                self._hash_cache[key] = digest
        return digest

    def stage(self, video_path: Path, workdir: Path) -> list[str]:
        """Stage every matching complete result; return workdir-relative paths."""
        matches = self.by_hash.get(self.video_hash(video_path), [])
        if not matches:
            return []
        workdir = workdir.resolve(strict=True)
        destination_root = workdir / "sam3_results"
        if not destination_root.resolve().is_relative_to(workdir):
            raise ValueError("SAM3 destination escapes workspace")
        destination_root.mkdir()
        staged = []
        try:
            for source in matches:
                destination = destination_root / source.name
                if destination.exists():
                    raise ValueError(f"duplicate SAM3 result name: {source.name}")
                copy_result(source, destination, video_path.name)
                staged.append(destination.relative_to(workdir).as_posix())
        except Exception:
            shutil.rmtree(destination_root, ignore_errors=True)
            raise
        return staged
