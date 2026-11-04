"""Materialize a verified historical cache, or resume its explicitly marked working copy.

The working copy may evolve during evaluation. Its provenance file records every
initial file hash; it does not claim that a resumed cache is still pristine.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = "f4c303c99f2e06f446c235ec4bd2ce1ebe66eb19"
SOURCE = "scripts/evaluation/results/research_cache/training"
MARKER = "snapshot_origin.json"


def git(*args, cwd=ROOT, **kwargs):
    return subprocess.check_output(["git", *args], cwd=cwd, **kwargs)


def prepare(destination):
    destination = Path(destination).resolve()
    expected = {"snapshot_commit": SNAPSHOT, "source_path": SOURCE}
    if destination.exists():
        marker = destination / MARKER
        if not marker.is_file():
            raise ValueError(f"Refusing unmarked existing cache: {destination}")
        provenance = json.loads(marker.read_text())
        if any(provenance.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Snapshot provenance mismatch: {destination}")
        json.loads((destination / "index.json").read_text())
        print(f"Resuming working cache seeded from {SNAPSHOT}: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vr-cache-snapshot-") as temp:
        worktree = Path(temp) / "checkout"
        added = False
        staging = None
        try:
            git("worktree", "add", "--detach", str(worktree), SNAPSHOT,
                env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
            added = True
            git("lfs", "pull", "--include", SOURCE + "/**", "--exclude", "", cwd=worktree)
            # Read committed blobs independently of the checkout's LFS filters.
            entries = git("ls-tree", "-r", "-z", SNAPSHOT, "--", SOURCE).split(b"\0")
            records = []
            for entry in filter(None, entries):
                meta, name = entry.split(b"\t", 1)
                mode, kind, oid = meta.split()
                if kind != b"blob" or mode not in (b"100644", b"100755"):
                    raise ValueError("Snapshot contains a non-regular file")
                records.append((oid, name.decode()))
            blobs = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT,
                input=b"".join(oid + b"\n" for oid, _ in records),
                capture_output=True, check=True).stdout
            offset, hashes = 0, {}
            for oid, name in records:
                end = blobs.index(b"\n", offset)
                header = blobs[offset:end].split()
                if header[:2] != [oid, b"blob"]:
                    raise ValueError("Unexpected git blob response")
                size = int(header[2])
                blob = blobs[end + 1:end + 1 + size]
                offset = end + 2 + size
                data = (worktree / name).read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if blob.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                    pointer = dict(line.split(" ", 1) for line in blob.decode().splitlines())
                    if pointer["oid"] != "sha256:" + digest or int(pointer["size"]) != len(data):
                        raise ValueError(f"LFS content mismatch: {name}")
                elif data != blob:
                    raise ValueError(f"Git content mismatch: {name}")
                hashes[str(Path(name).relative_to(SOURCE))] = digest
            if "index.json" not in hashes:
                raise ValueError("Snapshot has no index.json")
            json.loads((worktree / SOURCE / "index.json").read_text())
            staging = Path(tempfile.mkdtemp(prefix=destination.name + ".tmp-", dir=destination.parent))
            shutil.copytree(worktree / SOURCE, staging, dirs_exist_ok=True)
            (staging / MARKER).write_text(json.dumps({**expected,
                "initial_sha256": hashes}, indent=2) + "\n")
            # Do not overwrite a cache created by another launcher.
            staging.rename(destination)
            staging = None
            print(f"Created cache from {SNAPSHOT}; verified {len(hashes)} files: {destination}")
        finally:
            if staging is not None:
                shutil.rmtree(staging)
            if added:
                git("worktree", "remove", "--force", str(worktree))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    prepare(args.destination)
