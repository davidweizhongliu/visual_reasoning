"""Collect file-count garbage left by expanding runs (run between batches, with no expanding run active).

  python gc_model_builds.py            report what would be removed
  python gc_model_builds.py --apply    remove it

1. Interrupted builds: a job's build/ still holds venv/ or python/ without environment_store.json (the builder
   links or discards every build that reaches a final state; a reboot or timeout leaves one in between) and no
   process holds its build.lock. A completed job's build is linked into the store; any other is discarded
   (its environment deleted; manifests, adapter and logs stay).
2. Orphaned store files: env_store files that no build links to any more (link count 1).
3. Agent work folders in agent_tmp that no running process is using.
Safe while runs are active: interrupted builds and idle agent folders are removed only when they were already
candidates at the previous pass and have not changed since (a work folder can be briefly without a process, and a
finished build briefly unlocked before the builder links it); the orphan-file pass holds the store's lock.
"""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / 'tools/video_mcp_inference/jobs'
STORE = ROOT / 'tools/video_mcp_inference/env_store'
AGENT_TMP = ROOT / 'scripts/evaluation/agent_tmp'
ENV_STORE_PY = ROOT / 'tools/video_mcp_v2/env_store.py'
PYTHON = ROOT / 'tools/video_mcp_v2/.venv/bin/python'
STATE = Path(__file__).resolve().parent / '.gc_candidates.json'   # candidates seen at the previous pass


def newest(path):
    """Latest modification time of a folder or anything inside it."""
    latest = path.stat().st_mtime
    for directory, dirs, files in os.walk(path):
        for name in dirs + files:
            try:
                latest = max(latest, (Path(directory) / name).lstat().st_mtime)
            except OSError:
                pass
    return latest


def confirmed(kind, candidates, previous, current):
    """Candidates (paths) that were also candidates at the previous pass, unchanged since."""
    stamps = {str(c): newest(c) for c in candidates}
    current[kind] = stamps
    return [c for c in candidates if previous.get(kind, {}).get(str(c)) == stamps[str(c)]]


def count(path):
    return sum(len(dirs) + len(files) for _, dirs, files in os.walk(path)) + 1


def locked(path):
    """True if another process holds an exclusive lock on path."""
    if not path.exists():
        return False
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream, fcntl.LOCK_UN)
    return False


def busy_dirs():
    """Working directories of every process of this user."""
    found = set()
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit():
            try:
                found.add(os.readlink(proc / 'cwd'))
            except OSError:
                pass
    return found


def interrupted_builds():
    for job in sorted(JOBS.iterdir()) if JOBS.is_dir() else []:
        build = job / 'build'
        if not build.is_dir() or (build / 'environment_store.json').exists():
            continue
        if not any((build / name).is_dir() for name in ('venv', 'python')) or locked(job / 'build.lock'):
            continue
        try:
            status = json.loads((job / 'job.json').read_text()).get('status', '')
        except (OSError, ValueError):
            status = ''
        yield build, ('link' if status.startswith('complete') else 'discard')


def orphaned_store_files():
    for directory, _, files in os.walk(STORE) if STORE.is_dir() else []:
        for name in files:
            path = Path(directory) / name
            try:
                if name != '.lock' and path.lstat().st_nlink == 1:
                    yield path
            except FileNotFoundError:
                continue


def idle_agent_dirs():
    busy = busy_dirs()
    for folder in sorted(AGENT_TMP.iterdir()) if AGENT_TMP.is_dir() else []:
        if folder.is_dir() and not any(b == str(folder) or b.startswith(str(folder) + '/') for b in busy):
            yield folder


def main(apply):
    try:
        previous = json.loads(STATE.read_text())
    except (OSError, ValueError):
        previous = {}
    current = {}
    found = dict(interrupted_builds())
    builds = [(b, found[b]) for b in confirmed('builds', list(found), previous, current)]
    for build, action in builds:
        print(f'interrupted build ({action}): {build}')
        if apply:
            args = [str(STORE), str(build)] if action == 'link' else ['--discard', str(build)]
            subprocess.run([str(PYTHON), str(ENV_STORE_PY), *args], check=True)
    with (STORE / '.lock').open('a') if STORE.is_dir() else open(os.devnull, 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # the store's writer lock: no build links a file while it is removed
        orphans = list(orphaned_store_files())
        print(f'orphaned store files: {len(orphans)}')
        if apply:
            for path in orphans:
                try:
                    if path.lstat().st_nlink == 1:
                        path.unlink()
                except FileNotFoundError:
                    pass
    folders = confirmed('agent_tmp', list(idle_agent_dirs()), previous, current)
    files = sum(count(f) for f in folders)
    print(f'idle agent_tmp folders: {len(folders)} ({files} files)')
    if apply:
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
    if apply:
        STATE.write_text(json.dumps(current))
    print('applied' if apply else 'report only (pass --apply to remove)')


if __name__ == '__main__':
    main('--apply' in sys.argv[1:])
