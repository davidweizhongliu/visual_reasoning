"""Build researched repositories online, then run their adapter offline.

This worker is always invoked through bubblewrap: build by build_model_locally.sh
on the submitting host, inference by run_model_builder.sbatch on a compute node.
The build phase has no source video; the inference phase has no network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import urllib.request
import urllib.parse
import zipfile

# The sandbox launches this file through runpy with -I -S, which intentionally
# omits the script directory. Only add our read-only trusted worker directory.
if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_environment import create_environment, record_environment, validate_torch_build


SOURCE_SUFFIXES = {'.py', '.json', '.yaml', '.yml', '.txt', '.md', '.toml', '.cfg',
                   '.ini', '.in', '.c', '.cpp', '.h', '.hpp', '.cu', '.cuh', '.sh',
                   '.model', '.tiktoken', '.jinja', '.jinja2'}


def source_file(name):
    """HF source/config/tokenizer files only; checkpoint bytes come from acquisition."""
    return Path(name).suffix.lower() in SOURCE_SUFFIXES or Path(name).name in {'LICENSE', 'Makefile'}


def cached_mounts(plan):
    """Called by the trusted host wrapper, before any repository code executes."""
    mounts = []
    for i, item in enumerate(plan.get('cached_artifacts', [])):
        path = Path(item['local_path'])
        if any(p.is_symlink() for p in [path, *path.parents]) or not path.is_file():
            raise ValueError('Cached checkpoint must be a regular file without symlinks')
        if path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            raise ValueError('Cached checkpoint bytes changed: ' + item['filename'])
        mounts.extend(['--ro-bind', str(path), f'/cached/{i:05d}'])
    # Completed outputs of other model runs for this video (e.g. a ball track).
    for item in plan.get('input_results', []):
        path = Path(item['path'])
        if not re.fullmatch(r'[0-9a-f]{64}', item['request_id']):
            raise ValueError('Invalid input request identity')
        if any(p.is_symlink() for p in [path, *path.parents]) or not path.is_file():
            raise ValueError('Input predictions must be a regular file without symlinks')
        if path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            raise ValueError('Input predictions changed: ' + item['request_id'])
        mounts.extend(['--dir', f'/inputs/{item["request_id"]}',
                       '--ro-bind', str(path), f'/inputs/{item["request_id"]}/predictions.json'])
    return mounts


def cached_links(plan, output):
    for i, item in enumerate(plan.get('cached_artifacts', [])):
        destination = output / 'artifacts' / item['repository_id'] / item['filename']
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(f'/cached/{i:05d}')
        # HF loaders expect the documented relative paths beside model configs.
        for repo in plan['repositories']:
            source = item.get('source', {})
            if (source.get('kind') == 'huggingface' and repo['kind'] == 'huggingface'
                    and source.get('repo_id') == repo['repo_id'] and source.get('revision') == repo['revision']):
                relative = Path(source['path'])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Invalid cached HF repository path')
                target = output / 'repos' / repo['repository_id'] / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(f'/cached/{i:05d}')


OVERLAY_KINDS = {'box': 'xyxy', 'point': 'xy', 'keypoints': 'points', 'line': 'points'}


def validate_overlay(items):
    """Drawable source-pixel primitives: box/point/keypoints/line, optional track/label/score."""
    if not isinstance(items, list) or len(items) > 200:
        raise ValueError('Each ok record needs "overlay": a list of at most 200 drawable items (may be empty)')
    def xy(p, nullable=False):
        if p is None and nullable: return
        if (not isinstance(p, list) or len(p) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                          or not math.isfinite(v) for v in p)):
            raise ValueError('Overlay coordinates are finite [x, y] source pixels')
    for item in items:
        if not isinstance(item, dict) or item.get('kind') not in OVERLAY_KINDS:
            raise ValueError('Overlay item kind must be one of: ' + ', '.join(OVERLAY_KINDS))
        extra = set(item) - {'kind', OVERLAY_KINDS[item['kind']], 'track', 'label', 'score', 'role', 'edges', 'closed'}
        if extra: raise ValueError('Unknown overlay fields: ' + ', '.join(sorted(extra)))
        kind, geometry = item['kind'], item.get(OVERLAY_KINDS[item['kind']])
        if kind == 'box':
            if not isinstance(geometry, list) or len(geometry) != 4: raise ValueError('box needs xyxy=[x0, y0, x1, y1]')
            xy(geometry[:2]); xy(geometry[2:])
            if geometry[2] < geometry[0] or geometry[3] < geometry[1]: raise ValueError('box xyxy must have x1>=x0, y1>=y0')
        elif kind == 'point':
            xy(geometry)
        else:
            if not isinstance(geometry, list) or not 1 <= len(geometry) <= 512:
                raise ValueError(kind + ' needs 1..512 points')
            for p in geometry: xy(p, nullable=kind == 'keypoints')
        edges = item.get('edges', [])
        if (kind != 'keypoints' and 'edges' in item) or not isinstance(edges, list) or any(
                not isinstance(e, list) or len(e) != 2 or any(type(i) is not int or not 0 <= i < len(geometry) for i in e)
                for e in edges):
            raise ValueError('keypoints edges are [i, j] index pairs into points')
        if 'closed' in item and (kind != 'line' or not isinstance(item['closed'], bool)):
            raise ValueError('closed is a boolean for lines')
        if 'track' in item and (isinstance(item['track'], bool) or not isinstance(item['track'], (int, str))
                                or len(str(item['track'])) > 40):
            raise ValueError('track is a short id (int or string)')
        if 'label' in item and (not isinstance(item['label'], str) or len(item['label']) > 40):
            raise ValueError('label is a string of at most 40 characters')
        if 'score' in item and item['score'] is not None and (isinstance(item['score'], bool)
                or not isinstance(item['score'], (int, float)) or not math.isfinite(item['score'])):
            raise ValueError('score is a finite number or null')
        if item.get('role', 'primary') not in {'primary', 'candidate'}:
            raise ValueError('role is primary or candidate')


def validate_predictions(value, plan):
    """Check frame alignment/coverage, not the semantic truth of model predictions."""
    if not plan.get('prediction_contract'):
        return
    if not isinstance(value, dict) or value.get('schema_version') != 1:
        raise ValueError('Predictions need schema_version=1 and a records array')
    if not isinstance(value.get('output_description'), str) or not value['output_description'].strip():
        raise ValueError('Describe output fields, units, coordinate transforms and missing-value semantics')
    records = value.get('records')
    expected = list(range(plan['start_frame'], plan['end_frame'] + 1, plan['frame_step']))
    if not isinstance(records, list) or len(records) != len(expected):
        raise ValueError('One record per requested frame is required, including unavailable frames')
    for row, frame in zip(records, expected):
        if not isinstance(row, dict) or type(row.get('frame_index')) is not int or row['frame_index'] != frame:
            raise ValueError('Records must preserve every requested source frame in order')
        if row.get('status') not in {'ok', 'unavailable'} or not isinstance(row.get('data'), dict):
            raise ValueError('Each record needs status ok/unavailable and a data object')
        if row['status'] == 'unavailable' and not str(row.get('reason', '')).strip():
            raise ValueError('Unavailable frames need a reason, never invented predictions')
        # Contract 2 adds a drawable layer so agents can see predictions on the frames.
        if 'overlay' in row or (plan['prediction_contract'] >= 2 and row['status'] == 'ok'):
            validate_overlay(row.get('overlay'))
    def finite(obj):
        if isinstance(obj, float) and not math.isfinite(obj):
            raise ValueError('Predictions cannot contain NaN or infinity; use null')
        if isinstance(obj, dict):
            for v in obj.values(): finite(v)
        elif isinstance(obj, list):
            for v in obj: finite(v)
    finite(value)


def write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_file_hashes(output: Path):
    """Hash source/provenance files without traversing installed runtimes/packages."""
    files = {}
    for directory, children, names in os.walk(output, followlinks=False):
        root = Path(directory)
        if root == output:
            children[:] = [name for name in children if name not in {'venv', 'python'}]
        for name in names:
            path = root / name
            if path.is_file() and not path.is_symlink():
                files[path.relative_to(output).as_posix()] = sha256(path)
    return dict(sorted(files.items()))


def safe_extract(archive: Path, destination: Path):
    with zipfile.ZipFile(archive) as stored:
        members = stored.infolist()
        if len(members) > 50_000:
            raise ValueError("Repository archive contains too many files")
        for item in members:
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Repository archive escapes destination")
        stored.extractall(destination)
    roots = [path for path in destination.iterdir() if path.is_dir()]
    if len(roots) == 1:
        for child in list(roots[0].iterdir()):
            child.rename(destination / child.name)
        roots[0].rmdir()


def github_archive_url(repo) -> str:
    # Plans pinned before repository names were normalised may still carry a submodule-style .git suffix,
    # which GitHub's archive endpoint answers with 404.
    name = repo["repo_id"].strip().rstrip("/")
    name = name[:-4] if name.lower().endswith(".git") else name
    return f"https://github.com/{name}/archive/{repo['revision']}.zip"


def download(url: str, destination: Path, maximum: int):
    request = urllib.request.Request(url, headers={"User-Agent": "visual-reasoning-model-builder/1"})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as output:
        declared = int(response.headers.get("Content-Length", "0") or 0)
        if declared > maximum:
            raise ValueError("Download exceeds artifact limit")
        total = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > maximum:
                raise ValueError("Download exceeds artifact limit")
            output.write(chunk)
    return total


def sanitize_requirements(source: Path, destination: Path):
    clean = []
    for raw in source.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        if ("http://" in low or "https://" in low or "git+" in low or " @ " in line
                or line.startswith(("-e", "--editable", "--index", "--extra-index", "--find-links"))):
            raise ValueError("Requirements may not introduce unreviewed repositories or indexes")
        clean.append(line)
    destination.write_text("\n".join(clean) + "\n")


def run(command, *, env=None, timeout=1800):
    result = subprocess.run(command, text=True, capture_output=True, env=env, timeout=timeout)
    if result.returncode:
        tail = (result.stdout + "\n" + result.stderr)[-4000:]
        raise RuntimeError("Build command failed: " + " ".join(command[:5]) + "\n" + tail)
    return result


def build(plan_path: Path, output: Path):
    plan = json.loads(plan_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    repos_root = output / "repos"; repos_root.mkdir()
    artifacts_root = output / "artifacts"; artifacts_root.mkdir()
    maximum = int(plan["limits"]["download_bytes"])
    downloaded = 0

    for repo in plan["repositories"]:
        destination = repos_root / repo["repository_id"]
        destination.mkdir()
        if repo["kind"] == "github":
            archive = output / (repo["repository_id"] + ".zip")
            url = github_archive_url(repo)
            downloaded += download(url, archive, maximum - downloaded)
            safe_extract(archive, destination)
            archive.unlink()
        elif repo["kind"] == "huggingface":
            from huggingface_hub import HfApi, snapshot_download
            info = HfApi(endpoint="https://huggingface.co").model_info(
                repo["repo_id"], revision=repo["revision"], files_metadata=True)
            if info.sha != repo["revision"]:
                raise ValueError("Hugging Face revision changed during build")
            entries = [item for item in (info.siblings or [])
                       if not plan.get('cached_only') or source_file(item.rfilename)]
            sizes = [item.size for item in entries]
            if any(size is None for size in sizes):
                raise ValueError("Cannot enforce size limit for a Hugging Face file")
            expected = sum(sizes)
            if downloaded + expected > maximum:
                raise ValueError("Repository snapshots exceed download limit")
            snapshot_download(repo_id=repo["repo_id"], repo_type="model", revision=repo["revision"],
                              local_dir=str(destination), max_workers=2,
                              allow_patterns=[item.rfilename for item in entries] if plan.get('cached_only') else None,
                              endpoint="https://huggingface.co")
            downloaded += sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())
            if downloaded > maximum:
                raise ValueError("Repository snapshots exceed download limit")
        else:
            raise ValueError("Unknown repository kind")

    for index, url in enumerate(plan["artifact_urls"]):
        parsed = urllib.parse.urlparse(url)
        name = Path(parsed.path).name or f"artifact-{index:02d}.bin"
        name = f"{index:02d}-" + "".join(c if c.isalnum() or c in ".-_" else "_" for c in name)[:120]
        downloaded += download(url, artifacts_root / name, maximum - downloaded)

    cached_links(plan, output)

    # Tokens are used only by our downloader and are removed before any remote
    # package build/setup code executes.
    install_env = {k: v for k, v in os.environ.items()
                   if not any(s in k.upper() for s in ("TOKEN", "SECRET", "API_KEY"))}
    install_env.update(HOME="/tmp", PIP_DISABLE_PIP_VERSION_CHECK="1", HF_HUB_OFFLINE="1")
    environment = plan.get('environment')
    extra_packages = []
    if environment:
        extra_packages = create_environment(environment, repos_root, output, run, install_env)
    else:
        # Resume plans produced before explicit model environments were introduced.
        run(["/uv/uv", "venv", "--system-site-packages", "--python", "/base/bin/python",
             str(output / "venv")], env=install_env)
    python = str(output / "venv/bin/python")
    install = ["/uv/uv", "pip", "install", "--python", python]
    for index in (environment or {}).get('pip_indexes', []):
        install += ['--index', index]
    dependencies = []
    for item in plan["requirement_files"]:
        source = repos_root / item["repository_id"] / item["path"]
        if not source.is_file():
            raise ValueError("Documented requirements file is missing: " + item["path"])
        sanitized = output / ("requirements-" + item["repository_id"] + ".txt")
        sanitize_requirements(source, sanitized)
        dependencies += ['-r', str(sanitized)]
    dependencies += plan['packages'] + extra_packages
    for repository_id in plan["editable_repositories"]:
        dependencies += ['-e', str(repos_root / repository_id)]
    if dependencies:
        run(install + dependencies, env=install_env)
    if environment:
        run(['/uv/uv', 'pip', 'check', '--python', python], env=install_env)
        record_environment(environment, output, run, install_env)
    torch_compatibility = validate_torch_build(output, run, install_env)

    adapter = output / "adapter.py"
    adapter.write_text(plan["adapter_code"])
    if environment:
        run([python, '-I', '-m', 'py_compile', str(adapter)], env=install_env)
    else:
        py_compile.compile(str(adapter), doraise=True)
    freeze = run(["/uv/uv", "pip", "freeze", "--python", python], env=install_env).stdout
    (output / "environment.lock.txt").write_text(freeze)
    files = build_file_hashes(output)
    write_json(output / "build_manifest.json", {
        "status": "complete", "schema_version": 1, "repositories": plan["repositories"],
        "downloaded_bytes": downloaded, "adapter_sha256": sha256(adapter),
        "cached_artifacts": plan.get('cached_artifacts', []),
        "environment": environment,
        "torch_compatibility": torch_compatibility,
        "environment_lock_sha256": sha256(output / "environment.lock.txt"), "files_sha256": files,
        "note": "Built online without the evaluation video, raw prompt, dataset tree, or API credentials."})


def infer(plan_path: Path, build_root: Path, video: Path, output: Path, smoke_frames: int = 0):
    plan = json.loads(plan_path.read_text())
    if smoke_frames:
        # Pre-submission check on the submitting host: the first frames of the interval.
        plan["end_frame"] = min(plan["end_frame"], plan["start_frame"] + (smoke_frames - 1) * plan["frame_step"])
    manifest = json.loads((build_root / "build_manifest.json").read_text())
    if manifest.get("status") != "complete" or sha256(build_root / "adapter.py") != manifest["adapter_sha256"]:
        raise ValueError("Build manifest or adapter changed")
    for i, item in enumerate(plan.get('cached_artifacts', [])):
        path = Path(f'/cached/{i:05d}')
        if path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            raise ValueError('Mounted checkpoint changed before inference')
    for item in plan.get('input_results', []):
        path = Path('/inputs') / item['request_id'] / 'predictions.json'
        if path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            raise ValueError('Mounted input predictions changed before inference')
    if plan.get('prediction_contract') and sha256(video) != plan['source_sha256']:
        raise ValueError('Inference video no longer matches the selected source')
    output.mkdir(parents=True, exist_ok=True)
    command = [str(build_root / "venv/bin/python"), str(build_root / "adapter.py"),
        "--video", str(video), "--output", str(output / "predictions.json"),
        "--start-frame", str(plan["start_frame"]), "--end-frame", str(plan["end_frame"]),
        "--frame-step", str(plan["frame_step"]), "--model-root", str(build_root)]
    if plan.get('input_results'):
        command += ["--inputs", "/inputs"]  # /inputs/<request_id>/predictions.json
    env = {"PATH": str(build_root / "venv/bin") + ":/usr/bin:/bin", "HOME": "/tmp",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "NO_PROXY": "*",
           "OMP_NUM_THREADS": os.environ.get("SLURM_CPUS_PER_TASK", "4")}
    if "CUDA_VISIBLE_DEVICES" in os.environ:  # Empty hides GPUs during CPU smoke tests.
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    if (manifest.get('environment') or {}).get('manager') == 'conda':
        command = ['/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', 'model-inference',
                   str(build_root / 'environment.activate.sh'), *command]
    run(command, env=env, timeout=900 if smoke_frames else 3600)
    prediction = output / "predictions.json"
    if prediction.is_symlink() or not prediction.is_file():
        raise ValueError("Adapter must produce predictions.json (a regular file) at --output")
    if prediction.stat().st_size > 64_000_000:
        raise ValueError(f"predictions.json is {prediction.stat().st_size / 1e6:.0f} MB; keep it at most 64 MB "
                         "(round coordinates, drop per-pixel/dense fields or keep only summary items per frame)")
    validate_predictions(json.loads(prediction.read_text()), plan)
    write_json(output / "manifest.json", {
        "status": "complete", "schema_version": 1, "kind": "custom_model",
        "source_sha256": plan["source_sha256"], "plan_sha256": plan["plan_sha256"],
        "build_manifest_sha256": sha256(build_root / "build_manifest.json"),
        "predictions_sha256": sha256(prediction), "repositories": plan["repositories"],
        "cached_artifacts": plan.get('cached_artifacts', []), "smoke_frames": smoke_frames,
        "note": "Custom repository prediction; verify semantics and identity against source frames."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--plan", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    infer_parser = sub.add_parser("infer")
    infer_parser.add_argument("--plan", type=Path, required=True)
    infer_parser.add_argument("--build", type=Path, required=True)
    infer_parser.add_argument("--video", type=Path, required=True)
    infer_parser.add_argument("--output", type=Path, required=True)
    infer_parser.add_argument("--smoke-frames", type=int, default=0)
    mount_parser = sub.add_parser('mounts')
    mount_parser.add_argument('--plan', type=Path, required=True)
    mount_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'mounts':
            args.output.write_bytes(b''.join(s.encode() + b'\0' for s in cached_mounts(json.loads(args.plan.read_text()))))
        elif args.command == "build":
            build(args.plan, args.output)
        else:
            infer(args.plan, args.build, args.video, args.output, args.smoke_frames)
    except Exception as exc:
        target = args.output
        target.mkdir(parents=True, exist_ok=True)
        message = str(exc)
        if len(message) > 2000:  # Keep the command and the final traceback lines.
            message = message[:300] + "\n...\n" + message[-1700:]
        write_json(target / ("build_manifest.json" if args.command == "build" else "manifest.json"),
                   {"status": "failed", "stage": args.command,
                    "error": type(exc).__name__ + ": " + message})
        raise
