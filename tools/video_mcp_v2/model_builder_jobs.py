"""Slurm lifecycle for repository-researched custom model adapters."""
from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import threading

from repository_browser import RepositoryBrowser, _clean_path
from sam3_jobs import Sam3Jobs, write_json
from sam3_queue import QueueRace, TERMINAL
from sam3_stage import file_sha256
from video_evidence import artifact_path


PACKAGE = re.compile(r"[A-Za-z0-9_.-]+(?:\[[A-Za-z0-9_,.-]+\])?(?:(?:==|>=|<=|~=|!=|>|<)[A-Za-z0-9_.+!-]+(?:,[A-Za-z0-9_.+!<>=-]+)*)?")
BLOCKED_IMPORTS = {"requests", "urllib", "httpx", "aiohttp", "socket", "ftplib", "boto3", "paramiko"}


def validate_adapter(code: str):
    if not isinstance(code, str) or not 100 <= len(code) <= 65_536:
        raise ValueError("adapter_code must be 100..65536 characters")
    tree = ast.parse(code)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    blocked = imports & BLOCKED_IMPORTS
    if blocked:
        raise ValueError("Inference adapter may not import networking modules: " + ", ".join(sorted(blocked)))
    if "predictions.json" not in code:
        raise ValueError("Adapter must write the requested predictions.json output")
    return hashlib.sha256(code.encode()).hexdigest()


class ModelBuilderJobs(Sam3Jobs):
    slurm_script = "run_model_builder.sbatch"
    model_name = "Model builder"

    def __init__(self, workspace, inspector):
        self.workspace = workspace.resolve(); self.inspector = inspector
        self.tool_dir = Path(__file__).resolve().parent
        self.root = Path(os.environ.get("VR_MODEL_BUILDER_JOB_ROOT",
                                        str(self.tool_dir / "model_builder_jobs"))).resolve()
        self.queue_mode = os.environ.get("VR_MODEL_BUILDER_QUEUE_MODE", "triple")
        if self.queue_mode not in {"pli", "dual", "triple"}:
            raise ValueError("VR_MODEL_BUILDER_QUEUE_MODE must be pli, dual, or triple")
        self.lock = threading.RLock()
        path = artifact_path(self.workspace, "model_builder_requests.json")
        self.requests = {r["request_id"]: r for r in json.loads(path.read_text())["requests"]} if path.exists() else {}

    def _audit(self):
        write_json(artifact_path(self.workspace, "model_builder_requests.json"),
                   {"schema_version": 1, "requests": list(self.requests.values())})

    def _prepare_plan(self, plan):
        """Extension point for operator-selected, verified local model artifacts."""
        return plan

    def submit(self, video_path, capability, repository_ids, adapter_code, start_frame, end_frame,
               frame_step=1, packages=None, editable_repositories=None,
               requirement_files=None, artifact_urls=None):
        video = self.inspector._load(video_path)
        if any(type(x) is not int for x in (start_frame, end_frame, frame_step)) or not (
                0 <= start_frame <= end_frame < video["frame_count"] and frame_step >= 1):
            raise ValueError("Use a valid source interval and positive frame_step")
        browser = RepositoryBrowser(self.workspace)
        repositories, artifact_urls = browser.build_sources(repository_ids, artifact_urls or [])
        if not repositories or any(repo["capability"] != capability for repo in repositories):
            raise ValueError("All repositories must come from the selected capability research chain")
        adapter_sha = validate_adapter(adapter_code)
        packages = packages or []
        if not isinstance(packages, list) or len(packages) > 40 or any(
                not isinstance(p, str) or not PACKAGE.fullmatch(p) for p in packages):
            raise ValueError("packages must be up to 40 PyPI names/version constraints; URLs are not allowed")
        editable_repositories = editable_repositories or []
        if (not isinstance(editable_repositories, list) or len(set(editable_repositories)) != len(editable_repositories)
                or any(key not in repository_ids for key in editable_repositories)):
            raise ValueError("editable_repositories must be distinct selected repository IDs")
        normalized = []
        for item in requirement_files or []:
            if not isinstance(item, dict) or item.get("repository_id") not in repository_ids:
                raise ValueError("Each requirements file must belong to a selected repository")
            path = _clean_path(item.get("path", ""))
            if PurePosixPath(path).suffix.lower() not in {".txt", ".in"}:
                raise ValueError("Requirements files must end in .txt or .in")
            normalized.append({"repository_id": item["repository_id"], "path": path})
        if len(normalized) > 8:
            raise ValueError("Use at most eight requirements files")
        source = Path(video["path"])
        plan = {
            "schema_version": 1, "capability": capability, "repositories": repositories,
            "adapter_code": adapter_code, "adapter_sha256": adapter_sha, "packages": packages,
            "editable_repositories": editable_repositories, "requirement_files": normalized,
            "artifact_urls": artifact_urls, "source_sha256": file_sha256(source),
            "start_frame": start_frame, "end_frame": end_frame, "frame_step": frame_step,
            "limits": {"download_bytes": int(os.environ.get("VR_MODEL_BUILDER_MAX_BYTES", str(20 * 1024**3)))}}
        plan = self._prepare_plan(plan)
        plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        identity = {"request": {"source_sha256": plan["source_sha256"]},
            "plan_sha256": plan["plan_sha256"], "runner_sha256": file_sha256(
            self.tool_dir / "model_builder_worker.py"), "sandbox_script_sha256": file_sha256(
            self.tool_dir / self.slurm_script)}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        # Preserve the venv path: resolving its Python symlink discards installed
        # runner dependencies when the sbatch wrapper mounts the environment.
        runner_python = Path(os.environ.get("VR_VIDEO_PYTHON", str(self.tool_dir / ".venv/bin/python"))).absolute()
        base_python = Path(os.environ.get("VR_BUILDER_BASE_PYTHON",
                           "/scratch/gpfs/KARTHIKN/dl3533/conda/envs/d4rt/bin/python")).resolve()
        uv = Path(os.environ.get("VR_BUILDER_UV", "/scratch/gpfs/KARTHIKN/dl3533/.uv/bin/uv")).resolve()
        if not all(path.is_file() for path in (runner_python, base_python, uv)):
            raise ValueError("Builder runner Python, base Python, and uv must exist")
        with self.lock:
            self.requests.setdefault(key, {"request_id": key, "video_path": video_path,
                "parameters": {k: v for k, v in plan.items() if k != "adapter_code"},
                "adapter_sha256": adapter_sha, "status": "preparing"})
            entry = self.root / key; entry.mkdir(parents=True, exist_ok=True)
            with (entry / "submit.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not (entry / "job.json").exists():
                    shutil.copy2(source, entry / "input.mp4")
                    if file_sha256(entry / "input.mp4") != plan["source_sha256"]:
                        raise ValueError("Video changed during builder submission")
                    write_json(entry / "plan.json", plan)
                    record = {"status": "submitting", "identity": identity, "job_id": None}
                    write_json(entry / "job.json", record)
                    self._audit()  # Persist the request before sbatch, for interruption-safe resume.
                    args = ["sbatch", "--parsable", "--export=ALL", "--chdir", str(entry),
                        "--output", str(entry / "slurm.out"), "--error", str(entry / "slurm.err"),
                        str(self.tool_dir / self.slurm_script), "--plan", str(entry / "plan.json"),
                        "--video", str(entry / "input.mp4"), "--output", str(entry / "results")]
                    # GitHub/HF tokens may be used by our download worker. The sbatch
                    # script removes all provider credentials before untrusted setup.
                    env = {k: v for k, v in os.environ.items()
                           if not any(s in k.upper() for s in ("DEEPSEEK", "ANTHROPIC", "OPENAI", "SECRET"))}
                    env.update(VR_BUILDER_TOOL_DIR=str(self.tool_dir),
                               VR_BUILDER_RUNNER_PYTHON=str(runner_python),
                               VR_BUILDER_BASE_PYTHON=str(base_python), VR_BUILDER_UV=str(uv))
                    if self.queue_mode in {"dual", "triple"}:
                        QueueRace(self, write_json).submit(entry, record, args, env)
                    else:
                        self._submit_one(entry, record, args, env)
                    write_json(entry / "job.json", record)
            self._audit()
        return self.status(key)

    def _status(self, request_id):
        request = self.requests[request_id]; entry = self.root / request_id
        with (entry / "submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            record = json.loads((entry / "job.json").read_text())
            if "candidates" in record:
                QueueRace(self, write_json).select(entry, record)
        result = entry / record.get("results_relative", "results")
        try:
            manifest = json.loads((result / "manifest.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            manifest = {}
        response = {"request_id": request_id, "job_id": record.get("job_id"),
                    "selected_profile": record.get("selected_profile")}
        if manifest.get("status") == "complete":
            predictions = result / "predictions.json"
            if predictions.is_symlink():
                raise ValueError("Custom model predictions cannot be a symlink")
            if (manifest.get("source_sha256") != request["parameters"]["source_sha256"]
                    or manifest.get("plan_sha256") != request["parameters"]["plan_sha256"]
                    or file_sha256(predictions) != manifest.get("predictions_sha256")):
                raise ValueError("Custom model result/provenance mismatch")
            relative = "model_builder_results/" + request_id
            destination = artifact_path(self.workspace, relative); destination.mkdir(parents=True, exist_ok=True)
            for name in ("manifest.json", "predictions.json"):
                source = result / name
                if source.is_symlink():
                    raise ValueError("Custom model result cannot contain symlinks")
                shutil.copy2(source, artifact_path(self.workspace, destination / name))
            build_manifest = result.parent / "build" / "build_manifest.json"
            if build_manifest.is_file() and not build_manifest.is_symlink():
                shutil.copy2(build_manifest, artifact_path(self.workspace, destination / "build_manifest.json"))
            response.update(status="complete", results_path=relative,
                            note="Inspect source frames before treating custom predictions as task evidence.")
        elif manifest.get("status") == "failed":
            response.update(status="failed", stage=manifest.get("stage", "inference"),
                            error=manifest.get("error", "Custom model job failed")[:1000])
        elif not record.get("job_id"):
            response.update(status=record["status"], error=record.get("error"))
        else:
            state, code = self._slurm_state(record["job_id"])
            response.update(slurm_state=state, exit_code=code,
                status="failed" if state in TERMINAL else "running" if state in {"RUNNING", "COMPLETING"} else "queued")
        request.update(response); self._audit(); return response

    def result(self, results_path):
        root = artifact_path(self.workspace, results_path)
        manifest = json.loads(artifact_path(self.workspace, root / "manifest.json").read_text())
        path = artifact_path(self.workspace, root / "predictions.json")
        if manifest.get("status") != "complete" or file_sha256(path) != manifest.get("predictions_sha256"):
            raise ValueError("Invalid custom model result")
        return {"repositories": manifest["repositories"], "predictions": json.loads(path.read_text()),
                "source_sha256": manifest["source_sha256"], "note": manifest["note"]}
