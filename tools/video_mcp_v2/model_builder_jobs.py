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
import subprocess
import threading
import time
import sys

from model_environment import normalize_environment, DEFAULT_PYTHON, PACKAGE, CHANNELS

from repository_browser import RepositoryBrowser, _clean_path
from sam3_jobs import Sam3Jobs, write_json
from sam3_queue import QueueRace, TERMINAL
from sam3_stage import file_sha256
from video_evidence import artifact_path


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
    build_script = "build_model_locally.sh"
    model_name = "Model builder"
    build_attempts = 3  # Restarts cover a killed host process (e.g. login-node reboot).
    build_grace_seconds = 60

    def __init__(self, workspace, inspector):
        self.workspace = workspace.resolve(); self.inspector = inspector
        self.tool_dir = Path(__file__).resolve().parent
        self.root = Path(os.environ.get("VR_MODEL_BUILDER_JOB_ROOT",
                                        str(self.tool_dir / "model_builder_jobs"))).resolve()
        self.queue_mode = os.environ.get("VR_MODEL_BUILDER_QUEUE_MODE", "triple")
        if self.queue_mode not in {"pli", "dual", "triple"}:
            raise ValueError("VR_MODEL_BUILDER_QUEUE_MODE must be pli, dual, or triple")
        # Frames run locally before any Slurm submission; 0 disables the smoke test.
        self.smoke_frames = int(os.environ.get("VR_MODEL_BUILDER_SMOKE_FRAMES", "8"))
        # Run the full interval on this host when the smoke test predicts it fits; 0 disables.
        self.local_max_seconds = int(os.environ.get("VR_MODEL_BUILDER_LOCAL_MAX_SECONDS", "900"))
        # Finished builds' environments are hardlinked into a content store (env_store.py), by
        # default beside the job root; "off" keeps every environment as its own copy.
        self.env_store = os.environ.get("VR_MODEL_BUILDER_ENV_STORE")
        self.default_python = os.environ.get('VR_MODEL_BUILDER_DEFAULT_PYTHON', DEFAULT_PYTHON)
        self.conda_python = os.environ.get('VR_BUILDER_CONDA_PYTHON', str(Path(sys.base_prefix) / 'bin/python'))
        self.lock = threading.RLock()
        path = artifact_path(self.workspace, "model_builder_requests.json")
        self.requests = {r["request_id"]: r for r in json.loads(path.read_text())["requests"]} if path.exists() else {}

    def _audit(self):
        write_json(artifact_path(self.workspace, "model_builder_requests.json"),
                   {"schema_version": 1, "requests": list(self.requests.values())})

    def _prepare_plan(self, plan):
        """Extension point for operator-selected, verified local model artifacts."""
        return plan

    def environment_options(self):
        return dict(default_manager='uv', default_python=self.default_python,
                    inherits_base_packages=False, managers=['uv', 'conda'],
                    conda_installer_python=self.conda_python,
                    conda_installer_exists=Path(self.conda_python).is_file(),
                    conda_channels=list(CHANNELS),
                    torch_build_requirements=dict(cuda_required_if_installed=True,
                                                  architectures=['sm_80', 'sm_90'], max_cuda='13.0'),
                    pip_indexes='PyPI by default; additional https://download.pytorch.org/whl/<variant>',
                    execution='Linux Slurm GPU; install online, inference offline',
                    environment_directory='<request>/build/venv',
                    note='Python/runtime downloads and environments are outside the checkpoint-store quota.')

    def submit(self, video_path, capability, repository_ids, adapter_code, start_frame, end_frame,
               frame_step=1, packages=None, editable_repositories=None,
               requirement_files=None, artifact_urls=None, requires_cuda=False, environment=None):
        video = self.inspector._load(video_path)
        if type(requires_cuda) is not bool:
            raise ValueError("requires_cuda must be true or false")
        if any(type(x) is not int for x in (start_frame, end_frame, frame_step)) or not (
                0 <= start_frame <= end_frame < video["frame_count"] and frame_step >= 1):
            raise ValueError("Use a valid source interval and positive frame_step")
        browser = RepositoryBrowser(self.workspace)
        repositories, artifact_urls = browser.build_sources(repository_ids, artifact_urls or [])
        environment = normalize_environment(environment, repository_ids, self.default_python)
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
            "environment": environment,
            "editable_repositories": editable_repositories, "requirement_files": normalized,
            "artifact_urls": artifact_urls, "source_sha256": file_sha256(source),
            "start_frame": start_frame, "end_frame": end_frame, "frame_step": frame_step,
            "requires_cuda": requires_cuda, "limits": {"download_bytes": int(os.environ.get("VR_MODEL_BUILDER_MAX_BYTES", str(20 * 1024**3)))}}
        plan = self._prepare_plan(plan)
        plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        identity = {"request": {"source_sha256": plan["source_sha256"]},
            "plan_sha256": plan["plan_sha256"], "runner_sha256": file_sha256(
            self.tool_dir / "model_builder_worker.py"), "sandbox_script_sha256": file_sha256(
            self.tool_dir / self.slurm_script), "build_script_sha256": file_sha256(
            self.tool_dir / self.build_script), "smoke_frames": self.smoke_frames,
            "environment_runner_sha256": file_sha256(self.tool_dir / 'model_environment.py')}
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
                    # Private copies keep restarted builds and smoke tests on the submitted scripts.
                    shutil.copy2(self.tool_dir / self.build_script, entry / "build.sh")
                    shutil.copy2(self.tool_dir / self.slurm_script, entry / "offline.sbatch")
                    record = {"status": "building", "identity": identity, "job_id": None,
                              "smoke_frames": self.smoke_frames, "requires_cuda": requires_cuda,
                              "local_max_seconds": self.local_max_seconds,
                              "builder": dict(VR_BUILDER_TOOL_DIR=str(self.tool_dir),
                                              VR_BUILDER_RUNNER_PYTHON=str(runner_python),
                                              VR_BUILDER_BASE_PYTHON=str(base_python),
                                              VR_BUILDER_UV=str(uv))}
                    if environment['manager'] == 'conda':
                        record['builder']['VR_BUILDER_CONDA_PYTHON'] = self.conda_python
                    write_json(entry / "job.json", record)
                    self._audit()  # Persist the request before building, for interruption-safe resume.
                    # Setup can outlast a tool call. Status polls submit Slurm when it finishes.
                    self._start_build(entry, record)
                    write_json(entry / "job.json", record)
            self._audit()
        return self.status(key)

    @staticmethod
    def _host_has_gpu():
        try:
            listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return listed.returncode == 0 and "GPU" in listed.stdout

    def _start_build(self, entry, record):
        """Download, install and smoke-test on this host: compute nodes have no outbound network."""
        for stale in (entry / "build", entry / "smoke", entry / "local"):
            if stale.exists():
                shutil.rmtree(stale)  # A restarted build needs the empty directory build() expects.
        record.update(build_attempt=record.get("build_attempt", 0) + 1, build_started=time.time())
        command = ["flock", "--nonblock", str(entry / "build.lock"), "bash", str(entry / "build.sh"),
                   "--plan", str(entry / "plan.json"), "--output", str(entry / "build")]
        env = dict(record["builder"], PATH="/usr/bin:/bin")
        # The host's GPU sharing settings (slot count and directory, free-memory floor, wait budget), so builds
        # share the same slots as SAM3/D4RT local runs (run_local_gpu_job.sh).
        for name in ("VR_LOCAL_GPU_SLOTS", "VR_LOCAL_GPU_SLOT_DIR", "VR_LOCAL_MIN_FREE_GPU_MIB", "VR_LOCAL_GPU_WAIT_SECONDS"):
            if os.environ.get(name):
                env[name] = os.environ[name]
        if record.get("smoke_frames"):
            frames = record["smoke_frames"]
            # The host GPU (when present and permitted) matches Slurm and keeps local runs short.
            permitted = os.environ.get("CUDA_VISIBLE_DEVICES")
            gpu = permitted != "" and self._host_has_gpu()
            if not gpu and record.get("requires_cuda"):
                frames = 0  # Records a skipped smoke test; Slurm still runs the full job.
            elif not gpu:
                env["CUDA_VISIBLE_DEVICES"] = ""  # CPU on a host without a usable GPU.
            elif permitted is not None:
                env["CUDA_VISIBLE_DEVICES"] = permitted  # Keep this process's GPU restriction.
            command += ["--smoke-output", str(entry / "smoke"), "--smoke-frames", str(frames),
                        "--offline-script", str(entry / "offline.sbatch"), "--video", str(entry / "input.mp4")]
            if frames and record.get("local_max_seconds"):
                command += ["--local-output", str(entry / "local"),
                            "--local-max-seconds", str(record["local_max_seconds"])]
        with (entry / "build.log").open("ab") as log:
            # flock marks a live builder; the lock is released if this host process dies.
            subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def _build_running(self, entry, record):
        if time.time() - record.get("build_started", 0) < self.build_grace_seconds:
            return True
        with (entry / "build.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    def _advance_build(self, entry, record):
        """Called under submit.lock: submit Slurm only after a complete build and smoke test."""
        def read(path):
            try:
                return json.loads(path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                return {}
        manifest = read(entry / "build" / "build_manifest.json")
        smoke = read(entry / "smoke" / "results" / "manifest.json") if record.get("smoke_frames") else {"status": "disabled"}
        local = read(entry / "local" / "results" / "manifest.json")
        decision = read(entry / "local" / "decision.json")
        ready = manifest.get("status") == "complete" and smoke.get("status") in {"complete", "skipped", "disabled"}
        # Wait only while a local full run may still be produced.
        local_pending = (record.get("local_max_seconds") and smoke.get("status") == "complete"
                         and decision.get("mode") != "slurm" and self._build_running(entry, record))
        if manifest.get("status") == "failed":
            record.update(status="failed", stage="build",
                          error=manifest.get("error", "Local build failed; inspect model_inference_logs"))
        elif smoke.get("status") == "failed":
            record.update(status="failed", stage="smoke",
                          error=smoke.get("error", "Local smoke test failed; inspect model_inference_logs"))
        elif (ready and local.get("status") == "failed" and decision.get("exit_code") != 124
              and not re.search(r"out of memory|OutOfMemory|CUDA error|CUBLAS|cuDNN|Killed",
                                str(local.get("error", "")), re.I)):
            # A code error on the full interval would fail identically on Slurm: return it now.
            record.update(status="failed", stage="full_run", local_run=decision,
                          error=local.get("error", "Local full run failed; inspect model_inference_logs"))
        elif ready and local.get("status") == "complete":
            # Same offline script and sandbox as Slurm, on the full interval: no job needed.
            record.update(status="complete_local", results_relative="local/results", smoke_result=smoke.get("status"),
                          local_run=decision)
        elif ready and not local_pending:
            # Too long for this host, or the local run failed or timed out: use Slurm.
            record["smoke_result"] = smoke.get("status")
            record["local_run"] = dict(decision, result=local.get("status"))
            self._submit_slurm(entry, record)
        elif self._build_running(entry, record):
            return
        elif record.get("build_attempt", 0) < self.build_attempts:
            self._start_build(entry, record)
        else:
            record.update(status="failed", stage="build",
                          error="Local build stopped without a manifest repeatedly; inspect model_inference_logs")
        write_json(entry / "job.json", record)

    def _submit_slurm(self, entry, record):
        if os.environ.get("VR_GPU_QUEUE") == "local":
            # A host without Slurm (VR_GPU_QUEUE=local, set by the launcher where there is no sbatch): only the local run exists.
            decision = record.get("local_run") or {}
            record.update(status="failed", stage="full_run", error=(
                "No Slurm on this host (VR_GPU_QUEUE=local) and the local full run did not complete: "
                + (decision.get("reason") or f"result {decision.get('result')}, exit {decision.get('exit_code')}")
                + "; inspect model_inference_logs or raise VR_MODEL_BUILDER_LOCAL_MAX_SECONDS"))
            write_json(entry / "job.json", record)
            return
        record["status"] = "submitting"
        write_json(entry / "job.json", record)  # Before sbatch: never blindly retry.
        args = ["sbatch", "--parsable", "--export=ALL", "--chdir", str(entry),
            "--output", str(entry / "slurm.out"), "--error", str(entry / "slurm.err"),
            str(self.tool_dir / self.slurm_script), "--plan", str(entry / "plan.json"),
            "--build", str(entry / "build"), "--video", str(entry / "input.mp4"),
            "--output", str(entry / "results")]
        # The sbatch script runs its sandbox with env -i; provider credentials never reach it.
        env = {k: v for k, v in os.environ.items()
               if not any(s in k.upper() for s in ("DEEPSEEK", "ANTHROPIC", "OPENAI", "SECRET"))}
        env.update(record["builder"])
        if self.queue_mode in {"dual", "triple"}:
            QueueRace(self, write_json).submit(entry, record, args, env)
        else:
            self._submit_one(entry, record, args, env)

    def _status(self, request_id):
        request = self.requests[request_id]; entry = self.root / request_id
        with (entry / "submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            record = json.loads((entry / "job.json").read_text())
            if record.get("status") == "building":
                self._advance_build(entry, record)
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
            # Shared local build; requests submitted before local builds used <profile>/build.
            locations = [entry / "build" / "build_manifest.json", result.parent / "build" / "build_manifest.json"]
            locations = [p for p in locations if p.is_file() and not p.is_symlink()]
            build_manifest = next((p for p in locations
                                   if file_sha256(p) == manifest.get("build_manifest_sha256")), None)
            if build_manifest is None and locations:
                build_manifest = locations[0]
            if build_manifest:
                shutil.copy2(build_manifest, artifact_path(self.workspace, destination / "build_manifest.json"))
            response.update(status="complete", results_path=relative,
                            note="Inspect source frames before treating custom predictions as task evidence.")
        elif manifest.get("status") == "failed":
            response.update(status="failed", stage=manifest.get("stage", "inference"),
                            error=manifest.get("error", "Custom model job failed")[:1000])
        elif not record.get("job_id"):
            response.update(status=record["status"], error=record.get("error"))
            if record.get("stage"):
                response["stage"] = record["stage"]
            try:  # A build waiting for host GPU memory says so instead of looking stuck.
                interim = json.loads((entry / "local" / "decision.json").read_text())
                if interim.get("mode") == "waiting_for_gpu":
                    response["local_run"] = interim
            except (FileNotFoundError, json.JSONDecodeError):
                pass
        else:
            state, code = self._slurm_state(record["job_id"])
            response.update(slurm_state=state, exit_code=code,
                status="failed" if state in TERMINAL else "running" if state in {"RUNNING", "COMPLETING"} else "queued")
        if response["status"] in {"complete", "failed"}:
            self._settle_environment(entry, response["status"])
        request.update(response); self._audit(); return response

    def _settle_environment(self, entry, status):
        """Once a request is final, dedupe its environment into the store (or drop a failed one)."""
        build = entry / "build"
        if self.env_store == "off" or not build.is_dir():
            return
        try:  # Status is polled repeatedly; start the work exactly once.
            os.close(os.open(entry / "environment_store.started", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return
        # Complete builds stay usable for reruns and cached recipes; failed ones are never reused.
        store = self.env_store or str(self.root.parent / "env_store")
        args = ["--discard", str(build)] if status == "failed" else [store, str(build)]
        with (entry / "environment_store.log").open("a") as log:
            subprocess.Popen([sys.executable, str(self.tool_dir / "env_store.py"), *args],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def result(self, results_path):
        root = artifact_path(self.workspace, results_path)
        manifest = json.loads(artifact_path(self.workspace, root / "manifest.json").read_text())
        path = artifact_path(self.workspace, root / "predictions.json")
        if manifest.get("status") != "complete" or file_sha256(path) != manifest.get("predictions_sha256"):
            raise ValueError("Invalid custom model result")
        return {"repositories": manifest["repositories"], "predictions": json.loads(path.read_text()),
                "source_sha256": manifest["source_sha256"], "note": manifest["note"]}
