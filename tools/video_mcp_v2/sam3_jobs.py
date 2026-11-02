"""Model-requested SAM3 Slurm jobs with exact-request caching and local result copies."""

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

from sam3_stage import copy_result, file_sha256
from sam3_results import seed_neighbors
from sam3_queue import QueueRace, TERMINAL



def write_json(path, data):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


class Sam3Jobs:
    """Only requests recorded in this evaluation workspace can be polled or staged."""

    def __init__(self, workspace, inspector, cache_root=None):
        self.workspace = workspace.resolve(strict=True)
        self.inspector = inspector
        self.tool_dir = Path(__file__).resolve().parent
        self.root = Path(cache_root or os.environ.get(
            "VR_SAM3_JOB_ROOT", str(self.tool_dir / "sam3_jobs"))).expanduser().resolve()
        self.queue_mode = os.environ.get("VR_SAM3_QUEUE_MODE", "pli")
        if self.queue_mode not in {"pli", "dual", "triple"}:
            raise ValueError("VR_SAM3_QUEUE_MODE must be pli, dual, or triple")
        self.requests = {}
        audit = self.workspace / "sam3_requests.json"
        if audit.is_symlink():
            raise ValueError("Request audit path cannot be a symlink")
        if audit.exists():
            restored = json.loads(audit.read_text())["requests"]
            self.requests = {r["request_id"]: r for r in restored}
        self.lock = threading.RLock()

    def _command(self, args, **kwargs):
        return subprocess.run(args, capture_output=True, text=True, timeout=20, **kwargs)

    def _audit(self):
        path = self.workspace / "sam3_requests.json"
        if path.is_symlink():
            raise ValueError("Request audit path cannot be a symlink")
        write_json(path, {"schema_version": 1, "requests": list(self.requests.values())})

    def _checkpoint(self):
        default = Path(os.environ.get("HF_HOME", "/scratch/gpfs/KARTHIKN/dl3533/hf_cache")) / (
            "hub/models--facebook--sam3/snapshots/"
            "3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt")
        checkpoint = Path(os.environ.get("SAM3_CHECKPOINT", str(default))).expanduser().resolve(strict=True)
        if not checkpoint.is_file():
            raise ValueError("SAM3_CHECKPOINT must be a local model file")
        return checkpoint

    def submit(self, video_path, prompts=None, point_xy=None, prompt_frame=0,
               label="object", negative_points_xy=None, threshold=0.5):
        video = self.inspector._load(video_path)
        source = Path(video["path"])
        if video["duration_seconds"] > 600:  # sam3_inference.py's limit: it loads every frame.
            raise ValueError("SAM3 runs on the whole source video (at most 600 s); "
                             "cut the span you need into a shorter clip first")
        if not isinstance(prompt_frame, int) or not 0 <= prompt_frame < video["frame_count"]:
            raise ValueError("prompt_frame must be a zero-based source frame index")
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be finite and between 0 and 1")
        if (prompts is None) == (point_xy is None):
            raise ValueError("Supply exactly one of prompts or point_xy")

        def text(value):
            if not isinstance(value, str) or not value.strip() or len(value) > 200 or value.strip().startswith("-"):
                raise ValueError("Labels/prompts must be nonempty, at most 200 characters, and not start with '-' ")
            if any(ord(c) < 32 for c in value):
                raise ValueError("Labels/prompts cannot contain control characters")
            return value.strip()

        def point(value):
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError("Each point must contain x and y")
            xy = [float(c) for c in value]
            if not all(math.isfinite(c) for c in xy) or not (0 <= xy[0] < video["width"] and 0 <= xy[1] < video["height"]):
                raise ValueError("Points must be finite encoded source-pixel coordinates inside the video")
            return xy

        negative = negative_points_xy or []
        if len(negative) > 8 or (negative and point_xy is None):
            raise ValueError("At most 8 negative points, only with point_xy")
        if prompts is not None:
            if not isinstance(prompts, list) or not 1 <= len(prompts) <= 4:
                raise ValueError("prompts must contain 1..4 concepts")
            prompts = [text(p) for p in prompts]
            if len(set(prompts)) != len(prompts):
                raise ValueError("prompts must be unique")
        request = {"source_sha256": file_sha256(source), "prompts": prompts,
                   "point_xy": point(point_xy) if point_xy is not None else None,
                   "prompt_frame": prompt_frame, "label": text(label) if point_xy is not None else None,
                   "negative_points_xy": [point(p) for p in negative], "threshold": float(threshold)}
        checkpoint = self._checkpoint()
        python = Path(os.environ.get("SAM3_PYTHON", "/scratch/gpfs/KARTHIKN/dl3533/conda/envs/sam3/bin/python"))
        if not python.is_file():
            raise ValueError("SAM3_PYTHON does not exist")
        identity = {"version": 1, "request": request, "checkpoint": str(checkpoint),
                    "checkpoint_size": checkpoint.stat().st_size,
                    "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns, "python": str(python),
                    "code": {name: file_sha256(self.tool_dir / name) for name in
                             ("sam3_inference.py", "run_sam3.sbatch", "video.py")}}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key not in self.requests:
                self.requests[key] = dict(request_id=key, video_path=source.relative_to(self.workspace).as_posix(),
                                          parameters=request, status="preparing")
            entry = self.root / key
            entry.mkdir(parents=True, exist_ok=True)
            # Coordinate identical submissions across evaluation workers. Persist the
            # submitting marker before sbatch: an interrupted submission is not retried blindly.
            with (entry / "submit.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                record_path = entry / "job.json"
                if not record_path.exists():
                    persistent_video = entry / ("input" + source.suffix.lower())
                    shutil.copy2(source, persistent_video)
                    if file_sha256(persistent_video) != request["source_sha256"]:
                        raise ValueError("Video changed while preparing the SAM3 job")
                    record = {"status": "submitting", "identity": identity, "job_id": None}
                    write_json(record_path, record)
                    args = ["sbatch", "--parsable", "--export=ALL", "--chdir", str(entry),
                            "--output", str(entry / "slurm.out"), "--error", str(entry / "slurm.err"),
                            str(self.tool_dir / "run_sam3.sbatch"), "--video", str(persistent_video),
                            "--output", str(entry / "results"), "--checkpoint", str(checkpoint),
                            "--prompt-frame", str(prompt_frame), "--threshold", str(threshold),
                            "--max-duration", "600"]
                    if prompts is not None:
                        args += ["--prompts", *prompts]
                    else:
                        args += ["--point", *map(str, request["point_xy"]), "--label", request["label"]]
                        for xy in request["negative_points_xy"]:
                            args += ["--negative-point", *map(str, xy)]
                    # Exported to the job, so spooled Slurm jobs do not depend on the workdir.
                    self._dispatch(entry, record, args, dict(SAM3_TOOL_DIR=str(self.tool_dir), SAM3_PYTHON=str(python)))
                    write_json(record_path, record)
                else:
                    self.requests[key]["reused_request"] = True
            self._audit()
        return self.status(key)

    # --- Short GPU jobs on the submitting host -------------------------------------
    # The same job script runs on a GPU here, bounded by a slot limit and time cap;
    # a timeout, missing slot or resource error falls back to the Slurm submission.
    LOCAL_FALLBACK_CODES = {124, 75, 137}  # timeout, no local GPU slot or memory, killed
    LOCAL_RESOURCE_ERROR = re.compile(r"out of memory|OutOfMemory|CUDA error|CUBLAS|cuDNN|Killed", re.I)

    @staticmethod
    def _host_has_gpu():
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            return False  # This process may use no GPU.
        try:
            listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return listed.returncode == 0 and "GPU" in listed.stdout

    def _dispatch(self, entry, record, args, extra_env):
        """Run locally when possible; otherwise (or later, on fallback) submit to Slurm."""
        limit = int(os.environ.get("VR_LOCAL_GPU_MAX_SECONDS", "0"))  # Launchers opt in.
        record["dispatch"] = dict(args=args, env=extra_env)  # Paths and settings only; no credentials.
        if limit > 0 and self._host_has_gpu():
            script = next(i for i, a in enumerate(args) if a.endswith(".sbatch"))
            command = ["flock", "--nonblock", str(entry / "local.lock"), "bash",
                       str(self.tool_dir / "run_local_gpu_job.sh"), str(entry),
                       os.environ.get("VR_LOCAL_GPU_SLOTS", "2"), str(limit), *args[script:]]
            env = {k: v for k, v in os.environ.items()
                   if not any(s in k.upper() for s in ("TOKEN", "SECRET", "API_KEY"))}
            env.update(extra_env)
            with (entry / "slurm.out").open("ab") as out, (entry / "slurm.err").open("ab") as err:
                subprocess.Popen(command, cwd=entry, env=env, stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=err, start_new_session=True)
            record.update(status="running_local", local_started=time.time(), local_limit_seconds=limit)
        else:
            self._submit_slurm_args(entry, record, args, dict(os.environ, **extra_env))

    def _submit_slurm_args(self, entry, record, args, env):
        if os.environ.get("VR_GPU_QUEUE") == "local":
            # A host without Slurm (VR_GPU_QUEUE=local, set by the launcher where there is no sbatch): the job ran or was tried locally only.
            local = record.get("local_run") or {}
            record.update(status="failed", error=(
                "No Slurm on this host (VR_GPU_QUEUE=local) and the local run did not complete"
                + (f" (exit {local.get('exit_code')})" if local.get("exit_code") is not None else
                   " (no usable local GPU)" if record.get("status") != "running_local" else "")
                + "; inspect model_inference_logs or raise VR_LOCAL_GPU_MAX_SECONDS"))
            write_json(entry / "job.json", record)
            return
        if self.queue_mode in {"dual", "triple"}:
            QueueRace(self, write_json).submit(entry, record, args, env)
        else:
            self._submit_one(entry, record, args, env)

    def _local_running(self, entry, record):
        if time.time() - record.get("local_started", 0) < 30:
            return True  # The detached launcher may not hold its lock yet.
        with (entry / "local.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    def _advance_local(self, entry, record, result_dir):
        """Called under submit.lock while a local run is recorded."""
        try:
            manifest = json.loads((result_dir / "manifest.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            manifest = {}
        # A run that caught a GPU resource error writes a failed manifest; retry it on Slurm.
        resource_failure = (manifest.get("status") == "failed"
                            and self.LOCAL_RESOURCE_ERROR.search(str(manifest.get("error", ""))))
        if manifest.get("status") in {"complete", "failed"} and not resource_failure:
            # Results are read by the normal manifest path; record the outcome for operators.
            record["status"] = "complete_local" if manifest["status"] == "complete" else "failed"
            write_json(entry / "job.json", record)
            return
        if self._local_running(entry, record):
            return
        try:
            code = int((entry / "local.exit").read_text().strip())
        except (FileNotFoundError, ValueError):
            code = None  # The launcher itself died (e.g. host reboot): use Slurm.
        errors = (entry / "slurm.err").read_text(errors="replace")[-4000:] if (entry / "slurm.err").exists() else ""
        record["local_result"] = dict(exit_code=code)
        if (resource_failure or code is None or code in self.LOCAL_FALLBACK_CODES
                or self.LOCAL_RESOURCE_ERROR.search(errors)):
            if result_dir.exists():
                # Partial local output would block the Slurm run (and could be read as its result).
                aside = entry / f"local_failed_{time.time_ns()}"
                result_dir.rename(aside)
                record["local_result"]["partial_output"] = aside.name
            record["status"] = "submitting"
            write_json(entry / "job.json", record)  # Before sbatch: never blindly retry.
            dispatch = record["dispatch"]
            self._submit_slurm_args(entry, record, dispatch["args"], dict(os.environ, **dispatch["env"]))
        else:
            record.update(status="failed", error="Local GPU run failed (exit code %s); operator logs contain details" % code)
        write_json(entry / "job.json", record)

    def _local_status(self, entry, record, result_dir):
        """Refresh a local run under the submit lock; returns the current record."""
        if record.get("status") != "running_local":
            return record
        with (entry / "submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            record = json.loads((entry / "job.json").read_text())
            if record.get("status") == "running_local":
                self._advance_local(entry, record, result_dir)
        return record

    def _submit_one(self, directory, record, args, env):
        try:
            submitted = self._command(args, env=env)
            (directory / "submission.out").write_text(submitted.stdout)
            (directory / "submission.err").write_text(submitted.stderr)
            if submitted.returncode:
                record.update(status="submission_failed", error="sbatch rejected the job; inspect operator slurm logs/configuration")
            elif not re.fullmatch(r"[0-9]+(?:;[A-Za-z0-9_-]+)?", submitted.stdout.strip()):
                record.update(status="submission_unknown", error="Unrecognized sbatch response; do not resubmit until checked")
            else:
                record.update(status="submitted", job_id=submitted.stdout.strip().split(";")[0])
        except FileNotFoundError:
            record.update(status="submission_failed", error="sbatch is not on the MCP server PATH")
        except subprocess.TimeoutExpired:
            record.update(status="submission_unknown", error="sbatch timed out; submission may have succeeded")

    def _slurm_state(self, job_id):
        try:
            result = self._command(["squeue", "--noheader", "--jobs", job_id, "--format=%T"])
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip().splitlines()[0].upper(), None
            result = self._command(["sacct", "--noheader", "--parsable2", "--jobs", job_id,
                                    "--format=JobIDRaw,State,ExitCode"])
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    fields = line.split("|")
                    if len(fields) >= 3 and fields[0] == job_id:
                        return fields[1].split()[0].rstrip("+").upper(), fields[2]
        except (OSError, subprocess.TimeoutExpired):
            pass
        return "UNKNOWN", None

    def _status(self, request_id):
        request = self.requests[request_id]
        entry = self.root / request_id
        record = json.loads((entry / "job.json").read_text())
        record = self._local_status(entry, record, entry / "results")
        if "candidates" in record:
            with (entry / "submit.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                record = json.loads((entry / "job.json").read_text())
                QueueRace(self, write_json).select(entry, record)
        response = {"request_id": request_id, "job_id": record.get("job_id"),
                    "reused_request": request.get("reused_request", False)}
        result_dir = entry / record.get("results_relative", "results")
        if "candidates" in record:
            response.update(queue_mode=record.get("queue_mode", "dual"), selected_profile=record.get("selected_profile"),
                            selection_reason=record.get("selection_reason"), queue_candidates=record["candidates"])
        manifest_path = result_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            manifest = {}
        if manifest.get("status") == "complete":
            if manifest.get("source_sha256") != request["parameters"]["source_sha256"]:
                raise ValueError("Cached SAM3 result does not match the requested video")
            relative = "sam3_results/" + request_id
            destination = self.workspace / relative
            if not destination.resolve().is_relative_to(self.workspace):
                raise ValueError("Result destination escapes workspace")
            if not request.get("results_path"):
                copy_result(result_dir, destination, Path(request["video_path"]).name)
            response.update(status="complete", results_path=relative, verification_status="unverified",
                            next_action="Completion means files are ready, not that identity is correct. "
                                        "Use sam3_tracks to select an ID, then sam3_inspect on consecutive "
                                        "frames (near the seed first for point prompts). If wrong, reject it; "
                                        "choose source inspection or a geometric retry only if it can resolve a relevant uncertainty.")
            if request["parameters"]["point_xy"] is not None:
                tracks = manifest.get("tracks", [])
                if len(tracks) == 1 and manifest.get("frame_count", 0) > 0:
                    response["inspection_request"] = {
                        "video_path": request["video_path"], "results_path": relative,
                        "track_id": tracks[0]["track_id"],
                        "frame_indices": seed_neighbors(manifest["frame_count"],
                                                         request["parameters"]["prompt_frame"]),
                    }
        elif manifest.get("status") == "failed":
            response.update(status="failed", error="SAM3 inference failed; operator logs contain details")
        elif record.get("status") == "running_local":
            response.update(status="running", execution="local_gpu",
                            next_action="Running on the login-node GPU. Continue inspecting frames, then poll sam3_status with wait_seconds=30.")
        elif not record.get("job_id"):
            response.update(status=record["status"])
            if record["status"] == "queued":
                response["next_action"] = "Waiting for comparable start estimates; candidate jobs are pending. Poll sam3_status."
            else:
                response["error"] = record.get("error", "Submission interrupted; operator must check before retrying")
        else:
            state, exit_code = self._slurm_state(record["job_id"])
            response.update(slurm_state=state, exit_code=exit_code)
            if state in TERMINAL:
                response.update(status="failed", error="Slurm job ended without a complete SAM3 result")
            else:
                response.update(status="running" if state in {"RUNNING", "COMPLETING"} else
                                "queued" if state in {"PENDING", "CONFIGURING"} else "unknown",
                                next_action="Continue inspecting frames, then poll sam3_status with wait_seconds=30. Queue time is part of the evaluation timeout.")
        request.pop("slurm_state", None)
        request.pop("exit_code", None)
        request.update(response)
        self._audit()
        return response

    def status(self, request_id, wait_seconds=0):
        if not isinstance(wait_seconds, (int, float)) or not math.isfinite(wait_seconds):
            raise ValueError("wait_seconds must be a number")
        wait_seconds = min(30, max(0, wait_seconds))  # clamp: one call waits at most 30 s
        deadline = time.monotonic() + wait_seconds
        while True:
            with self.lock:
                if request_id not in self.requests:
                    raise ValueError("Unknown request_id; submit a request in this session first")
                response = self._status(request_id)
            if response["status"] not in {"building", "queued", "running", "unknown"} or time.monotonic() >= deadline:
                return response
            time.sleep(min(2, max(0, deadline - time.monotonic())))


    def wait_for_result(self, request_id, timeout_seconds):
        """Block a tool call until completion/failure or a bounded queue+inference deadline."""
        if not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 86400:
            raise ValueError("SAM3 blocking wait must be between 0 (exclusive) and 86400 seconds")
        started = time.monotonic()
        deadline = started + timeout_seconds
        last_log = float('-inf')
        while True:
            result = self.status(request_id)
            now = time.monotonic()
            pending = result['status'] in {'queued', 'running', 'unknown'}
            if not pending or now >= deadline:
                result = dict(result, wait_seconds_elapsed=round(now-started, 2),
                              wait_timed_out=pending)
                if pending:
                    result['next_action'] = (
                        'The SAM3 wait budget expired with no completed result. The GPU job remains active. '
                        'Do not finalize as though tracking was completed. Call sam3_status to wait again, '
                        'or report the unresolved request explicitly; strict evaluation rejects an answer '
                        'while a requested job is unresolved.')
                with self.lock:
                    self.requests[request_id].update(result)
                    self._audit()
                print(f"SAM3 job {result.get('job_id')}: {result['status']}; "
                      f"waited {result['wait_seconds_elapsed']}s; wait_timed_out={pending}",
                      file=sys.stderr, flush=True)
                return result
            if now-last_log >= 60:
                job_ids = result.get('job_id') or ','.join(
                    c['job_id'] for c in result.get('queue_candidates', []) if c.get('job_id')) or 'unknown'
                print(f"Waiting for SAM3 job(s) {job_ids}: {result['status']} "
                      f"({result.get('slurm_state', 'unknown')}); elapsed {now-started:.0f}s",
                      file=sys.stderr, flush=True)
                last_log = now
            time.sleep(min(10, max(0, deadline-now)))
