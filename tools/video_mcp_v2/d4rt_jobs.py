"""D4RT Slurm requests: private cache, durable audits, and verified result staging."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import sys
import uuid

import yaml

from d4rt_results import load_result, normalize_request
from sam3_jobs import Sam3Jobs, write_json
from sam3_queue import QueueRace, TERMINAL
from sam3_stage import file_sha256
from video_evidence import artifact_path


class D4rtJobs(Sam3Jobs):
    """Reuse scheduler primitives, never SAM3's request schema or result reader."""
    model_name = "D4RT"
    slurm_script = "run_d4rt.sbatch"

    def __init__(self, workspace, inspector, cache_root=None):
        self.workspace = workspace.resolve(strict=True)
        self.inspector = inspector
        self.tool_dir = Path(__file__).resolve().parent
        self.root = Path(cache_root or os.environ.get(
            "VR_D4RT_JOB_ROOT", str(self.tool_dir / "d4rt_jobs"))).expanduser().resolve()
        self.queue_mode = os.environ.get("VR_D4RT_QUEUE_MODE",
                                        os.environ.get("VR_SAM3_QUEUE_MODE", "pli"))
        if self.queue_mode not in {"pli", "dual", "triple"}:
            raise ValueError("VR_D4RT_QUEUE_MODE must be pli, dual, or triple")
        audit = artifact_path(self.workspace, "d4rt_requests.json")
        self.requests = {r["request_id"]: r for r in json.loads(audit.read_text())["requests"]} if audit.exists() else {}
        self.lock = threading.RLock()

    def _audit(self):
        write_json(artifact_path(self.workspace, "d4rt_requests.json"),
                   dict(schema_version=1, requests=list(self.requests.values())))

    def _dependencies(self):
        repo = Path(os.environ.get("D4RT_REPO",
                    str(self.tool_dir.parents[1] / "models/Open-d4rt"))).expanduser().resolve(strict=True)
        default = repo / "checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG"
        checkpoint = Path(os.environ.get("D4RT_CHECKPOINT", str(default / "opend4rt.ckpt"))).expanduser().resolve(strict=True)
        config = Path(os.environ.get("D4RT_MODEL_CONFIG", str(checkpoint.parent / "model.yaml"))).expanduser().resolve(strict=True)
        python = Path(os.environ.get("D4RT_PYTHON",
                      "/scratch/gpfs/KARTHIKN/dl3533/conda/envs/d4rt/bin/python")).expanduser().absolute()
        if not all(p.is_file() for p in (checkpoint, config, python, repo / "infer_track_3d.py")):
            raise ValueError("D4RT repo, checkpoint, model config, and Python must exist locally")
        cfg = yaml.safe_load(config.read_text())
        capacity = int(cfg["model"]["input"]["clip_frames"])
        precision = os.environ.get("D4RT_PRECISION", "bfloat16")
        if precision not in {"float32", "bfloat16"}:
            raise ValueError("D4RT_PRECISION must be float32 or bfloat16")
        code = {str(p.relative_to(repo)): file_sha256(p)
                for p in sorted((repo / "src").rglob("*.py"))}
        code["infer_track_3d.py"] = file_sha256(repo / "infer_track_3d.py")
        identity = dict(repo=str(repo), checkpoint=str(checkpoint),
                        checkpoint_size=checkpoint.stat().st_size,
                        checkpoint_mtime_ns=checkpoint.stat().st_mtime_ns,
                        model_config=str(config), model_config_sha256=file_sha256(config),
                        python=str(python), precision=precision, capacity=capacity,
                        upstream_code=code,
                        runner_code={n: file_sha256(self.tool_dir/n) for n in (
                            "d4rt_inference.py", "d4rt_results.py", "run_d4rt.sbatch",
                            "video.py", "sam3_stage.py")})
        return identity

    def submit(self, video_path, points_xy, seed_frame, start_frame,
               frame_count=32, frame_step=1, labels=None):
        video = self.inspector._load(video_path)
        source = Path(video["path"])
        if video["duration_seconds"] > 600:
            raise ValueError("D4RT runs on the whole source video (at most 600 s); "
                             "cut the span you need into a shorter clip first")
        request = normalize_request(video, points_xy, seed_frame, start_frame,
                                    frame_count, frame_step, labels)
        request["source_sha256"] = file_sha256(source)
        dependencies = self._dependencies()
        if frame_count > dependencies["capacity"]:
            raise ValueError("Requested frame_count exceeds this checkpoint's capacity")
        identity = dict(version=1, request=request, dependencies=dependencies)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key not in self.requests:
                self.requests[key] = dict(request_id=key,
                    video_path=source.relative_to(self.workspace).as_posix(),
                    parameters=request, status="preparing")
            entry = self.root / key
            entry.mkdir(parents=True, exist_ok=True)
            with (entry / "submit.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                record_path = entry / "job.json"
                if record_path.exists():
                    self.requests[key]["reused_request"] = True
                else:
                    persistent = entry / ("input" + source.suffix.lower())
                    shutil.copy2(source, persistent)
                    if file_sha256(persistent) != request["source_sha256"]:
                        raise ValueError("Video changed during submission")
                    write_json(entry / "request.json", request)
                    record = dict(status="submitting", identity=identity, job_id=None)
                    write_json(record_path, record)
                    args = ["sbatch", "--parsable", "--export=ALL", "--chdir", str(entry),
                            "--output", str(entry/"slurm.out"), "--error", str(entry/"slurm.err"),
                            str(self.tool_dir/self.slurm_script),
                            "--video", str(persistent), "--request", str(entry/"request.json"),
                            "--output", str(entry/"results"), "--repo", dependencies["repo"],
                            "--checkpoint", dependencies["checkpoint"],
                            "--model-config", dependencies["model_config"],
                            "--precision", dependencies["precision"]]
                    self._dispatch(entry, record, args, dict(D4RT_TOOL_DIR=str(self.tool_dir),
                                                             D4RT_PYTHON=dependencies["python"]))
                    write_json(record_path, record)
            self._audit()
        return self.status(key)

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
        response = dict(request_id=request_id, job_id=record.get("job_id"),
                        reused_request=request.get("reused_request", False))
        if "candidates" in record:
            response.update(queue_mode=record.get("queue_mode", "dual"), selected_profile=record.get("selected_profile"),
                            queue_candidates=record["candidates"],
                            selection_reason=record.get("selection_reason"))
        result = entry / record.get("results_relative", "results")
        try:
            manifest = json.loads((result / "manifest.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            manifest = {}
        if manifest.get("status") == "complete":
            if manifest.get("source_sha256") != request["parameters"]["source_sha256"] or manifest.get("request") != request["parameters"]:
                raise ValueError("D4RT result does not match the exact requested input/seed/window")
            relative = "d4rt_results/" + request_id
            destination = artifact_path(self.workspace, relative)
            if not destination.exists():
                destination.parent.mkdir(exist_ok=True)
                staging = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".tmp")
                staging.mkdir()
                try:
                    for name in ("manifest.json", "tracks.npz"):
                        path = result / name
                        if path.is_symlink():
                            raise ValueError("D4RT result cannot contain symlinks")
                        shutil.copy2(path, staging / name)
                    sanitized = dict(manifest)
                    sanitized["source_video"] = request["video_path"]
                    sanitized["provenance"] = {k: v for k, v in manifest.get("provenance", {}).items()
                                               if k not in {"repo", "checkpoint", "model_config"}}
                    write_json(staging / "manifest.json", sanitized)
                    load_result(self.workspace, str(staging))
                    staging.rename(destination)
                except Exception:
                    shutil.rmtree(staging)
                    raise
            _, staged, _ = load_result(self.workspace, relative)
            if staged.get("request") != request["parameters"]:
                raise ValueError("Staged result does not match request")
            response.update(status="complete", results_path=relative, verification_status="unverified",
                next_action="Use d4rt_tracks, then d4rt_inspect on selected source frames near the seed and farther away. "
                            "Predicted geometry/visibility does not verify identity or contact.")
        elif manifest.get("status") == "failed":
            response.update(status="failed", error="D4RT inference failed; inspect operator logs")
        elif record.get("status") == "running_local":
            response.update(status="running", execution="local_gpu",
                            next_action="Running on the login-node GPU; await d4rt_status.")
        elif not record.get("job_id"):
            response.update(status=record["status"])
            if record.get("error"):
                response["error"] = record["error"]
        else:
            state, exit_code = self._slurm_state(record["job_id"])
            response.update(slurm_state=state, exit_code=exit_code)
            if state in TERMINAL:
                response.update(status="failed", error="Job ended without complete D4RT output")
            else:
                response.update(status="running" if state in {"RUNNING", "COMPLETING"} else
                                "queued" if state in {"PENDING", "CONFIGURING"} else "unknown",
                                next_action="Await d4rt_status; pending results are not evidence.")
        request.pop("slurm_state", None)
        request.pop("exit_code", None)
        request.update(response)
        self._audit()
        return response

    def wait_for_result(self, request_id, timeout_seconds):
        if not 0 < timeout_seconds <= 86400:
            raise ValueError("D4RT wait must be 1..86400 seconds")
        start = time.monotonic()
        last_log = float("-inf")
        while True:
            result = self.status(request_id)
            elapsed = time.monotonic() - start
            pending = result["status"] in {"queued", "running", "unknown"}
            if not pending or elapsed >= timeout_seconds:
                result.update(wait_seconds_elapsed=round(elapsed, 2), wait_timed_out=pending)
                if pending:
                    result["next_action"] = "Wait again with d4rt_status or report the unresolved dependency."
                with self.lock:
                    self.requests[request_id].update(result)
                    self._audit()
                return result
            if elapsed-last_log >= 60:
                print(f"D4RT {result.get('job_id')}: {result['status']}, waited {elapsed:.0f}s",
                      file=sys.stderr, flush=True)
                last_log = elapsed
            time.sleep(min(10, timeout_seconds-elapsed))
