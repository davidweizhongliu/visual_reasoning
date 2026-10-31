"""Competing Slurm submissions with isolated outputs and durable selection."""
from datetime import datetime, timezone
import json
import os
import re
import subprocess
import sys
import time

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
            "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED"}


class QueueRace:
    def __init__(self, jobs, save):
        self.jobs, self.save = jobs, save

    def submit(self, entry, record, args, env):
        original = self.jobs.tool_dir / getattr(self.jobs, "slurm_script", "run_sam3.sbatch")
        script = entry / "submit.sbatch"
        # A private copy retains resource limits but removes inherited routing.
        # Keep the source script unchanged to preserve completed cache identities.
        script.write_text("".join(line for line in original.read_text().splitlines(keepends=True)
                                 if not re.match(r"^#SBATCH\s+--(?:account|partition|qos|gres)(?:=|\s)", line)))
        index = args.index(str(original))
        profiles = {
            "pli": ["--account=pli_x", "--partition=pli", "--qos=pli-low", "--gres=gpu:h100:1"],
            "gpu_test": ["--account=karthikn", "--qos=gpu-test", "--gres=gpu:a100:1"],
        }
        if self.jobs.queue_mode == "triple":
            # pli-lc requires an exclusive full node, matching test_pli_lc.slurm.
            profiles["pli_lc"] = ["--account=dl3533_pli_x", "--partition=pli-lc",
                                  "--qos=pli-lc", "--nodes=1", "--gres=gpu:8", "--exclusive"]
        record.update(queue_mode=self.jobs.queue_mode, candidates=[], selected_profile=None)
        for profile, options in profiles.items():
            directory = entry / profile
            directory.mkdir()
            candidate = dict(profile=profile, status="submitting", job_id=None,
                             results_relative=f"{profile}/results")
            record["candidates"].append(candidate)
            self.save(entry / "job.json", record)  # Before sbatch: never blindly retry.
            mapping = {str(entry / "slurm.out"): str(directory / "slurm.out"),
                       str(entry / "slurm.err"): str(directory / "slurm.err"),
                       str(entry / "results"): str(directory / "results")}
            command = ["sbatch", *options, *args[1:index], str(script), *args[index+1:]]
            command = [mapping.get(arg, arg) for arg in command]
            clean_env = {k: v for k, v in env.items() if not k.startswith("SBATCH_")}
            self.jobs._submit_one(directory, candidate, command, clean_env)
            self.save(entry / "job.json", record)
        record["status"] = "selecting"

    def snapshot(self, candidates):
        ids = [c["job_id"] for c in candidates if c.get("job_id")]
        snapshots = {}
        if ids:
            try:
                result = self.jobs._command(["squeue", "--noheader", "--jobs", ",".join(ids),
                                             "--format=%i|%T|%S"],
                                            env=dict(os.environ, SLURM_TIME_FORMAT="standard", TZ="UTC"))
                if result.returncode == 0:
                    for line in result.stdout.splitlines():
                        parts = [p.strip() for p in line.split("|")]
                        if len(parts) == 3 and parts[0] in ids:
                            snapshots[parts[0]] = (parts[1], parts[2])
            except (OSError, subprocess.TimeoutExpired):
                pass
        return snapshots

    def select(self, entry, record):
        # Called under the shared submit.lock, including after process restarts.
        candidates = record["candidates"]
        snapshots = self.snapshot(candidates)
        completed = []
        for candidate in candidates:
            job_id = candidate.get("job_id")
            if not job_id:
                continue
            state, start = snapshots.get(job_id, (None, None))
            if state is None:
                state, _ = self.jobs._slurm_state(job_id)
            candidate.update(slurm_state=state, expected_start_utc=start)
            try:
                manifest = json.loads((entry / candidate["results_relative"] / "manifest.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                manifest = {}
            if manifest.get("status") == "complete":
                if manifest.get("source_sha256") == record["identity"]["request"]["source_sha256"]:
                    completed.append(candidate)
                else:
                    candidate.update(slurm_state="FAILED", error="Result source hash mismatch")
            elif manifest.get("status") == "failed":
                candidate["slurm_state"] = "FAILED"
            if state == "CANCELLED" and candidate.get("cancel_requested"):
                candidate["cancel_confirmed"] = True

        active = [c for c in candidates if c.get("job_id") and c.get("slurm_state") not in TERMINAL]
        running = [c for c in active if c.get("slurm_state") in {"RUNNING", "COMPLETING"}]
        selected = next((c for c in active if c["profile"] == record.get("selected_profile")), None)
        reason = record.get("selection_reason")
        if completed:
            selected = next((c for c in completed if c["profile"] == record.get("selected_profile")), completed[0])
            reason = "completed result available"
        elif running:
            selected = selected if selected in running else running[0]
            reason = "job already running"
        elif selected is None and len(active) == 1:
            selected, reason = active[0], "only one viable submitted job"
        elif selected is None and len(active) >= 2 and all(c["slurm_state"] == "PENDING" for c in active):
            def predicted(candidate):
                try:
                    return datetime.fromisoformat(candidate["expected_start_utc"]).replace(tzinfo=timezone.utc).timestamp()
                except (TypeError, ValueError):
                    return None
            times = [predicted(c) for c in active]
            if all(t is not None for t in times):
                winner = min(range(len(active)), key=lambda i: times[i])
                selected = active[winner]
                reason = ("earlier predicted start" if times.count(times[winner]) == 1
                          else "equal predicted starts; prefer profile order")

        if selected is not None:
            changed = record.get("selected_profile") != selected["profile"]
            record.update(selected_profile=selected["profile"], selection_reason=reason,
                          job_id=selected["job_id"], status="submitted",
                          results_relative=selected["results_relative"])
            self.save(entry / "job.json", record)
            if changed:
                print(f"{getattr(self.jobs, 'model_name', 'SAM3')} selected {selected['profile']} job {selected['job_id']}: {reason}",
                      file=sys.stderr, flush=True)
            # A predicted start is only an estimate (a gpu-test job once sat in Priority for 3 h
            # after winning on prediction): keep every competitor pending until one really starts.
            started = reason == "completed result available" or selected.get("slurm_state") in {"RUNNING", "COMPLETING"}
            for candidate in candidates:
                if not started or candidate is selected or candidate.get("slurm_state") != "PENDING":
                    continue
                if time.time() - candidate.get("cancel_attempt_time", 0) < 30:
                    continue
                candidate["cancel_attempt_time"] = time.time()
                self.save(entry / "job.json", record)
                try:
                    result = self.jobs._command(["scancel", "--state=PENDING", candidate["job_id"]])
                    candidate["cancel_requested"] = result.returncode == 0
                    candidate["cancel_error"] = None if result.returncode == 0 else result.stderr.strip()[-500:]
                except (OSError, subprocess.TimeoutExpired) as exc:
                    candidate["cancel_error"] = str(exc)
                print(f"{getattr(self.jobs, 'model_name', 'SAM3')} duplicate job {candidate['job_id']}: pending cancellation "
                      f"requested={candidate.get('cancel_requested', False)}", file=sys.stderr, flush=True)
        elif active:
            record.update(job_id=None, selected_profile=None, status="queued",
                          selection_reason="waiting for all start estimates or a running job")
            record.pop("results_relative", None)
        else:
            uncertain = any(c["status"] in {"submitting", "submission_unknown"} for c in candidates)
            record.update(job_id=None, selected_profile=None,
                          status="submission_unknown" if uncertain else "failed",
                          error="No usable competing job; inspect per-profile submission and Slurm logs")
            record.pop("results_relative", None)
        self.save(entry / "job.json", record)
