"""Competing-queue selection tests with fake Slurm; never submits real jobs."""
import json
import concurrent.futures
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from sam3_jobs import Sam3Jobs
from sam3_stage import file_sha256
import test_sam3_jobs as fixtures


class DualQueueTest(unittest.TestCase):
    def setUp(self):
        fixtures.Sam3JobsTest.setUp(self)
        self.jobs.queue_mode = "dual"
        self.states = {"12345": "PENDING", "12346": "PENDING"}
        self.starts = {"12345": "2030-01-01T12:00:00", "12346": "2030-01-01T10:00:00"}
        self.reject_profile = None
        self.timeout_profile = None
        self.cancel_error = False
        self.start_during_cancel = False
        self.cancelled = []

    def slurm(self, args, **kwargs):
        self.commands.append((args, kwargs))
        if args[0] == "sbatch":
            self.submissions += 1
            job_id = str(12344+self.submissions)
            profile = ("pli_lc" if "--partition=pli-lc" in args else
                       "gpu_test" if "--qos=gpu-test" in args else "pli")
            if profile == self.timeout_profile:
                raise subprocess.TimeoutExpired("sbatch",20)
            return subprocess.CompletedProcess(args, int(profile == self.reject_profile),
                                               job_id+"\n", "rejected" if profile == self.reject_profile else "")
        if args[0] == "squeue":
            ids = args[args.index("--jobs")+1].split(",")
            if "--format=%i|%T|%S" in args:
                output = "\n".join(f"{i}|{self.states[i]}|{self.starts[i]}" for i in ids
                                   if self.states[i] in {"PENDING","RUNNING","COMPLETING"})
            else:
                output = "\n".join(self.states[i] for i in ids if self.states[i] in {"PENDING","RUNNING","COMPLETING"})
            return subprocess.CompletedProcess(args,0,output,"")
        if args[0] == "sacct":
            i=args[args.index("--jobs")+1]
            return subprocess.CompletedProcess(args,0,f"{i}|{self.states[i]}|0:0\n","")
        if args[0] == "scancel":
            self.assertEqual(args[1],"--state=PENDING")
            job_id=args[2]
            if self.start_during_cancel:
                self.states[job_id]="RUNNING"
            if self.cancel_error:
                return subprocess.CompletedProcess(args,1,"","temporary scheduler error")
            if self.states[job_id]=="PENDING":
                self.states[job_id]="CANCELLED"
                self.cancelled.append(job_id)
            return subprocess.CompletedProcess(args,0,"","")
        raise AssertionError(args)

    def submit(self):
        return self.jobs.submit("clip.mp4",point_xy=[12,34],prompt_frame=6)

    def record(self, request_id):
        return json.loads((self.cache/request_id/"job.json").read_text())

    def complete_profile(self, key, profile):
        out=self.cache/key/profile/"results"
        (out/"frames").mkdir(parents=True)
        (out/"frames/000000.json").write_text("{}")
        (out/"manifest.json").write_text(json.dumps(dict(status="complete",
            source_sha256=file_sha256(self.video),source_video="/private/clip.mp4",
            tracks=[dict(track_id="object:0")],frame_count=20)))

    def test_routes_separately_selects_earliest_and_stages_only_winner(self):
        with patch.dict(os.environ, SBATCH_PARTITION="pli", SBATCH_QOS="pli-low"):
            result=self.submit()
        for args,kwargs in self.commands:
            if args[0]=="sbatch":
                self.assertFalse(any(k.startswith("SBATCH_") for k in kwargs["env"]))
        self.assertEqual(result["selected_profile"],"gpu_test")
        self.assertEqual(result["job_id"],"12346")
        self.assertFalse(self.cancelled)  # a prediction alone cancels nothing
        commands=[args for args,_ in self.commands if args[0]=="sbatch"]
        self.assertIn("--partition=pli",commands[0])
        self.assertIn("--gres=gpu:h100:1",commands[0])
        self.assertIn("--account=karthikn",commands[1])
        self.assertIn("--gres=gpu:a100:1",commands[1])
        self.assertFalse(any(arg.startswith("--partition") for arg in commands[1]))
        script=next(Path(arg) for arg in commands[1] if arg.endswith("submit.sbatch"))
        self.assertNotIn("#SBATCH --partition",script.read_text())
        self.assertIn("#SBATCH --mem=64G",script.read_text())
        for i,profile in enumerate(["pli","gpu_test"]):
            outputs=[commands[i][j+1] for j,arg in enumerate(commands[i]) if arg=="--output"]
            self.assertEqual(Path(outputs[-1]),self.cache/result["request_id"]/profile/"results")
        self.assertNotIn("requests_remaining", result)
        self.complete_profile(result["request_id"],"gpu_test")
        done=self.jobs.status(result["request_id"])
        self.assertEqual(done["status"],"complete")
        self.assertEqual(done["inspection_request"]["frame_indices"],[4,5,6,7,8])
        self.assertTrue((self.work/done["results_path"]/"manifest.json").is_file())
        self.assertEqual(self.cancelled,["12345"])  # the winner finished: drop the pending loser
        self.submit()
        self.assertEqual(self.submissions,2)

    def test_concurrent_sessions_reuse_one_pair(self):
        work=self.root/"other-work"
        work.mkdir()
        (work/"clip.mp4").write_bytes(self.video.read_bytes())
        other=Sam3Jobs(work,fixtures.Inspector(work),self.cache)
        other.queue_mode="dual"
        with patch.object(other,"_command",side_effect=self.slurm):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(j.submit,"clip.mp4",point_xy=[12,34],prompt_frame=6)
                         for j in (self.jobs,other)]
                results=[f.result(timeout=10) for f in futures]
        self.assertEqual(results[0]["request_id"],results[1]["request_id"])
        self.assertEqual(self.submissions,2)
        self.assertFalse(self.cancelled)

    def test_missing_estimates_keep_both_until_comparable(self):
        self.starts["12345"]="N/A"
        result=self.submit()
        self.assertIsNone(result["job_id"])
        self.assertEqual(result["status"],"queued")
        self.assertFalse(self.cancelled)
        self.starts["12345"]="2030-01-01T09:00:00"
        result=self.jobs.status(result["request_id"])
        self.assertEqual(result["selected_profile"],"pli")
        self.assertFalse(self.cancelled)
        self.states["12345"]="RUNNING"
        self.jobs.status(result["request_id"])
        self.assertEqual(self.cancelled,["12346"])

    def test_predicted_winner_stuck_pending_loses_to_the_job_that_starts(self):
        # Oct 27: gpu-test won on predicted start, then sat in Priority for 3 h.
        result=self.submit()
        self.assertEqual(result["selected_profile"],"gpu_test")
        self.states["12345"]="RUNNING"
        result=self.jobs.status(result["request_id"])
        self.assertEqual((result["selected_profile"],result["job_id"]),("pli","12345"))
        self.assertEqual(self.cancelled,["12346"])

    def test_running_job_wins_over_prediction(self):
        self.states["12345"]="RUNNING"
        result=self.submit()
        self.assertEqual(result["selected_profile"],"pli")
        self.assertEqual(result["status"],"running")
        self.assertEqual(self.cancelled,["12346"])

    def test_both_running_are_isolated_and_completed_selection_stays_stable(self):
        self.states={i:"RUNNING" for i in self.states}
        result=self.submit()
        self.assertFalse(self.cancelled)
        self.complete_profile(result["request_id"],"gpu_test")
        done=self.jobs.status(result["request_id"])
        self.assertEqual(done["selected_profile"],"gpu_test")
        self.complete_profile(result["request_id"],"pli")
        again=self.jobs.status(result["request_id"])
        self.assertEqual(again["selected_profile"],"gpu_test")
        self.assertFalse(self.cancelled)

    def test_rejected_or_ambiguous_submission_uses_known_job_without_retry(self):
        self.reject_profile="gpu_test"
        result=self.submit()
        self.assertEqual(result["selected_profile"],"pli")
        self.assertFalse(self.cancelled)
        self.assertEqual(result["queue_candidates"][1]["status"],"submission_failed")
        self.jobs.submit("clip.mp4",point_xy=[12,34],prompt_frame=6)
        self.assertEqual(self.submissions,2)

    def test_timeout_is_recorded_and_not_retried(self):
        self.timeout_profile="gpu_test"
        result=self.submit()
        self.assertEqual(result["selected_profile"],"pli")
        self.assertEqual(result["queue_candidates"][1]["status"],"submission_unknown")
        self.submit()
        self.assertEqual(self.submissions,2)

    def test_cancellation_failure_is_recorded_and_retried(self):
        self.states["12346"]="RUNNING"
        self.cancel_error=True
        result=self.submit()
        loser=result["queue_candidates"][0]
        self.assertFalse(loser["cancel_requested"])
        self.assertIn("scheduler",loser["cancel_error"])
        self.cancel_error=False
        with patch("sam3_queue.time.time",return_value=loser["cancel_attempt_time"]+31):
            self.jobs.status(result["request_id"])
        self.assertEqual(self.cancelled,["12345"])

    def test_job_starting_during_cancellation_is_not_destroyed(self):
        result=self.submit()
        self.assertEqual(result["selected_profile"],"gpu_test")
        self.states["12345"]="RUNNING"
        self.start_during_cancel=True  # gpu_test starts while being cancelled
        result=self.jobs.status(result["request_id"])
        self.assertEqual(result["selected_profile"],"pli")
        self.assertFalse(self.cancelled)
        self.start_during_cancel=False
        result=self.jobs.status(result["request_id"])
        self.assertEqual(result["selected_profile"],"pli")  # both running: the selection stays stable
        self.assertFalse(self.cancelled)

    def enable_triple(self):
        self.jobs.queue_mode = "triple"
        self.states["12347"] = "PENDING"
        self.starts["12347"] = "2030-01-01T08:00:00"

    def test_full_node_wins_and_cancels_both_pending_alternatives(self):
        self.enable_triple()
        with patch.dict(os.environ, SBATCH_GRES="gpu:1", SBATCH_PARTITION="pli"):
            result = self.submit()
        self.assertEqual(result["queue_mode"], "triple")
        self.assertEqual(result["selected_profile"], "pli_lc")
        self.assertFalse(self.cancelled)
        commands = [(args, kw) for args, kw in self.commands if args[0] == "sbatch"]
        self.assertEqual(len(commands), 3)
        args, kwargs = commands[2]
        for flag in ("--account=dl3533_pli_x", "--partition=pli-lc", "--qos=pli-lc",
                     "--nodes=1", "--gres=gpu:8", "--exclusive"):
            self.assertIn(flag, args)
        self.assertFalse(any(k.startswith("SBATCH_") for k in kwargs["env"]))
        self.assertEqual(sum(a.startswith("--gres=") for a in args), 1)
        for old_args, _ in commands[:2]:
            self.assertNotIn("--exclusive", old_args)
        self.complete_profile(result["request_id"], "pli_lc")
        self.jobs.queue_mode = "dual"  # A restart retains the cached request's mode.
        done = self.submit()
        self.assertEqual(done["status"], "complete")
        self.assertEqual(done["queue_mode"], "triple")
        self.assertEqual(done["selected_profile"], "pli_lc")
        self.assertEqual(self.cancelled, ["12345", "12346"])
        self.assertEqual(self.submissions, 3)
        self.assertTrue((self.work/done["results_path"]/"manifest.json").is_file())

    def test_unknown_third_estimate_waits_until_a_candidate_runs(self):
        self.enable_triple()
        self.starts["12347"] = "N/A"
        result = self.submit()
        self.assertEqual(result["status"], "queued")
        self.assertFalse(self.cancelled)
        self.states["12346"] = "RUNNING"
        result = self.jobs.status(result["request_id"])
        self.assertEqual(result["selected_profile"], "gpu_test")
        self.assertEqual(self.cancelled, ["12345", "12347"])

    def test_full_node_running_wins_without_estimates(self):
        self.enable_triple()
        self.starts = {i: "N/A" for i in self.states}
        self.states["12347"] = "RUNNING"
        result = self.submit()
        self.assertEqual(result["selected_profile"], "pli_lc")
        self.assertEqual(result["status"], "running")
        self.assertEqual(self.cancelled, ["12345", "12346"])

    def test_rejected_full_node_falls_back_to_original_queues(self):
        self.enable_triple()
        self.reject_profile = "pli_lc"
        result = self.submit()
        self.assertEqual(result["selected_profile"], "gpu_test")
        self.assertEqual(result["queue_candidates"][2]["status"], "submission_failed")
        self.assertFalse(self.cancelled)
        self.submit()
        self.assertEqual(self.submissions, 3)

    def test_equal_start_estimates_prefer_original_profile_order(self):
        self.enable_triple()
        self.starts = {i: "2030-01-01T08:00:00" for i in self.states}
        result = self.submit()
        self.assertEqual(result["selected_profile"], "pli")
        self.assertFalse(self.cancelled)
        self.states["12345"] = "RUNNING"
        self.jobs.status(result["request_id"])
        self.assertEqual(self.cancelled, ["12346", "12347"])

    def test_legacy_complete_cache_is_reused_without_new_jobs(self):
        self.jobs.queue_mode="pli"
        original=self.submit()
        out=self.cache/original["request_id"]/"results"
        (out/"frames").mkdir(parents=True)
        (out/"manifest.json").write_text(json.dumps(dict(status="complete",source_sha256=file_sha256(self.video))))
        self.jobs.queue_mode="dual"
        result=self.submit()
        self.assertEqual(result["status"],"complete")
        self.assertEqual(self.submissions,1)


if __name__=="__main__":
    unittest.main()
