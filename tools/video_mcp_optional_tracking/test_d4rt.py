"""Real source-frame/result tests and mocked scheduler tests; no model API/GPU jobs."""
import asyncio
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from d4rt_inference import decode_selected, save_predictions
from d4rt_jobs import D4rtJobs
from d4rt_results import inspect_points, load_result, normalize_request, track_summary
from evidence_repair import check_evidence
from sam3_stage import file_sha256
from video import VideoInspector
from video_evidence import EvidenceLedger


class D4rtTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="d4rt-test-")
        self.root = Path(self.tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        for i in range(6):
            Image.new("RGB", (160,100), (30+i*25,60,120)).save(self.root/f"{i:03d}.png")
        subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-framerate", "5",
                        "-i", str(self.root/"%03d.png"), "-vf",
                        "setpts=if(lt(N\\,2)\\,N\\,2*N-1)/(5*TB)", "-vsync", "vfr",
                        "-c:v", "ffv1", "-threads", "1", str(self.work/"clip.mkv")],
                       check=True, timeout=30)
        self.inspector = VideoInspector(self.work)
        self.video = self.inspector._load("clip.mkv")
        self.request = normalize_request(self.video, [[40,30]], 2, 0, 6)
        self.request["source_sha256"] = file_sha256(self.work/"clip.mkv")
        self.cache = self.root/"cache"

    def tearDown(self):
        self.tmp.cleanup()

    def predictions(self, request):
        t = len(request["frame_indices"]); q = len(request["points_xy"])
        uv = np.zeros((q,t,2),dtype=np.float32)
        uv[:,:,0] = np.arange(t)[None,:]/159 + 40/159
        uv[:,:,1] = 30/99
        return dict(tracks_uv_norm=uv, tracks_xyz_local=np.ones((q,t,3),np.float32),
                    tracks_xyz_ref0=np.ones((q,t,3),np.float32)*2,
                    tracks_visibility=np.ones((q,t),bool),
                    tracks_visibility_logits=np.ones((q,t),np.float32),
                    tracks_confidence=np.ones((q,t),np.float32)*7)

    def result(self, request=None, path=None):
        request = request or self.request
        root = path or self.work/"results"
        root.mkdir(parents=True, exist_ok=True)
        save_predictions(root,self.video,request,self.predictions(request),{})
        return root

    def test_hash_helper_changes_invalidate_dependency_identity(self):
        repo = self.root / "repo"
        repo.mkdir()
        (repo / "src").mkdir()
        (repo / "infer_track_3d.py").write_text("# fake upstream")
        checkpoint = repo / "weights.ckpt"
        checkpoint.write_bytes(b"test weights")
        config = repo / "model.yaml"
        config.write_text("model:\n  input:\n    clip_frames: 48\n")
        with patch.dict(os.environ, dict(D4RT_REPO=str(repo),
                D4RT_CHECKPOINT=str(checkpoint), D4RT_MODEL_CONFIG=str(config),
                D4RT_PYTHON=sys.executable, D4RT_PRECISION="float32")):
            jobs = D4rtJobs(self.work, self.inspector, self.cache)
            before = jobs._dependencies()
            self.assertIn("sam3_stage.py", before["runner_code"])
            def changed_hash(path):
                return "0" * 64 if path.name == "sam3_stage.py" else file_sha256(path)
            with patch("d4rt_jobs.file_sha256", side_effect=changed_hash):
                after = jobs._dependencies()
            self.assertNotEqual(before, after)
            after["runner_code"]["sam3_stage.py"] = before["runner_code"]["sam3_stage.py"]
            self.assertEqual(before, after)

    def test_request_validation_and_source_sampling(self):
        result = normalize_request(self.video, [[159,99]], 2, 0, 3, 2)
        self.assertEqual(result["frame_indices"],[0,2,4])
        for kwargs in (dict(points_xy=[[float("nan"),3]]),dict(points_xy=[[160,3]]),
                       dict(seed_frame=1,frame_count=3,frame_step=2),
                       dict(frame_count=49),dict(frame_count=7),dict(frame_step=0),
                       dict(labels=["one","two"]),dict(frame_count=True)):
            args=dict(points_xy=[[40,30]],seed_frame=2,start_frame=0,frame_count=6)
            args.update(kwargs)
            with self.assertRaises(ValueError): normalize_request(self.video,**args)

    def test_decode_exact_nonuniform_source_frames(self):
        frames = decode_selected(self.inspector,self.video,[0,2,4],[100,160])
        self.assertEqual(frames.shape,(3,100,160,3))
        np.testing.assert_allclose(frames[:,20,20,0],[30,80,130],atol=1)
        self.assertAlmostEqual(self.video["elapsed"][2],.6)

    def test_pixel_mapping_geometry_and_evidence(self):
        self.result()
        metadata,jpeg=inspect_points(self.inspector,"clip.mkv","results",["P1"],[1,2,3],
                                     roi=[20,10,80,60],zoom=3)
        self.assertEqual([r["seconds"] for r in metadata["frames"]],[.2,.6,1.])
        np.testing.assert_allclose(metadata["frames"][0]["points"][0]["point_xy"],[41,30],atol=1e-5)
        self.assertEqual(metadata["frames"][0]["points"][0]["confidence_raw"],7)
        self.assertEqual(metadata["reference_frame"],0)
        with Image.open(io.BytesIO(jpeg)) as im:
            self.assertEqual(im.size,(360,546))
        ledger=EvidenceLedger(self.inspector)
        registered=ledger.register("clip.mkv","d4rt_inspect",metadata,jpeg)
        record=ledger.record("clip.mkv",action="record",start_frame=1,end_frame=3,
                             observation="Small region inspected in source frames",
                             inspection_ids=[registered["inspection_id"]],assessment="supported")
        entry_id=record["entries"][0]["entry_id"]
        ledger.record("clip.mkv",action="review",conclusion="Source observation",
                      answer="observed",evidence_ids=[entry_id],
                      answer_support=dict(kind="observation",derivation="The source frames show this region.",unresolved_entry_ids=[]))
        self.assertEqual(check_evidence(self.work,self.request["source_sha256"],"ANSWER: observed")["status"],"accepted")
        audit=json.loads((self.work/"video_evidence.json").read_text())
        self.assertEqual(audit["inspections"][registered["inspection_id"]]["track_ids"],["P1"])

    def test_no_interpolation_visibility_and_nonfinite(self):
        request=normalize_request(self.video,[[40,30]],2,0,3,2)
        request["source_sha256"]=self.request["source_sha256"]
        root=self.result(request)
        with self.assertRaisesRegex(ValueError,"not inferred"):
            inspect_points(self.inspector,"clip.mkv","results",["P1"],[1])
        arrays=self.predictions(request)
        arrays["tracks_uv_norm"][0,0]=[float("nan"),float("inf")]
        arrays["tracks_visibility"][0,0]=False
        save_predictions(root,self.video,request,arrays,{})
        metadata,_=inspect_points(self.inspector,"clip.mkv","results",["P1"],[0],
                                   roi=[0,0,160,100])
        p=metadata["frames"][0]["points"][0]
        self.assertEqual(p["point_xy"],[None,None])
        self.assertFalse(p["predicted_visible"]);self.assertFalse(p["in_source_frame"])
        json.dumps(metadata,allow_nan=False)

    def test_result_source_timestamp_and_path_validation(self):
        root=self.result()
        manifest=json.loads((root/"manifest.json").read_text())
        manifest["timestamps_seconds"][2]+=1
        (root/"manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,"timestamps"):
            inspect_points(self.inspector,"clip.mkv","results",["P1"],[2])
        manifest["source_sha256"]="wrong"
        (root/"manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,"hash"):
            inspect_points(self.inspector,"clip.mkv","results",["P1"],[2])
        (self.work/"escape").symlink_to(self.root)
        with self.assertRaises(ValueError): load_result(self.work,"escape/results")
        with self.assertRaises(ValueError): load_result(self.work,"../results")

    def make_jobs(self, status="complete", mode="pli"):
        testcase=self
        class FakeJobs(D4rtJobs):
            commands=[]
            def _dependencies(self):
                return dict(capacity=48,repo="/fake/repo",checkpoint="/fake/weights",
                            model_config="/fake/model.yaml",python=sys.executable,precision="float32")
            def _command(self,args,**kwargs):
                self.commands.append(args)
                if args[0]=="sbatch":
                    request=json.loads(Path(args[args.index("--request")+1]).read_text())
                    output=Path(args[max(i for i,a in enumerate(args) if a=="--output")+1])
                    if status=="complete":
                        testcase.result(request,output)
                    elif status=="failed":
                        output.mkdir(parents=True,exist_ok=True)
                        (output/"manifest.json").write_text(json.dumps(dict(status="failed")))
                    return subprocess.CompletedProcess(args,0,str(12344+sum(c[0]=="sbatch" for c in self.commands))+"\n","")
                return subprocess.CompletedProcess(args,0,"","")
            def _slurm_state(self,job_id):
                return "PENDING",None
        with patch.dict(os.environ,{"VR_D4RT_QUEUE_MODE":mode}):
            return FakeJobs(self.work,self.inspector,self.cache)

    def test_submission_staging_cache_restore_and_dual_queue(self):
        jobs=self.make_jobs(mode="dual")
        response=jobs.submit("clip.mkv",[[40,30]],2,0,6)
        self.assertEqual(response["status"],"complete")
        self.assertEqual(response["queue_mode"],"dual")
        self.assertEqual(sum(c[0]=="sbatch" for c in jobs.commands),2)
        self.assertTrue(any("--gres=gpu:a100:1" in c for c in jobs.commands))
        self.assertTrue(all("run_sam3.sbatch" not in str(c) for c in jobs.commands))
        self.assertEqual(track_summary(self.work,response["results_path"])["tracks"][0]["track_id"],"P1")
        count=len(jobs.commands)
        restored=self.make_jobs()
        self.assertEqual(restored.status(response["request_id"])["status"],"complete")
        self.assertFalse(any(c[0]=="sbatch" for c in restored.commands))
        again=jobs.submit("clip.mkv",[[40,30]],2,0,6)
        self.assertTrue(again["reused_request"])
        self.assertEqual(sum(c[0]=="sbatch" for c in jobs.commands),2)
        (self.work/"sam3_requests.json").exists() and self.fail("D4RT polluted SAM3 audit")

    def test_triple_queue_full_node_submission_and_cached_results(self):
        jobs = self.make_jobs(mode="triple")
        response = jobs.submit("clip.mkv", [[40,30]], 2, 0, 6)
        self.assertEqual(response["status"], "complete")
        self.assertEqual(response["queue_mode"], "triple")
        submissions = [c for c in jobs.commands if c[0] == "sbatch"]
        self.assertEqual(len(submissions), 3)
        full_node = next(c for c in submissions if "--partition=pli-lc" in c)
        for flag in ("--account=dl3533_pli_x", "--qos=pli-lc", "--nodes=1",
                     "--gres=gpu:8", "--exclusive"):
            self.assertIn(flag, full_node)
        script = next(Path(a) for a in full_node if a.endswith("submit.sbatch"))
        self.assertIn("d4rt_inference.py", script.read_text())
        self.assertNotIn("#SBATCH --gres", script.read_text())
        # Only the full-node result remains available after a server restart.
        for candidate in response["queue_candidates"][:2]:
            (self.cache/response["request_id"]/candidate["results_relative"]/"manifest.json").unlink()
        restored = self.make_jobs()
        done = restored.status(response["request_id"])
        self.assertEqual(done["selected_profile"], "pli_lc")
        self.assertEqual(done["queue_mode"], "triple")
        self.assertEqual(done["status"], "complete")
        self.assertFalse(any(c[0] == "sbatch" for c in restored.commands))

    def test_pending_jobs_block_evidence_and_timeout_is_explicit(self):
        jobs=self.make_jobs(status="pending")
        response=jobs.submit("clip.mkv",[[40,30]],2,0,6)
        self.assertEqual(response["status"],"queued")
        self.assertNotIn("results_path",response)
        result=check_evidence(self.work,self.request["source_sha256"],"ANSWER: anything")
        self.assertTrue(any("d4rt_status" in issue for issue in result["hard_errors"]))
        self.assertEqual(result["d4rt_attempts"]["count"],1)
        with patch("d4rt_jobs.time.monotonic",side_effect=[0,0,2,2]):
            result=jobs.wait_for_result(response["request_id"],1)
        self.assertTrue(result["wait_timed_out"])
        with self.assertRaises(ValueError): jobs.status("not-a-request")

    def test_failed_and_mismatched_results_not_staged(self):
        jobs=self.make_jobs(status="failed")
        response=jobs.submit("clip.mkv",[[40,30]],2,0,6)
        self.assertEqual(response["status"],"failed")
        self.assertNotIn("results_path",response)
        path=self.cache/response["request_id"]/"results"
        request=dict(self.request,source_sha256="wrong")
        self.result(request,path)
        with self.assertRaisesRegex(ValueError,"exact requested"):
            jobs.status(response["request_id"])

    def test_stdio_discovery_inspection_and_evidence(self):
        self.result()
        async def run():
            params=StdioServerParameters(command=sys.executable,
                args=[str(Path(__file__).with_name("server.py")),"--workspace",str(self.work)],
                env=dict(os.environ,VR_D4RT_WAIT_SECONDS="0",VR_SAM3_WAIT_SECONDS="0"))
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    init=await session.initialize()
                    self.assertIn("d4rt_submit",init.instructions)
                    tools=await session.list_tools()
                    names={t.name for t in tools.tools}
                    self.assertEqual(len(names),14)
                    self.assertIn('video_codec_motion',names)
                    self.assertTrue({"sam3_submit","video_motion_candidates","d4rt_submit",
                                     "d4rt_status","d4rt_tracks","d4rt_inspect"}.issubset(names))
                    result=await session.call_tool("d4rt_inspect",dict(
                        video_path="clip.mkv",results_path="results",track_ids=["P1"],frame_indices=[1,2,3]))
                    self.assertFalse(result.isError,str(result))
                    self.assertTrue(any(c.type=="image" for c in result.content))
                    metadata=json.loads(result.content[0].text)
                    self.assertIn("inspection_id",metadata)
                    unknown=await session.call_tool("d4rt_status",dict(request_id="foreign"))
                    self.assertTrue(unknown.isError)
        asyncio.run(run())

    def test_evaluator_preserves_d4rt_artifacts_before_workspace_cleanup(self):
        import ast
        from contextlib import redirect_stdout
        import re
        import shutil
        import threading
        import time
        import uuid
        from evidence_repair import ANSWER_LINE
        evaluation = Path(__file__).resolve().parents[2]/"scripts/evaluation/inference/agent_evaluation.py"
        fn = next(n for n in ast.parse(evaluation.read_text()).body
                  if isinstance(n,ast.FunctionDef) and n.name=="evaluate")
        traces=self.root/"trace";traces.mkdir()
        temporary=self.root/"temporary";temporary.mkdir()
        output=io.StringIO()
        request_id="a"*64
        def run(prompt,workdir,trace_path,video_name):
            path=Path(workdir)/"d4rt_results"/request_id
            self.result(path=path)
            (Path(workdir)/"d4rt_requests.json").write_text(json.dumps(dict(requests=[
                dict(request_id=request_id,status="complete",results_path="d4rt_results/"+request_id)])))
            return [],"ANSWER: observed",dict(evidence_gate=dict(status="accepted"))
        question=dict(video_path="clip.mkv",video_id="clip",video_source="test",source_task="test",
                      question="What moves?",answer_type="text",answer="reference")
        ns=dict(os=os,time=time,uuid=uuid,shutil=shutil,json=json,Path=Path,re=re,
                AGENT="deepseek",MODEL="test",VIDEO_TOOLS=True,SAM3_WAIT_SECONDS=0,WASB_INPUTS=None,
                DATASET=str(self.work),TMP_DIR=str(temporary),TRACE_DIR=str(traces),SAM3_INDEX=None,
                trace_stem=lambda _:"case",build_prompt=lambda *args:"question",
                add_video_tools_prompt=lambda p:p,add_staged_results_prompt=lambda p,s:p,
                run_deepseek=run,render_trace=lambda e,h:h,ANSWER_LINE=ANSWER_LINE,
                INDEX={"key":0},key=lambda _:"key",write_lock=threading.RLock(),
                out_file=output,counter={"n":0},pending=[question])
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(evaluation),"exec"),ns)
        with redirect_stdout(io.StringIO()):
            ns["evaluate"](question)
        row=json.loads(output.getvalue())
        self.assertEqual(row["prediction"],"observed",row.get("error"))
        self.assertEqual(row["d4rt_requests"][0]["request_id"],request_id)
        self.assertTrue((traces/"case/d4rt_requests.json").is_file())
        manifest=json.loads((traces/"case/d4rt_results"/request_id/"manifest.json").read_text())
        self.assertEqual(manifest["frame_indices"],list(range(6)))
        self.assertTrue((traces/"case/d4rt_results"/request_id/"tracks.npz").is_file())
        self.assertEqual(list(temporary.iterdir()),[])


if __name__=="__main__":
    unittest.main()
