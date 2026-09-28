"""Motion proposals on known trajectories, camera pans, and real FFmpeg/MCP IO."""

import asyncio
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from motion import analyze_frames, motion_candidates, associate
from video import VideoInspector
from motion_review import MotionReports
from server import create_server
from sam3_jobs import Sam3Jobs


class MotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.background = np.random.default_rng(6).integers(0, 70, (240, 480, 3), dtype=np.uint8)
        cls.frames = []
        for i in range(16):
            frame = cv2.warpAffine(cls.background, np.array([[1., 0., 2*i], [0., 1., 0.]]), (480, 240))
            cv2.circle(frame, (100+10*i, 90), 4, (255, 255, 255), -1)
            cls.frames.append(frame)
            Image.fromarray(frame).save(cls.root / f"{i:03d}.png")
        subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-framerate", "25",
                        "-i", str(cls.root / "%03d.png"), "-vf",
                        "setpts=if(lt(N\\,6)\\,N\\,2*N-6)/(25*TB)", "-vsync", "vfr",
                        "-c:v", "ffv1", "-threads", "1", str(cls.root/"clip.mkv")], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_known_motion_under_camera_pan(self):
        tracks, aligned, skipped = analyze_frames(self.frames, [i/25 for i in range(16)])
        self.assertTrue(all(aligned))
        self.assertFalse(skipped)
        self.assertTrue(tracks)
        best = tracks[0][1]
        self.assertGreaterEqual(len(best), 12)
        for observation in best:
            expected = np.array([100+10*observation["index"], 90])
            self.assertLess(np.linalg.norm(np.array(observation["xy"])-expected), 3)

    def test_static_camera_pan_and_flash_do_not_create_tracks(self):
        pan = [cv2.warpAffine(self.background, np.array([[1., 0., 2*i], [0., 1., 0.]]), (480,240))
               for i in range(8)]
        self.assertFalse(analyze_frames(pan, list(range(8)))[0])
        flash = [np.full((100, 100, 3), 255 if i == 3 else 0, np.uint8) for i in range(7)]
        tracks, _, skipped = analyze_frames(flash, list(range(7)))
        self.assertFalse(tracks)
        self.assertIn(3, skipped)

    def test_missing_observation_does_not_allow_a_large_identity_jump(self):
        def point(x, y):
            return {"xy": [x, y], "area": 25, "strength": 100, "box": [x-2,y-2,x+3,y+3]}
        detections = [[point(10,30)], [point(20,30)], [point(30,30)], [], [point(90,60)]]
        transforms = [np.array([[1.,0.,0.], [0.,1.,0.]])] * 4
        tracks = associate(detections, transforms, [i/25 for i in range(5)], 35)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([o["index"] for o in tracks[0]], [0,1,2])
        self.assertFalse(associate(detections, transforms, list(range(5)), 35, barriers=[1]))

    def test_source_coordinates_vfr_and_bounds(self):
        inspector = VideoInspector(self.root)
        metadata, images = motion_candidates(inspector, "clip.mkv", 2, 12, [21, 11, 461, 221])
        self.assertEqual(metadata["frame_indices"], list(range(2,14)))
        self.assertTrue(metadata["candidates"])
        seed = metadata["candidates"][0]["seed"]
        self.assertLess(abs(seed["point_xy"][0] - (100+10*seed["frame_index"])), 3)
        self.assertLess(abs(seed["point_xy"][1]-90), 3)
        source = inspector._load("clip.mkv")
        for obs in metadata["candidates"][0]["observations"]:
            self.assertEqual(obs["seconds"], source["elapsed"][obs["frame_index"]])
        self.assertTrue(all(image.startswith(b"\xff\xd8") for image in images))
        for kw in ({"frame_count": 100}, {"start_frame": 12, "frame_count": 10},
                   {"roi": [0,0,900,900]}, {"max_step": float("nan")}):
            with self.assertRaises(ValueError):
                motion_candidates(inspector, "clip.mkv", **kw)
        with tempfile.TemporaryDirectory() as outside:
            Path(outside, "outside.mp4").touch()
            link = self.root/"escape.mp4"
            link.symlink_to(Path(outside)/"outside.mp4")
            with self.assertRaisesRegex(ValueError, "workspace"):
                motion_candidates(inspector, str(link), frame_count=8)

    def test_candidate_review_exact_seed_pixels_and_provenance(self):
        inspector = VideoInspector(self.root)
        report, _ = motion_candidates(inspector, 'clip.mkv', frame_count=16)
        reports = MotionReports(inspector)
        report_id = reports.register(report)
        candidate = report['candidates'][0]
        cid = candidate['candidate_id']
        with self.assertRaisesRegex(ValueError, 'inspect'):
            reports.resolve_seed('clip.mkv', report_id, cid)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            reports.inspect(report_id, 10000)
        metadata, jpeg = reports.inspect(report_id,cid)
        self.assertEqual(metadata['verification_status'], 'unverified')
        self.assertEqual(metadata['seed'], candidate['seed'])
        frames = metadata['frames']
        self.assertEqual([f['frame_index'] for f in frames], list(range(frames[0]['frame_index'],frames[0]['frame_index']+5)))
        seeded = next(f for f in frames if f['is_seed'])
        self.assertEqual(seeded['point_xy'],candidate['seed']['point_xy'])
        self.assertEqual(len({tuple(f['roi']) for f in frames}),1)
        with Image.open(io.BytesIO(jpeg)) as image:
            # The original white moving object remains visible in the CLEAN panel.
            box = seeded['clean_sheet_box']
            scale = seeded['rendered_scale_xy']
            x = round(box[0]+(100+10*seeded['frame_index']-seeded['roi'][0])*scale[0])
            y = round(box[1]+(90-seeded['roi'][1])*scale[1])
            self.assertGreater(min(image.getpixel((x,y))),180)
        self.assertEqual(reports.resolve_seed('clip.mkv',report_id,cid),candidate['seed'])
        reports.submitted(report_id,cid,'job-request')
        audit = json.loads((self.root/'motion_requests.json').read_text())
        self.assertEqual(audit['reports'][report_id]['source_video'],'clip.mkv')
        self.assertEqual([e['action'] for e in audit['events']],['inspection_returned','sam3_submitted'])
        self.assertEqual(audit['events'][-1]['request_id'],'job-request')
        # Replacing the report hash simulates a stale report against changed video.
        reports.reports[report_id]['source_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'match'):
            reports.resolve_seed('clip.mkv',report_id,cid)

    def test_mcp_candidate_submit_requires_review_and_resolves_source_coordinates(self):
        async def check():
            server = create_server(self.root)
            content = await server.call_tool('video_motion_candidates',dict(video_path='clip.mkv',frame_count=16))
            report = json.loads(content[0].text)
            candidate = report['candidates'][0]
            args = dict(video_path='clip.mkv',motion_report_id=report['motion_report_id'],
                        candidate_id=candidate['candidate_id'],label='moving object')
            with patch.object(Sam3Jobs, 'submit', return_value=dict(request_id='fake',status='queued')) as submit:
                with self.assertRaisesRegex(Exception,'inspect'):
                    await server.call_tool('sam3_submit',args)
                submit.assert_not_called()
                await server.call_tool('video_motion_inspect',dict(motion_report_id=args['motion_report_id'],candidate_id=args['candidate_id']))
                with self.assertRaisesRegex(Exception,'omit other seed'):
                    await server.call_tool('sam3_submit',dict(args,point_xy=[1,2]))
                content = await server.call_tool('sam3_submit',args)
                submit.assert_called_once_with('clip.mkv',None,candidate['seed']['point_xy'],
                                               candidate['seed']['frame_index'],'moving object',None,0.5)
                returned = json.loads(content[0].text)
                self.assertEqual(returned['seed_origin']['candidate_id'],candidate['candidate_id'])
                self.assertEqual(returned['seed_origin']['kind'],'agent_selected_motion_candidate')
        asyncio.run(check())

    def test_mcp_motion_returns_images_and_candidate_seed(self):
        async def check():
            params = StdioServerParameters(command=sys.executable, args=[
                str(Path(__file__).with_name("server.py")), "--workspace", str(self.root)])
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool("video_motion_candidates", {
                        "video_path": "clip.mkv", "frame_count": 16})
                    self.assertFalse(result.isError)
                    self.assertEqual([c.type for c in result.content], ["text", "image", "image"])
                    metadata = json.loads(result.content[0].text)
                    self.assertTrue(metadata["candidates"])
                    self.assertIn("seed", metadata["candidates"][0])
                    reviewed = await session.call_tool("video_motion_inspect", {
                        "motion_report_id":metadata["motion_report_id"],
                        "candidate_id":metadata["candidates"][0]["candidate_id"]})
                    self.assertFalse(reviewed.isError,reviewed)
                    self.assertEqual([c.type for c in reviewed.content],["text","image"])
                    self.assertEqual(json.loads(reviewed.content[0].text)["seed"], metadata["candidates"][0]["seed"])
                    for content in result.content[1:]:
                        with Image.open(io.BytesIO(base64.b64decode(content.data))) as image:
                            self.assertGreater(image.width, 480)
        asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
