"""Real FFmpeg and MCP transport checks; no model API or GPU required."""

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

from video import VideoInspector


class VideoToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="test-video-mcp-")
        cls.root = Path(cls.tmp.name)
        cls.workspace = cls.root / "work"
        cls.workspace.mkdir()
        for i, color in enumerate(["red", "green", "blue", "yellow"]):
            Image.new("RGB", (160, 100), color).save(cls.root / f"{i:03d}.png")
        # Unequal timestamps (0, .2, .6, 1.0), to catch index/FPS assumptions.
        subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-framerate", "5",
                        "-i", str(cls.root / "%03d.png"), "-vf",
                        "setpts=if(lt(N\\,2)\\,N\\,2*N-1)/(5*TB)",
                        "-vsync", "vfr", "-c:v", "ffv1", "-threads", "1",
                        str(cls.workspace / "clip.mkv")], check=True, timeout=30)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.video = VideoInspector(self.workspace)

    def test_exact_frames_crop_and_timestamps(self):
        info = self.video.info("clip.mkv")
        self.assertEqual(info["frame_count"], 4)
        metadata, data = self.video.frames("clip.mkv", frame_indices=[3, 1, 1], roi=[10, 20, 90, 70])
        self.assertEqual([f["frame_index"] for f in metadata["frames"]], [1, 3])
        self.assertEqual([f["seconds"] for f in metadata["frames"]], [0.2, 1.0])
        with Image.open(io.BytesIO(data)) as sheet:
            self.assertEqual(sheet.size, (160, 74))
            green = sheet.getpixel((40, 45))
            yellow = sheet.getpixel((120, 45))
            self.assertGreater(green[1], green[0] + 80)
            self.assertGreater(yellow[0], 220)
            self.assertGreater(yellow[1], 220)
            self.assertLess(yellow[2], 30)

    def test_interval_uses_source_timestamps(self):
        metadata, _ = self.video.frames("clip.mkv", start_seconds=0.5, end_seconds=1.0, count=3)
        self.assertEqual([f["seconds"] for f in metadata["frames"]], [0.6, 1.0])
        with self.assertRaisesRegex(ValueError, "No source frame"):
            self.video.frames("clip.mkv", start_seconds=0.3, end_seconds=0.4)

    def test_invalid_crop_and_frame(self):
        with self.assertRaisesRegex(ValueError, "roi"):
            self.video.frames("clip.mkv", roi=[])
        with self.assertRaisesRegex(ValueError, "roi"):
            self.video.frames("clip.mkv", roi=[0, 0, 170, 100])
        with self.assertRaisesRegex(ValueError, "frame indices"):
            self.video.frames("clip.mkv", frame_indices=[4])

    def test_workspace_escape_and_annotations(self):
        outside = self.root / "outside.mp4"
        outside.touch()
        (self.workspace / "escape.mp4").symlink_to(outside)
        for path in ("../outside.mp4", "escape.mp4"):
            with self.assertRaisesRegex(ValueError, "workspace"):
                self.video.info(path)
        (self.workspace / "answers.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "video file"):
            self.video.info("answers.json")

    def test_stdio_job_submission_status_and_track_readback(self):
        # A fake sbatch writes a tiny completed output; no real Slurm/GPU use.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "bin"
            binary.mkdir()
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"fake checkpoint")
            script = binary / "sbatch"
            script.write_text("#!" + sys.executable + "\n" + """
import hashlib, json, sys
from pathlib import Path
from PIL import Image
args = sys.argv[1:]
source = Path(args[args.index('--video')+1])
output = Path(args[max(i for i,a in enumerate(args) if a == '--output')+1])
(output/'frames').mkdir(parents=True)
(output/'overlays').mkdir()
manifest = dict(schema_version=2, status='complete', frame_count=1,
    source_video=str(source), checkpoint='/private/model.pt',
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    prompts=['chosen target'], prompt='chosen target', width=160, height=100,
    coordinate_system='encoded pixels', identity_note='run scoped')
(output/'manifest.json').write_text(json.dumps(manifest))
(output/'frames/000000.json').write_text(json.dumps(dict(frame_index=0, seconds=0., objects=[])))
Image.new('RGB',(160,100),'blue').save(output/'overlays/000000.jpg')
print('98765')
""")
            script.chmod(0o755)
            async def check():
                params = StdioServerParameters(command=sys.executable, args=[
                    str(Path(__file__).with_name("server.py")), "--workspace", str(self.workspace)],
                    env=dict(os.environ, PATH=str(binary)+os.pathsep+os.environ['PATH'],
                             SAM3_CHECKPOINT=str(checkpoint), SAM3_PYTHON=sys.executable,
                             VR_SAM3_JOB_ROOT=str(root/'cache')))
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        initialized = await session.initialize()
                        self.assertIn('sam3_submit', initialized.instructions)
                        result = await session.call_tool('sam3_submit', {
                            'video_path': 'clip.mkv', 'prompts': ['chosen target']})
                        self.assertFalse(result.isError, result)
                        submitted = json.loads(result.content[0].text)
                        self.assertEqual(submitted['status'], 'complete')
                        status = await session.call_tool('sam3_status', {'request_id': submitted['request_id']})
                        self.assertFalse(status.isError)
                        tracks = await session.call_tool('sam3_tracks', {'results_path': submitted['results_path']})
                        self.assertFalse(tracks.isError)
                        self.assertEqual([c.type for c in tracks.content], ['text', 'image'])
                        metadata = json.loads((self.workspace / submitted['results_path'] / 'manifest.json').read_text())
                        self.assertEqual(metadata['source_video'], 'clip.mkv')
                        self.assertNotIn('checkpoint', metadata)
                        unknown = await session.call_tool('sam3_status', {'request_id': 'not-mine'})
                        self.assertTrue(unknown.isError)
            asyncio.run(check())

    def test_stdio_discovery_and_image_result(self):
        async def check():
            params = StdioServerParameters(command=sys.executable, args=[
                str(Path(__file__).with_name("server.py")), "--workspace", str(self.workspace)])
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    self.assertEqual({t.name for t in tools.tools}, {"video_info", "video_frames", "video_codec_motion", "sam3_tracks", "video_motion_candidates", "sam3_submit", "sam3_status", "sam3_inspect", "video_motion_inspect", "video_evidence_record", "d4rt_submit", "d4rt_status", "d4rt_tracks", "d4rt_inspect"})
                    info = await session.call_tool("video_info", {"video_path": "clip.mkv"})
                    self.assertFalse(info.isError)
                    result = await session.call_tool("video_frames", {
                        "video_path": "clip.mkv", "frame_indices": [1, 2]})
                    self.assertFalse(result.isError)
                    self.assertEqual([c.type for c in result.content], ["text", "image"])
                    metadata = json.loads(result.content[0].text)
                    self.assertEqual([f["seconds"] for f in metadata["frames"]], [0.2, 0.6])
                    self.assertIn('inspection_id', metadata)
                    recorded = await session.call_tool('video_evidence_record', dict(
                        video_path='clip.mkv', action='record', start_frame=1, end_frame=2,
                        observation='The image changes between these frames.',
                        inspection_ids=[metadata['inspection_id']], assessment='supported'))
                    self.assertFalse(recorded.isError, recorded)
                    entry = json.loads(recorded.content[0].text)
                    self.assertEqual(entry['entries'][0]['start_seconds'], .2)
                    reviewed = await session.call_tool('video_evidence_record', dict(
                        video_path='clip.mkv', action='review', conclusion='A visible change occurs.',
                        evidence_ids=[entry['entry_id']], decision_entry_ids=[],
                        conclusion_update='The same source comparison still supports a visible change.',
                        answer_support=dict(kind='observation', derivation='The cited frames show the change.', unresolved_entry_ids=[]), claim_reviews=[dict(
                            entry_id=entry['entry_id'], alternative='An overlay could create an apparent change.',
                            check='Compare the clean source images.', inspection_ids=[metadata['inspection_id']],
                            finding='The source images differ without an overlay.')]))
                    self.assertFalse(reviewed.isError, reviewed)
                    review_data = json.loads(reviewed.content[0].text)
                    self.assertTrue(review_data['review_matches_current_entries'])
                    self.assertEqual(review_data['latest_review']['decision_entry_ids'], [])
                    self.assertEqual(review_data['latest_review']['answer_support']['kind'], 'observation')
                    self.assertIn('same source', review_data['latest_review']['conclusion_update'])
                    self.assertIn(entry['entry_id'], review_data['latest_review']['evidence_snapshot'])
                    self.assertEqual(review_data['latest_review']['claim_reviews'][0]['entry_id'], entry['entry_id'])
                    invalid = await session.call_tool('video_evidence_record', dict(
                        video_path='clip.mkv', action='record', start_frame=1, end_frame=2,
                        observation='Uninspected assertion.', inspection_ids=['invented'], assessment='supported'))
                    self.assertTrue(invalid.isError)
                    with Image.open(io.BytesIO(base64.b64decode(result.content[1].data))) as image:
                        self.assertEqual(image.size, (320, 124))
                    tracks = self.workspace / "tracks"
                    tracks.mkdir()
                    (tracks / "frames").mkdir()
                    (tracks / "overlays").mkdir()
                    manifest = {"schema_version": 2, "status": "complete", "frame_count": 1,
                                "prompts": ["person", "volleyball"],
                                "source_sha256": "test", "prompt": "person", "width": 160,
                                "height": 100, "coordinate_system": "encoded pixels",
                                "identity_note": "run-scoped hypotheses"}
                    (tracks / "manifest.json").write_text(json.dumps(manifest))
                    (tracks / "frames/000000.json").write_text(json.dumps({
                        "frame_index": 0, "seconds": 0.0, "objects": [{"object_id": 7, "track_id": "person:7", "prompt": "person"},
                                                                             {"object_id": 7, "track_id": "volleyball:7", "prompt": "volleyball"}]}))
                    Image.new("RGB", (160, 100), "red").save(tracks / "overlays/000000.jpg")
                    tracked = await session.call_tool("sam3_tracks", {"results_path": "tracks"})
                    self.assertFalse(tracked.isError)
                    self.assertEqual([c.type for c in tracked.content], ["text", "image"])
                    self.assertEqual(json.loads(tracked.content[0].text)["frames"][0]["objects"][0]["object_id"], 7)
                    track_metadata = json.loads(tracked.content[0].text)
                    self.assertEqual(track_metadata["prompts"], ["person", "volleyball"])
                    self.assertEqual([o["track_id"] for o in track_metadata["frames"][0]["objects"]],
                                     ["person:7", "volleyball:7"])
                    with Image.open(io.BytesIO(base64.b64decode(tracked.content[1].data))) as image:
                        self.assertEqual(image.size, (160, 124))
                    manifest["status"] = "running"
                    (tracks / "manifest.json").write_text(json.dumps(manifest))
                    incomplete = await session.call_tool("sam3_tracks", {"results_path": "tracks"})
                    self.assertTrue(incomplete.isError)
                    bad = await session.call_tool("video_frames", {
                        "video_path": "clip.mkv", "frame_indices": [100]})
                    self.assertTrue(bad.isError)
        asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
