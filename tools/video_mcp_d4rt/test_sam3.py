"""CPU artifact and session tests; run in the SAM3 environment (needs numpy)."""

import importlib.util
import json
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from sam3_results import track_frames

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np
    from sam3_inference import color_for_id, propagate, save_frame, track_prompts, parse_args, resolve_seed


@unittest.skipUnless(HAS_NUMPY, "Run these CPU tests with the sam3 environment's numpy")
class Sam3ArtifactsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.frames = self.root / "source"
        self.frames.mkdir()
        self.output = self.root / "tracks"
        self.output.mkdir()
        for folder in ("frames", "masks", "overlays"):
            (self.output / folder).mkdir()
        for index in range(3):
            Image.new("RGB", (100, 80), "black").save(self.frames / f"{index:06d}.jpg")
        masks = np.zeros((2, 80, 100), dtype=bool)
        masks[0, 20:40, 20:40] = True
        masks[1, 50:70, 60:80] = True
        self.outputs = {"out_obj_ids": np.array([19, 4]), "out_binary_masks": masks,
                        "out_boxes_xywh": np.array([[.2, .25, .2, .25], [.6, .625, .2, .25]]),
                        "out_probs": np.array([.9, .8])}
        self.video = {"frame_count": 3, "elapsed": [0, .2, .7]}

    def predictor(self, indices, fail=False):
        outputs = self.outputs

        class FakePredictor:
            def __init__(self):
                self.requests = []

            def handle_request(self, request):
                self.requests.append(request)
                if request["type"] == "start_session":
                    return {"session_id": "test"}
                return {}

            def handle_stream_request(self, request):
                self.requests.append(request)
                for index in indices:
                    yield {"frame_index": index, "outputs": outputs}
                if fail:
                    raise RuntimeError("inference failed")

        return FakePredictor()

    def test_masks_remain_aligned_with_ids_and_colors_after_reordering(self):
        first = save_frame(self.output, self.frames / "000000.jpg", 0, 0, self.outputs)
        reversed_outputs = {key: value[::-1] for key, value in self.outputs.items()}
        second = save_frame(self.output, self.frames / "000001.jpg", 1, .2, reversed_outputs)
        self.assertEqual(first["objects"], second["objects"])
        self.assertEqual(first["objects"][0]["color_rgb"], list(color_for_id(4)))
        self.assertEqual([obj["mask_area_pixels"] for obj in first["objects"]], [400, 400])
        with np.load(self.output / "masks/000001.npz", allow_pickle=False) as data:
            self.assertEqual(data["object_ids"].tolist(), [4, 19])
            self.assertTrue(data["masks"][0, 60, 70])
            self.assertFalse(data["masks"][0, 30, 30])
        with Image.open(self.output / "overlays/000000.jpg") as a, Image.open(self.output / "overlays/000001.jpg") as b:
            np.testing.assert_array_equal(np.array(a), np.array(b))

    def test_bidirectional_propagation_and_exact_timestamps(self):
        predictor = self.predictor([1, 2, 1, 0])
        ids = propagate(predictor, self.frames, self.output, self.video, "person", 1, .5)
        self.assertEqual(ids, [4, 19])
        self.assertEqual(predictor.requests[2]["propagation_direction"], "both")
        self.assertEqual(predictor.requests[-1]["type"], "close_session")
        record = json.loads((self.output / "frames/000002.json").read_text())
        self.assertEqual(record["seconds"], .7)

    def test_cleanup_on_failure_and_incomplete_propagation(self):
        for predictor, expected in [(self.predictor([0], fail=True), RuntimeError),
                                    (self.predictor([0]), ValueError)]:
            with self.assertRaises(expected):
                propagate(predictor, self.frames, self.output, self.video, "person", 0, .5)
            self.assertEqual(predictor.requests[-1]["type"], "close_session")

    def test_empty_detection_and_invalid_mask_dimensions(self):
        empty = {"out_obj_ids": np.zeros(0), "out_binary_masks": np.zeros((0, 80, 100)),
                 "out_boxes_xywh": np.zeros((0, 4)), "out_probs": np.zeros(0)}
        record = save_frame(self.output, self.frames / "000000.jpg", 0, 0, empty)
        self.assertEqual(record["objects"], [])
        empty["out_binary_masks"] = np.zeros((0, 40, 50))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            save_frame(self.output, self.frames / "000000.jpg", 0, 0, empty)

    def test_point_prompt_is_normalized_and_forces_instance_tracking(self):
        args = parse_args(["--video", "clip.mp4", "--output", "new", "--checkpoint", "sam3.pt",
                           "--point", "25", "40", "--prompt-frame", "1", "--label", "ball",
                           "--negative-point", "75", "20"])
        video = dict(self.video, width=100, height=80)
        seed = resolve_seed(args, video, "test")
        predictor = self.predictor([1, 2, 1, 0])
        propagate(predictor, self.frames, self.output, video, "ball", 1, .5, seed=seed)
        request = predictor.requests[1]
        self.assertNotIn("text", request)
        self.assertEqual(request["points"], [[.25, .5], [.75, .25]])
        self.assertEqual(request["point_labels"], [1, 0])
        self.assertEqual(request["obj_id"], 0)
        self.assertTrue(predictor.requests[2]["force_tracker_propagation"])
        self.assertEqual(predictor.requests[2]["propagation_direction"], "both")
        args.point = [float("nan"), 40]
        with self.assertRaisesRegex(ValueError, "pixel coordinates"):
            resolve_seed(args, video, "test")

    def test_motion_report_seed_matches_source_and_observation(self):
        report = {"kind": "motion_candidates", "schema_version": 1,
                  "source_sha256": "test", "width": 100, "height": 80,
                  "candidates": [{"candidate_id": 2, "seed": {"frame_index": 1, "point_xy": [25,40]},
                                  "observations": [{"frame_index": 1, "point_xy": [25,40]}]}]}
        path = self.root/"motion.json"
        path.write_text(json.dumps(report))
        args = parse_args(["--video", "clip.mp4", "--output", "new", "--checkpoint", "sam3.pt",
                           "--motion-report", str(path), "--candidate-id", "2", "--label", "ball"])
        video = dict(self.video, width=100, height=80)
        self.assertEqual(resolve_seed(args, video, "test")["point_xy"], [25,40])
        with self.assertRaisesRegex(ValueError, "different video"):
            resolve_seed(args, video, "wrong hash")
        args.candidate_id = 99
        with self.assertRaisesRegex(ValueError, "exactly one"):
            resolve_seed(args, video, "test")
        args.candidate_id = 2
        report["candidates"][0]["seed"]["point_xy"] = [30,40]
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "observed"):
            resolve_seed(args, video, "test")

    def test_prompt_list_and_legacy_cli(self):
        base = ["--video", "clip.mp4", "--output", "new", "--checkpoint", "sam3.pt"]
        self.assertEqual(parse_args(base + ["--prompt", "person"]).prompts, ["person"])
        self.assertEqual(parse_args(base + ["--prompts", " person ", "volleyball"]).prompts,
                         ["person", "volleyball"])
        for options in (["--prompts", "person", " person "], ["--prompts", " "],
                        ["--prompt", "person", "--prompts", "volleyball"], ["--prompts"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(base + options)

    def test_multi_prompt_ids_masks_and_reader(self):
        # Identical native IDs across categories must survive as distinct tracks.
        predictor = self.predictor([0, 1, 2])
        tracks = track_prompts(predictor, self.frames, self.output, self.video,
                               ["person", "volleyball"], 0, .5)
        self.assertEqual([t["track_id"] for t in tracks],
                         ["person:4", "person:19", "volleyball:4", "volleyball:19"])
        self.assertEqual([r["type"] for r in predictor.requests],
                         ["start_session", "add_prompt", "propagate_in_video", "close_session"] * 2)
        self.assertEqual([r["text"] for r in predictor.requests if r["type"] == "add_prompt"],
                         ["person", "volleyball"])
        record = json.loads((self.output / "frames/000002.json").read_text())
        self.assertEqual(record["seconds"], .7)
        objects = {obj["track_id"]: obj for obj in record["objects"]}
        self.assertEqual(set(objects), {t["track_id"] for t in tracks})
        self.assertNotEqual(objects["person:4"]["color_rgb"], objects["volleyball:4"]["color_rgb"])
        with np.load(self.output / "masks/000002.npz", allow_pickle=False) as data:
            self.assertEqual(data["track_ids"].tolist(),
                             ["person:19", "person:4", "volleyball:19", "volleyball:4"])
            self.assertEqual(data["object_ids"].tolist(), [19, 4, 19, 4])
            self.assertEqual(data["prompt_indices"].tolist(), [0, 0, 1, 1])
            self.assertTrue(data["masks"][0, 30, 30])
            self.assertTrue(data["masks"][3, 60, 70])
        manifest = {"schema_version": 2, "status": "complete", "frame_count": 3,
                    "source_sha256": "test", "prompts": ["person", "volleyball"],
                    "width": 100, "height": 80, "coordinate_system": "encoded pixels",
                    "identity_note": "run-scoped hypotheses"}
        (self.output / "manifest.json").write_text(json.dumps(manifest))
        metadata, _ = track_frames(self.root, "tracks", [2])
        self.assertEqual(metadata["prompts"], ["person", "volleyball"])
        self.assertEqual(metadata["frames"][0]["objects"], record["objects"])
        self.assertFalse(list(self.root.glob("sam3-passes-*")))

    def test_empty_category_and_second_pass_failure(self):
        predictor = self.predictor([0, 1, 2])
        original = predictor.handle_stream_request
        call_count = 0

        def second_empty(request):
            nonlocal call_count
            call_count += 1
            for result in original(request):
                if call_count == 2:
                    result["outputs"] = {key: value[:0] for key, value in self.outputs.items()}
                yield result

        predictor.handle_stream_request = second_empty
        tracks = track_prompts(predictor, self.frames, self.output, self.video,
                               ["person", "volleyball"], 0, .5)
        self.assertEqual([t["track_id"] for t in tracks], ["person:4", "person:19"])
        with np.load(self.output / "masks/000000.npz", allow_pickle=False) as data:
            self.assertEqual(data["masks"].shape, (2, 80, 100))

        predictor = self.predictor([0, 1, 2])
        original = predictor.handle_stream_request
        call_count = 0

        def second_fails(request):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("second prompt failed")
            yield from original(request)

        predictor.handle_stream_request = second_fails
        with self.assertRaisesRegex(RuntimeError, "second prompt failed"):
            track_prompts(predictor, self.frames, self.output, self.video,
                          ["person", "volleyball"], 0, .5)
        self.assertEqual(predictor.requests[-1]["type"], "close_session")
        self.assertFalse(list(self.root.glob("sam3-passes-*")))

    def test_reader_requires_complete_runs_and_confines_artifacts(self):
        propagate(self.predictor([0, 1, 2]), self.frames, self.output, self.video, "person", 0, .5)
        manifest = {"schema_version": 1, "status": "complete", "frame_count": 3,
                    "source_sha256": "test", "prompt": "person", "width": 100, "height": 80,
                    "coordinate_system": "encoded pixels", "identity_note": "run-scoped hypotheses"}
        path = self.output / "manifest.json"
        path.write_text(json.dumps(manifest))
        metadata, jpeg = track_frames(self.root, "tracks", [2, 0, 2])
        self.assertEqual([f["seconds"] for f in metadata["frames"]], [0, .7])
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        with self.assertRaises(ValueError):
            track_frames(self.root, "tracks", [3])
        with tempfile.TemporaryDirectory() as outside:
            Image.new("RGB", (100, 80)).save(Path(outside) / "escape.jpg")
            overlay = self.output / "overlays/000000.jpg"
            overlay.unlink()
            overlay.symlink_to(Path(outside) / "escape.jpg")
            with self.assertRaisesRegex(ValueError, "workspace"):
                track_frames(self.root, "tracks", [0])
        manifest["status"] = "failed"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "complete"):
            track_frames(self.root, "tracks", [1])


if __name__ == "__main__":
    unittest.main()
