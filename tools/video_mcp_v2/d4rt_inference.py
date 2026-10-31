"""GPU-only OpenD4RT point inference. Invoked by Slurm, never imported by MCP."""
import argparse
import colorsys
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

from d4rt_results import GEOMETRY_NOTE, normalize_request
from sam3_jobs import write_json
from sam3_stage import file_sha256
from video import VideoInspector


def decode_selected(inspector, video, indices, image_size):
    height, width = image_size
    with tempfile.TemporaryDirectory(prefix="d4rt-frames-") as tmp:
        select = "+".join("eq(n\\," + str(i) + ")" for i in indices)
        inspector._run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                        "-protocol_whitelist", "file,pipe", "-noautorotate", "-i", video["decode_path"],
                        "-map", "0:v:0", "-vf", "select=" + select, "-vsync", "0",
                        "-frames:v", str(len(indices)), "-threads", "1", str(Path(tmp)/"%03d.png")])
        files = sorted(Path(tmp).glob("*.png"))
        if len(files) != len(indices):
            raise ValueError("Decoder returned the wrong selected frame count")
        # Same OpenCV resize convention as the upstream inference helper.
        import cv2
        frames = []
        for path in files:
            with Image.open(path) as im:
                if im.size != (video["width"], video["height"]):
                    raise ValueError("Source dimensions changed")
                rgb = np.asarray(im.convert("RGB"))
            frames.append(cv2.resize(rgb, (width, height), interpolation=(
                cv2.INTER_AREA if rgb.shape[0] >= height else cv2.INTER_LINEAR)))
        return np.stack(frames)


def save_predictions(output, video, request, predictions, provenance):
    q, t = len(request["points_xy"]), len(request["frame_indices"])
    keys = {"uv_source": ("tracks_uv_norm", 2), "xyz_camera": ("tracks_xyz_local", 3),
            "xyz_reference": ("tracks_xyz_ref0", 3), "visibility": ("tracks_visibility", None),
            "visibility_logits": ("tracks_visibility_logits", None),
            "confidence_raw": ("tracks_confidence", None)}
    arrays = {}
    for name, (key, dimension) in keys.items():
        value = np.asarray(predictions[key])
        if value.shape != ((q, t, dimension) if dimension else (q, t)):
            raise ValueError("Unexpected prediction shape for " + key)
        arrays[name] = value.copy()
    arrays["uv_source"] = arrays["uv_source"] * np.asarray(
        [max(video["width"]-1, 1), max(video["height"]-1, 1)], dtype=np.float32)
    # Keep raw out-of-frame and nonfinite values; never clamp into a plausible location.
    np.savez_compressed(output / "tracks.npz", **arrays)
    tracks = []
    for i, (point, label) in enumerate(zip(request["points_xy"], request["labels"])):
        color = [round(c*255) for c in colorsys.hsv_to_rgb((i*0.61803398875) % 1, .85, 1)]
        tracks.append(dict(track_id=f"P{i+1}", label=label, seed_point_xy=point, color_rgb=color))
    manifest = dict(schema_version=1, kind="d4rt_points", status="complete",
                    source_video=Path(video["path"]).name,
                    source_sha256=request["source_sha256"],
                    width=video["width"], height=video["height"],
                    source_frame_count=video["frame_count"],
                    frame_indices=request["frame_indices"],
                    timestamps_seconds=[video["elapsed"][i] for i in request["frame_indices"]],
                    seed_frame=request["seed_frame"], reference_frame=request["frame_indices"][0],
                    frame_step=request["frame_step"], tracks=tracks,
                    request=request, provenance=provenance, geometry_note=GEOMETRY_NOTE,
                    sampling_note="Only listed source frames were inferred. Skipped frames have no prediction. "
                                  "Non-unit frame_step changes model temporal sampling; use consecutive "
                                  "source frames to inspect short events.")
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--precision", choices=["float32", "bfloat16"], default="bfloat16")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output must be empty; do not overwrite a previous run")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        source = args.video.resolve(strict=True)
        inspector = VideoInspector(source.parent, timeout=120, max_duration=600)
        video = inspector._load(source.name)
        request = json.loads(args.request.read_text())
        normalized = normalize_request(video, **{k: request[k] for k in (
            "points_xy", "seed_frame", "start_frame", "frame_count", "frame_step", "labels")})
        if normalized["frame_indices"] != request["frame_indices"]:
            raise ValueError("Request frame mapping changed")
        if file_sha256(source) != request["source_sha256"]:
            raise ValueError("Source video hash changed")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("D4RT inference requires a CUDA GPU")
        sys.path.insert(0, str(args.repo.resolve(strict=True)))
        from src.core.config import load_yaml_config
        from src.core.checkpoint import load_checkpoint
        from src.model.builder import build_model
        from infer_track_3d import _infer_tracks, _unwrap_state_dict
        cfg = load_yaml_config(args.model_config)
        clip_frames = int(cfg["model"]["input"]["clip_frames"])
        if len(request["frame_indices"]) > clip_frames:
            raise ValueError(f"Checkpoint supports at most {clip_frames} frames per request")
        # Never fetch pretrained initialization; local checkpoint supplies all weights.
        cfg["model"]["encoder"]["pretrained"]["enabled"] = False
        model = build_model(cfg["model"]).eval()
        weights = _unwrap_state_dict(load_checkpoint(args.checkpoint, map_location="cpu"))
        if not weights:
            raise ValueError("No model weights found")
        model.load_state_dict(weights, strict=True)
        del weights
        model.to("cuda")
        frames = decode_selected(inspector, video, request["frame_indices"],
                                 cfg["model"]["input"]["image_size"])
        points = np.asarray(request["points_xy"], dtype=np.float32)
        points /= np.asarray([max(video["width"]-1, 1), max(video["height"]-1, 1)], dtype=np.float32)
        seed_local = request["frame_indices"].index(request["seed_frame"])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                    enabled=args.precision == "bfloat16"):
            result = _infer_tracks(model=model, video_model_rgb=frames,
                native_aspect_ratio=video["width"]/video["height"],
                query_uv_norm=points, query_chunk_size=1024,
                query_src_indices_global=np.full(len(points), seed_local, dtype=np.int64))
        save_predictions(args.output, video, request, result,
                         dict(checkpoint=str(args.checkpoint), model_config=str(args.model_config),
                              repo=str(args.repo), torch_version=torch.__version__,
                              precision=args.precision, clip_frames=clip_frames))
    except Exception as exc:
        write_json(args.output / "manifest.json",
                   dict(schema_version=1, kind="d4rt_points", status="failed", error=str(exc)))
        raise


if __name__ == "__main__":
    main()
