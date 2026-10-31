"""Run SAM3 video tracking offline; consume the saved results through MCP later."""

import argparse
import colorsys
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from video import VideoInspector


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def color_for_id(object_id, prompt_index=0):
    """Stable within/across frames; labels distinguish IDs when colors are similar."""
    rgb = colorsys.hsv_to_rgb((int(object_id) * 0.61803398875 + prompt_index * 0.41421356237) % 1, 0.8, 1)
    return tuple(round(255 * channel) for channel in rgb)


def save_frame(output_dir, source_frame, frame_index, seconds, outputs, prompts=None):
    ids = np.asarray(outputs["out_obj_ids"], dtype=np.int64)
    masks = np.asarray(outputs["out_binary_masks"], dtype=bool)
    boxes = np.asarray(outputs["out_boxes_xywh"], dtype=np.float32)
    scores = np.asarray(outputs["out_probs"], dtype=np.float32)
    prompt_indices = np.asarray(outputs.get("out_prompt_indices", np.zeros(len(ids))), dtype=np.int64)
    if (prompt_indices.shape != ids.shape or np.any(prompt_indices < 0)
            or (prompts is not None and np.any(prompt_indices >= len(prompts)))):
        raise ValueError("SAM3 returned inconsistent prompt indices")
    with Image.open(source_frame) as image:
        pixels = np.array(image.convert("RGB"))
    height, width = pixels.shape[:2]
    if (ids.ndim != 1 or len(set(zip(prompt_indices.tolist(), ids.tolist()))) != len(ids) or np.any(ids < 0)
            or masks.shape != (len(ids), height, width)
            or boxes.shape != (len(ids), 4) or scores.shape != (len(ids),)
            or not np.isfinite(boxes).all() or not np.isfinite(scores).all()):
        raise ValueError("SAM3 returned inconsistent masks, IDs, boxes, or scores")
    objects = []
    for position in np.lexsort((ids, prompt_indices)):
        object_id = int(ids[position])
        mask = masks[position]
        prompt_index = int(prompt_indices[position])
        color = color_for_id(object_id, prompt_index)
        pixels[mask] = np.rint(0.55 * pixels[mask] + 0.45 * np.array(color)).astype(np.uint8)
        objects.append({
            "object_id": object_id, "color_rgb": list(color),
            "score": float(scores[position]),
            "box_xywh_normalized": boxes[position].tolist(),
            "mask_area_pixels": int(mask.sum()),
        })
        if prompts is not None:
            objects[-1].update(prompt_index=prompt_index, prompt=prompts[prompt_index],
                               track_id=f"{prompts[prompt_index]}:{object_id}")
    overlay = Image.fromarray(pixels)
    draw = ImageDraw.Draw(overlay)
    for item in objects:
        x, y, _, _ = item["box_xywh_normalized"]
        label = item.get("track_id", f"ID {item['object_id']}")
        label_width = draw.textbbox((0, 0), label)[2]
        x = max(0, min(round(x * width), max(0, width - label_width)))
        y = max(0, min(round(y * height), max(0, height - 16)))
        draw.rectangle(draw.textbbox((x, y), label), fill="black")
        draw.text((x, y), label, fill=tuple(item["color_rgb"]))
    name = f"{frame_index:06d}"
    overlay.save(output_dir / "overlays" / f"{name}.jpg", quality=95)
    categories = {} if prompts is None else {
        "prompt_indices": prompt_indices,
        "track_ids": np.asarray([f"{prompts[int(pi)]}:{int(oi)}" for pi, oi in zip(prompt_indices, ids)], dtype=str),
    }
    np.savez_compressed(output_dir / "masks" / f"{name}.npz", **categories, object_ids=ids,
                        masks=masks, boxes_xywh_normalized=boxes, scores=scores)
    record = {"frame_index": frame_index, "seconds": seconds, "objects": objects}
    write_json(output_dir / "frames" / f"{name}.json", record)
    return record


def propagate(predictor, frame_dir, output_dir, video, prompt, prompt_frame, threshold, *, raw_only=False, seed=None):
    """Stream frames to disk and always close the session, including on failure."""
    session = predictor.handle_request({"type": "start_session", "resource_path": str(frame_dir),
                                       "offload_video_to_cpu": True})["session_id"]
    seen, object_ids = set(), set()
    try:
        request = {"type": "add_prompt", "session_id": session,
                   "frame_index": prompt_frame, "output_prob_thresh": threshold}
        if seed is None:
            request["text"] = prompt
        else:
            points = [seed["point_xy"], *seed["negative_points_xy"]]
            request.update(obj_id=0, points=[[x/video["width"], y/video["height"]] for x, y in points],
                           point_labels=[1] + [0] * (len(points)-1), rel_coordinates=True)
        predictor.handle_request(request)
        for response in predictor.handle_stream_request({
            "type": "propagate_in_video", "session_id": session,
            "start_frame_index": prompt_frame,
            "propagation_direction": "forward" if prompt_frame == 0 else "both",
            "output_prob_thresh": threshold, "evict_cached_frame_outputs": True,
            "force_tracker_propagation": seed is not None,
        }):
            index = int(response["frame_index"])
            if not 0 <= index < video["frame_count"]:
                raise ValueError(f"Unexpected SAM3 frame index: {index}")
            outputs = response["outputs"]
            if raw_only:
                np.savez_compressed(output_dir / f"{index:06d}.npz", **{
                    key: np.asarray(outputs[key]) for key in
                    ("out_obj_ids", "out_binary_masks", "out_boxes_xywh", "out_probs")
                })
            else:
                save_frame(output_dir, frame_dir / f"{index:06d}.jpg", index,
                           video["elapsed"][index], outputs)
            seen.add(index)
            object_ids.update(int(i) for i in outputs["out_obj_ids"])
            print(f"[{prompt}] Saved frame {index}: {len(outputs['out_obj_ids'])} objects", flush=True)
        if seen != set(range(video["frame_count"])):
            raise ValueError(f"Incomplete propagation: received {len(seen)}/{video['frame_count']} frames")
    finally:
        predictor.handle_request({"type": "close_session", "session_id": session})
    return sorted(object_ids)


def track_prompts(predictor, frame_dir, output_dir, video, prompts, prompt_frame, threshold, seed=None):
    """Reuse one predictor across isolated sessions, then merge one frame at a time."""
    tracks = []
    # Intermediate masks are temporary; only the combined artifacts are retained.
    with tempfile.TemporaryDirectory(prefix="sam3-passes-", dir=frame_dir.parent) as tmp:
        pass_dirs = []
        for prompt_index, prompt in enumerate(prompts):
            directory = Path(tmp) / str(prompt_index)
            directory.mkdir()
            pass_dirs.append(directory)
            ids = propagate(predictor, frame_dir, directory, video, prompt,
                            prompt_frame, threshold, raw_only=True, seed=seed)
            tracks.extend({"prompt_index": prompt_index, "prompt": prompt,
                           "object_id": i, "track_id": f"{prompt}:{i}"} for i in ids)
        for index in range(video["frame_count"]):
            batches = []
            for prompt_index, directory in enumerate(pass_dirs):
                with np.load(directory / f"{index:06d}.npz", allow_pickle=False) as data:
                    batch = {key: data[key] for key in data.files}
                batch["out_prompt_indices"] = np.full(len(batch["out_obj_ids"]), prompt_index, dtype=np.int64)
                batches.append(batch)
            merged = {key: np.concatenate([batch[key] for batch in batches], axis=0)
                      for key in batches[0]}
            save_frame(output_dir, frame_dir / f"{index:06d}.jpg", index,
                       video["elapsed"][index], merged, prompts=prompts)
    return tracks



def resolve_seed(args, video, source_sha256):
    """Validate geometric prompts in original pixels before loading the model."""
    if args.point is None and args.motion_report is None:
        return None
    seed = {"frame_index": args.prompt_frame or 0, "point_xy": args.point,
            "negative_points_xy": args.negative_point, "origin": "manual"}
    if args.motion_report is not None:
        report = json.loads(args.motion_report.read_text())
        if report.get("kind") != "motion_candidates" or report.get("schema_version") != 1:
            raise ValueError("Expected a version 1 motion_candidates report")
        if (report.get("source_sha256") != source_sha256
                or report.get("width") != video["width"] or report.get("height") != video["height"]):
            raise ValueError("Motion report belongs to a different video")
        matches = [c for c in report["candidates"] if c["candidate_id"] == args.candidate_id]
        if len(matches) != 1:
            raise ValueError("candidate-id must select exactly one motion candidate")
        candidate = matches[0]
        proposal = candidate["seed"]
        if not any(o["frame_index"] == proposal["frame_index"] and o["point_xy"] == proposal["point_xy"]
                   for o in candidate["observations"]):
            raise ValueError("Motion seed must correspond to an observed candidate point")
        seed.update(frame_index=proposal["frame_index"], point_xy=proposal["point_xy"],
                    origin="motion_candidate", candidate_id=args.candidate_id)
    if not isinstance(seed["frame_index"], int) or not 0 <= seed["frame_index"] < video["frame_count"]:
        raise ValueError("Seed frame lies outside the source video")
    for point in [seed["point_xy"], *seed["negative_points_xy"]]:
        if (len(point) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in point)
                or not 0 <= point[0] < video["width"] or not 0 <= point[1] < video["height"]):
            raise ValueError("Seed points must lie inside the source image in pixel coordinates")
    return seed


def run(args):
    video_path = args.video.expanduser().resolve(strict=True)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    if not checkpoint.is_file():
        raise ValueError("checkpoint must be a local SAM3 checkpoint file")
    inspector = VideoInspector(video_path.parent, timeout=120, max_duration=args.max_duration)
    video = inspector._load(video_path.name)
    with video_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    seed = resolve_seed(args, video, digest)
    args.prompt_frame = seed["frame_index"] if seed else (args.prompt_frame or 0)
    if not 0 <= args.prompt_frame < video["frame_count"]:
        raise ValueError("prompt-frame is outside the video")
    # Keep torch/SAM3 out of the lightweight MCP server and CPU artifact tests.
    import torch
    from sam3.model_builder import build_sam3_video_predictor

    if not torch.cuda.is_available():
        raise RuntimeError("SAM3 inference requires a CUDA GPU; run this script in a Slurm GPU job")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("masks", "frames", "overlays"):
        (output / folder).mkdir()
    manifest = {
        "schema_version": 2, "status": "running", "model": "sam3",
        "source_video": str(video_path), "source_sha256": digest,
        "checkpoint": str(checkpoint), "prompts": args.prompts,
        "prompt": args.prompts[0] if len(args.prompts) == 1 else None,
        "prompt_frame": args.prompt_frame, "score_threshold": args.threshold,
        "prompt_mode": "point" if seed else "text", "seed": seed,
        "score_note": "SAM3 scores are stored detection/initialization scores, not per-frame identity probabilities.",
        "width": video["width"], "height": video["height"],
        "frame_count": video["frame_count"], "timestamps_seconds": video["elapsed"],
        "coordinate_system": video["coordinate_system"],
        "identity_note": "Labels describe the query or user-selected seed, not verified object classes. "
                         "Track IDs combine prompt and SAM3 object ID and are scoped to this run. "
                         "Different prompts may detect the same physical object; categories are not deduplicated. "
                         "Occlusion or re-entry "
                         "can split or switch identities. Tracks do not establish contacts or events.",
    }
    write_json(output / "manifest.json", manifest)
    predictor = None
    try:
        # Decode exactly once without FPS resampling or autorotation. Numbered JPEGs
        # give SAM3 and the overlays the same frame order, including for VFR clips.
        with tempfile.TemporaryDirectory(prefix="sam3-frames-", dir=args.temp_dir) as tmp:
            frames = Path(tmp)
            subprocess.run([
                "ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                "-noautorotate", "-i", video.get("decode_path", str(video_path)), "-map", "0:v:0",
                "-vsync", "0", "-q:v", "2", "-threads", "1", "-start_number", "0",
                str(frames / "%06d.jpg"),
            ], check=True, timeout=600)
            if len(list(frames.glob("*.jpg"))) != video["frame_count"]:
                raise ValueError("FFmpeg frame count disagrees with the source timeline")
            predictor = build_sam3_video_predictor(checkpoint_path=str(checkpoint),
                                                   gpus_to_use=[0])
            with torch.inference_mode():
                manifest["tracks"] = track_prompts(predictor, frames, output, video,
                                                   args.prompts, args.prompt_frame, args.threshold, seed=seed)
        predictor.shutdown()
        predictor = None
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "manifest.json", manifest)
        if predictor is not None:
            predictor.shutdown()
    print(f"Completed SAM3 tracking: {output}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", help="One short concept (backward-compatible shorthand)")
    prompt_group.add_argument("--prompts", nargs="+", help='Concept list, e.g. --prompts "person" "volleyball"')
    prompt_group.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"), help="Positive seed in original source pixels")
    prompt_group.add_argument("--motion-report", type=Path, help="Saved motion candidates JSON; requires --candidate-id")
    parser.add_argument("--candidate-id", type=int)
    parser.add_argument("--label", default="object", help="Display label for a geometric seed, not a text query")
    parser.add_argument("--negative-point", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    parser.add_argument("--output", type=Path, required=True, help="New output directory (never overwritten)")
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get("SAM3_CHECKPOINT"))
    parser.add_argument("--prompt-frame", type=int, default=None, help="Zero-based source frame")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-duration", type=float, default=600)
    parser.add_argument("--temp-dir", type=Path, default=os.environ.get("SLURM_TMPDIR"))
    args = parser.parse_args(argv)
    geometric = args.point is not None or args.motion_report is not None
    args.prompts = [args.label.strip()] if geometric else [
        p.strip() for p in (args.prompts if args.prompts is not None else [args.prompt])]
    if (args.motion_report is None) != (args.candidate_id is None):
        parser.error("--motion-report and --candidate-id must be provided together")
    if args.motion_report is not None and args.prompt_frame is not None:
        parser.error("motion reports already specify the seed frame; omit --prompt-frame")
    if args.negative_point and not geometric:
        parser.error("--negative-point requires a geometric seed")
    if args.checkpoint is None:
        parser.error("provide --checkpoint or set SAM3_CHECKPOINT")
    if any(not p for p in args.prompts) or not 0 <= args.threshold <= 1 or not 0 < args.max_duration <= 600:
        parser.error("prompt must be nonempty, threshold 0..1, and max-duration >0 and <=600")
    if len(set(args.prompts)) != len(args.prompts):
        parser.error("prompts must be unique")
    return args


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
