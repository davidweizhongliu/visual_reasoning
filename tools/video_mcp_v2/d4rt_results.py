"""Bounded D4RT requests and source-frame visualizations; no GPU imports."""
import io
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from sam3_stage import file_sha256
from video_evidence import artifact_path

GEOMETRY_NOTE = (
    "Predicted point correspondences, not masks or verified object identities. "
    "xyz_camera uses each target frame's camera; xyz_reference uses the first selected "
    "frame's camera. Units/scale are model estimates, not calibrated meters. "
    "Separate requests do not share a coordinate frame or identity namespace. "
    "confidence_raw is uncalibrated. Visibility is a model prediction, not evidence of absence."
)


def normalize_request(video, points_xy, seed_frame, start_frame, frame_count=32,
                      frame_step=1, labels=None):
    for value, name in ((seed_frame, "seed_frame"), (start_frame, "start_frame"),
                        (frame_count, "frame_count"), (frame_step, "frame_step")):
        if type(value) is not int:
            raise ValueError(name + " must be an integer")
    if not 2 <= frame_count <= 48 or not 1 <= frame_step <= 1000 or start_frame < 0:
        raise ValueError("Use 2..48 selected frames, positive frame_step, and nonnegative start_frame")
    indices = list(range(start_frame, start_frame + frame_count * frame_step, frame_step))
    if indices[-1] >= video["frame_count"] or seed_frame not in indices:
        raise ValueError("Selected frames must fit the source and include seed_frame exactly")
    if not isinstance(points_xy, list) or not 1 <= len(points_xy) <= 64:
        raise ValueError("Supply 1..64 visible source-pixel points")
    points = []
    for point in points_xy:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Each point must contain x,y")
        xy = [float(v) for v in point]
        if not all(math.isfinite(v) for v in xy) or not (
                0 <= xy[0] < video["width"] and 0 <= xy[1] < video["height"]):
            raise ValueError("Points must be finite original pixels inside the video")
        points.append(xy)
    if labels is None:
        labels = ["point " + str(i + 1) for i in range(len(points))]
    if not isinstance(labels, list) or len(labels) != len(points):
        raise ValueError("labels must match the number of points")
    if any(not isinstance(s, str) or not s.strip() or len(s) > 100
           or any(ord(c) < 32 for c in s) for s in labels):
        raise ValueError("Use nonempty labels of at most 100 printable characters")
    return dict(points_xy=points, seed_frame=seed_frame, start_frame=start_frame,
                frame_count=frame_count, frame_step=frame_step,
                frame_indices=indices, labels=[s.strip() for s in labels])


def load_result(workspace, results_path):
    root = artifact_path(workspace, results_path).resolve(strict=True)
    manifest = json.loads(artifact_path(workspace, root / "manifest.json").read_text())
    if manifest.get("kind") != "d4rt_points" or manifest.get("status") != "complete":
        raise ValueError("Expected a complete D4RT point result")
    with np.load(artifact_path(workspace, root / "tracks.npz"), allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    q, t = len(manifest["tracks"]), len(manifest["frame_indices"])
    shapes = {"uv_source": (q, t, 2), "xyz_camera": (q, t, 3),
              "xyz_reference": (q, t, 3), "visibility": (q, t),
              "visibility_logits": (q, t), "confidence_raw": (q, t)}
    if any(key not in arrays or arrays[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("D4RT arrays do not match manifest dimensions")
    indices = manifest["frame_indices"]
    if indices != sorted(set(indices)) or len(manifest["timestamps_seconds"]) != t:
        raise ValueError("Invalid D4RT frame mapping")
    return root, manifest, arrays


def track_summary(workspace, results_path):
    _, manifest, arrays = load_result(workspace, results_path)
    tracks = []
    for i, track in enumerate(manifest["tracks"]):
        tracks.append(dict(track, predicted_visible_samples=int(arrays["visibility"][i].sum()),
                           total_samples=len(manifest["frame_indices"])))
    return dict(results_path=results_path, tracks=tracks,
                frame_indices=manifest["frame_indices"],
                timestamps_seconds=manifest["timestamps_seconds"],
                reference_frame=manifest["reference_frame"],
                seed_frame=manifest["seed_frame"], geometry_note=GEOMETRY_NOTE,
                sampling_note=manifest["sampling_note"], verification_status="unverified",
                next_action="Use d4rt_inspect on 3..5 selected frames near the seed, then farther away. "
                            "Compare clean pixels to points; use original consecutive frames if sampling skips an event.")


def _numbers(values):
    return [float(v) if math.isfinite(float(v)) else None for v in values]


def inspect_points(inspector, video_path, results_path, track_ids, frame_indices,
                   roi=None, zoom=3):
    _, manifest, arrays = load_result(inspector.workspace, results_path)
    video = inspector._load(video_path)
    if file_sha256(Path(video["path"])) != manifest["source_sha256"]:
        raise ValueError("D4RT source hash does not match the video")
    if (video["width"], video["height"], video["frame_count"]) != (
            manifest["width"], manifest["height"], manifest["source_frame_count"]):
        raise ValueError("D4RT source dimensions/frame count mismatch")
    if not isinstance(frame_indices, list) or not 1 <= len(frame_indices) <= 8:
        raise ValueError("Supply 1..8 selected source frame indices")
    selected = manifest["frame_indices"]
    if any(type(f) is not int or f not in selected for f in frame_indices):
        raise ValueError("Requested frames were not inferred; do not interpolate missing frames")
    available = [t["track_id"] for t in manifest["tracks"]]
    if not isinstance(track_ids, list) or not 1 <= len(track_ids) <= 16 or len(set(track_ids)) != len(track_ids):
        raise ValueError("Select 1..16 distinct track_ids")
    if any(t not in available for t in track_ids):
        raise ValueError("Unknown D4RT track_id")
    if not math.isfinite(zoom) or not 1 <= zoom <= 6:
        raise ValueError("zoom must be 1..6")
    indices = sorted(set(frame_indices))
    ti = [selected.index(f) for f in indices]
    qi = [available.index(t) for t in track_ids]
    for index, position in zip(indices, ti):
        if abs(manifest["timestamps_seconds"][position] - video["elapsed"][index]) > 1e-6:
            raise ValueError("D4RT timestamps do not match the source")
    width, height = video["width"], video["height"]
    if roi is None:
        points = arrays["uv_source"][np.ix_(qi, ti)].reshape(-1, 2)
        valid = np.isfinite(points).all(axis=1) & (points[:, 0] >= 0) & (
            points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
        if valid.any():
            lo, hi = points[valid].min(axis=0), points[valid].max(axis=0)
            roi = [max(0, int(lo[0])-40), max(0, int(lo[1])-40),
                   min(width, int(hi[0])+41), min(height, int(hi[1])+41)]
        else:
            roi = [0, 0, width, height]
    if (not isinstance(roi, list) or len(roi) != 4 or any(type(x) is not int for x in roi)
            or not 0 <= roi[0] < roi[2] <= width or not 0 <= roi[1] < roi[3] <= height):
        raise ValueError("roi must be inside original pixels")
    crop_w, crop_h = roi[2]-roi[0], roi[3]-roi[1]
    if crop_w * crop_h > 1920 * 1080:
        raise ValueError("Crop exceeds 1920x1080 pixels; select a smaller ROI")
    scale = min(zoom, 512 / crop_w, 512 / crop_h)
    pw, ph = max(1, round(crop_w*scale)), max(1, round(crop_h*scale))
    sheet = Image.new("RGB", (2*pw, (ph+32)*len(indices)), "#161616")
    draw = ImageDraw.Draw(sheet)
    records = []
    with tempfile.TemporaryDirectory(prefix="d4rt-inspect-") as tmp:
        select = "+".join("eq(n\\," + str(i) + ")" for i in indices)
        inspector._run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                        "-protocol_whitelist", "file,pipe", "-noautorotate", "-i", video["decode_path"],
                        "-map", "0:v:0", "-vf", "select=" + select, "-vsync", "0",
                        "-frames:v", str(len(indices)), "-threads", "1", str(Path(tmp)/"%03d.png")])
        files = sorted(Path(tmp).glob("*.png"))
        if len(files) != len(indices):
            raise ValueError("Unexpected decoded frame count")
        for row, (index, pos, path) in enumerate(zip(indices, ti, files)):
            with Image.open(path) as source:
                if source.size != (width, height):
                    raise ValueError("Source dimensions changed")
                clean = source.convert("RGB").crop(roi).resize((pw, ph), Image.Resampling.NEAREST)
            overlay = clean.copy()
            od = ImageDraw.Draw(overlay)
            points = []
            for query in qi:
                track = manifest["tracks"][query]
                uv = arrays["uv_source"][query, pos]
                visible = bool(arrays["visibility"][query, pos])
                in_frame = bool(np.isfinite(uv).all() and 0 <= uv[0] < width and 0 <= uv[1] < height)
                in_crop = in_frame and roi[0] <= uv[0] < roi[2] and roi[1] <= uv[1] < roi[3]
                if in_crop:
                    x, y = (uv[0]-roi[0])*pw/crop_w, (uv[1]-roi[1])*ph/crop_h
                    color = tuple(track["color_rgb"])
                    if visible:
                        od.ellipse((x-4, y-4, x+4, y+4), outline=color, width=2)
                    else:
                        od.line((x-4, y-4, x+4, y+4), fill=color, width=2)
                        od.line((x-4, y+4, x+4, y-4), fill=color, width=2)
                    od.text((x+5, y), track["track_id"], fill=color)
                points.append(dict(track_id=track["track_id"], point_xy=_numbers(uv),
                                   predicted_visible=visible, in_source_frame=in_frame,
                                   in_crop=bool(in_crop),
                                   confidence_raw=_numbers([arrays["confidence_raw"][query,pos]])[0],
                                   xyz_camera=_numbers(arrays["xyz_camera"][query,pos]),
                                   xyz_reference=_numbers(arrays["xyz_reference"][query,pos])))
            top = row*(ph+32)
            draw.text((2, top+2), f"f{index} {video['elapsed'][index]:.3f}s CLEAN", fill="white")
            draw.text((pw+2, top+2), "D4RT: circle=visible / x=hidden", fill="white")
            sheet.paste(clean, (0, top+32)); sheet.paste(overlay, (pw, top+32))
            records.append(dict(frame_index=index, seconds=video["elapsed"][index], roi=roi,
                                rendered_scale_xy=[pw/crop_w, ph/crop_h], points=points,
                                clean_sheet_box=[0, top+32, pw, top+32+ph],
                                prediction_sheet_box=[pw, top+32, pw*2, top+32+ph]))
    output = io.BytesIO(); sheet.save(output, format="JPEG", quality=92)
    return dict(video_path=video_path, results_path=results_path, frames=records,
                track_ids=track_ids, reference_frame=manifest["reference_frame"],
                geometry_note=GEOMETRY_NOTE, verification_status="unverified",
                note="Clean and marked source pixels side by side; no interpolation or semantic verification."), output.getvalue()
