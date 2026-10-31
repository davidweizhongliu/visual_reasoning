"""Paired source/mask crops for visual identity checks; no automatic semantic verdict."""

import io
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from sam3_stage import file_sha256


def inspect_track(inspector, video_path, results_path, track_id, frame_indices,
                  roi=None, zoom=4):
    """Render one track on original frames, preserving a fixed source ROI across rows."""
    workspace = inspector.workspace

    def checked(path):
        path = path.resolve(strict=True)
        if not path.is_relative_to(workspace):
            raise ValueError("SAM3 artifacts must be inside this session's workspace")
        return path

    root = checked(workspace / results_path)
    manifest = json.loads(checked(root / "manifest.json").read_text())
    if manifest.get("schema_version") not in (1, 2) or manifest.get("status") != "complete":
        raise ValueError("Expected a complete SAM3 result")
    if not isinstance(track_id, str) or not track_id:
        raise ValueError("Select a track_id returned by sam3_tracks")
    if not isinstance(frame_indices, list) or not 1 <= len(frame_indices) <= 8:
        raise ValueError("Provide 1..8 explicit frame_indices, preferably consecutive")
    if not isinstance(zoom, (int, float)) or not math.isfinite(zoom) or not 1 <= zoom <= 6:
        raise ValueError("zoom must be finite and 1..6")
    video = inspector._load(video_path)
    if any(not isinstance(i, int) or not 0 <= i < video["frame_count"] for i in frame_indices):
        raise ValueError("Frame indices must be within the original video")
    if (video["frame_count"], video["width"], video["height"]) != (
            manifest["frame_count"], manifest["width"], manifest["height"]):
        raise ValueError("SAM3 dimensions/frame count do not match the video")
    if file_sha256(Path(video["path"])) != manifest.get("source_sha256"):
        raise ValueError("SAM3 source hash does not match the video")
    indices = sorted(set(frame_indices))
    width, height = video["width"], video["height"]
    records, masks, boxes = [], [], []
    found = False
    for index in indices:
        frame = json.loads(checked(root / "frames" / f"{index:06d}.json").read_text())
        if frame["frame_index"] != index or not math.isclose(
                frame["seconds"], video["elapsed"][index], rel_tol=0, abs_tol=1e-6):
            raise ValueError("SAM3 frame index/timestamp does not match the original timeline")
        objects = [o for o in frame["objects"] if o.get("track_id", f"{manifest.get('prompt')}:{o['object_id']}") == track_id]
        if len(objects) > 1:
            raise ValueError("Duplicate track ID in one frame")
        mask = np.zeros((height, width), dtype=bool)
        bbox = None
        if objects:
            found = True
            with np.load(checked(root / "masks" / f"{index:06d}.npz"), allow_pickle=False) as data:
                ids = data["track_ids"].tolist() if "track_ids" in data else [
                    f"{manifest.get('prompt')}:{int(i)}" for i in data["object_ids"]]
                if ids.count(track_id) != 1:
                    raise ValueError("Mask IDs disagree with frame metadata")
                stored_masks = data["masks"]
                if stored_masks.shape != (len(ids), height, width):
                    raise ValueError("Mask dimensions disagree with source pixels")
                mask = np.asarray(stored_masks[ids.index(track_id)], dtype=bool)
            ys, xs = np.nonzero(mask)
            if len(xs):
                bbox = [int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1]
                boxes.append(bbox)
        records.append({"frame_index": index, "seconds": video["elapsed"][index],
                        "present": bool(objects), "mask_area_pixels": int(mask.sum()),
                        "mask_box_xyxy": bbox})
        masks.append(mask)
    known = any(t.get("track_id") == track_id for t in manifest.get("tracks", []))
    if not found and not known:
        raise ValueError("Unknown track_id in these results")
    if roi is None:
        if not boxes:
            raise ValueError("Track has no mask in these frames; supply an explicit roi or choose other frames")
        # Use a fixed union crop: following each mask separately would hide motion/drift.
        x0 = max(0, min(b[0] for b in boxes)-40)
        y0 = max(0, min(b[1] for b in boxes)-40)
        x1 = min(width, max(b[2] for b in boxes)+40)
        y1 = min(height, max(b[3] for b in boxes)+40)
        roi = [x0, y0, x1, y1]
    if (not isinstance(roi, list) or len(roi) != 4 or any(not isinstance(v, int) for v in roi)
            or not 0 <= roi[0] < roi[2] <= width or not 0 <= roi[1] < roi[3] <= height):
        raise ValueError("roi must be source-pixel [left, top, right, bottom] inside the video")
    x0, y0, x1, y1 = roi
    cw, ch = x1-x0, y1-y0
    if cw*ch > 1920*1080:
        raise ValueError("Inspection ROI must be at most 1920*1080 pixels")
    scale = min(float(zoom), 512/cw, 512/ch)
    tw, th = max(1, round(cw*scale)), max(1, round(ch*scale))
    sheet = Image.new("RGB", (2*tw, len(indices)*(th+32)), "#161616")
    draw = ImageDraw.Draw(sheet)
    select = "+".join(f"eq(n\\,{i})" for i in indices)
    with tempfile.TemporaryDirectory(prefix="sam3-inspect-") as tmp:
        inspector._run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                        "-protocol_whitelist", "file,pipe", "-noautorotate", "-i", video["decode_path"],
                        "-map", "0:v:0", "-vf", f"select={select},crop={cw}:{ch}:{x0}:{y0}:exact=1",
                        "-vsync", "0", "-frames:v", str(len(indices)), "-threads", "1",
                        str(Path(tmp) / "%03d.png")])
        files = sorted(Path(tmp).glob("*.png"))
        if len(files) != len(indices):
            raise ValueError("Decoder returned an unexpected frame count")
        for row, (file, mask, record) in enumerate(zip(files, masks, records)):
            with Image.open(file) as raw:
                if raw.size != (cw, ch):
                    raise ValueError("Decoder crop dimensions changed")
                clean = raw.convert("RGB")
            crop_mask = mask[y0:y1, x0:x1]
            pixels = np.array(clean)
            pixels[crop_mask] = (pixels[crop_mask]*.55 + np.array([255, 60, 60])*.45).astype(np.uint8)
            marked = Image.fromarray(pixels)
            clean = clean.resize((tw, th), Image.Resampling.NEAREST)
            marked = marked.resize((tw, th), Image.Resampling.NEAREST)
            top = row*(th+32)
            draw.text((4, top+2), f"f{record['frame_index']} | {record['seconds']:.3f}s | CLEAN", fill="white")
            mask_count = int(crop_mask.sum())
            draw.text((tw+4, top+2), "MASK (unverified)" if mask_count else "NO MASK in crop", fill="white")
            sheet.paste(clean, (0, top+32))
            sheet.paste(marked, (tw, top+32))
            record.update(roi=roi, rendered_scale_xy=[tw/cw, th/ch], mask_pixels_in_crop=mask_count,
                          clean_sheet_box=[0, top+32, tw, top+32+th],
                          mask_sheet_box=[tw, top+32, 2*tw, top+32+th])
    buffer = io.BytesIO()
    sheet.save(buffer, "JPEG", quality=95)
    return {"video_path": video_path, "results_path": results_path, "track_id": track_id,
            "verification_status": "unverified", "source_sha256": manifest["source_sha256"],
            "source_width": width, "source_height": height, "frames": records,
            "coordinate_system": video["coordinate_system"],
            "note": "Left panels are unmarked source crops; right panels show ONLY the selected mask. "
                    "Both use the same fixed ROI and nearest-neighbor scaling; magnification adds no detail. "
                    "Missing masks are not interpolated. A mask follows a region, not a verified class.",
            "next_action": "Judge whether the clean panels show the intended object and the mask stays on it. "
                           "If wrong, discard this track. Inspect clean consecutive frames/motion candidates; "
                           "choose source inspection or an optional point_xy/prompt_frame retry for a relevant uncertainty. "
                           "Verify near a geometric seed before relying on more distant frames."}, buffer.getvalue()
