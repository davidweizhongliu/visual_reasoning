"""Read precomputed SAM3 artifacts without importing torch or numpy."""

import io
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw


def seed_neighbors(frame_count, seed_frame, count=5):
    """Consecutive source frames around a seed, including clip-boundary seeds."""
    if not isinstance(seed_frame, int) or not 0 <= seed_frame < frame_count:
        raise ValueError("Invalid seed frame")
    count = min(count, frame_count)
    start = min(max(0, seed_frame-count//2), frame_count-count)
    return list(range(start, start+count))


def track_frames(workspace: Path, results_path: str, frame_indices=None, count=6, sampling="auto"):
    workspace = workspace.resolve(strict=True)

    def checked(path):
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(workspace):
            raise ValueError("SAM3 results must be inside this session's workspace")
        return resolved

    root = checked(workspace / results_path)
    manifest = json.loads(checked(root / "manifest.json").read_text())
    if manifest.get("schema_version") not in (1, 2) or manifest.get("status") != "complete":
        raise ValueError("Expected a complete SAM3 result with schema_version 1 or 2")
    n = manifest["frame_count"]
    if not isinstance(n, int) or n <= 0:
        raise ValueError("Invalid SAM3 frame count")
    if sampling not in {"auto", "overview", "seed"}:
        raise ValueError("sampling must be auto, overview, or seed")
    seed = manifest.get("seed")
    if frame_indices is None:
        if not 1 <= count <= 8:
            raise ValueError("count must be 1..8")
        if sampling == "seed" or (sampling == "auto" and seed):
            if not seed:
                raise ValueError("This result has no geometric seed; use explicit frame_indices")
            indices = seed_neighbors(n, seed["frame_index"], count)
            policy = "seed_neighborhood"
        else:
            indices = sorted({round(i * (n - 1) / max(1, count - 1)) for i in range(count)})
            policy = "overview"
    else:
        if not 1 <= len(frame_indices) <= 8 or any(not isinstance(i, int) or not 0 <= i < n for i in frame_indices):
            raise ValueError("Provide 1..8 frame indices within the SAM3 result")
        indices = sorted(set(frame_indices))
        policy = "explicit"
    # Coverage comes from every frame record, never from the displayed sample.
    coverage = {}
    selected_records = {}
    for index in range(n):
        record = json.loads(checked(root / "frames" / f"{index:06d}.json").read_text())
        if record["frame_index"] != index:
            raise ValueError("SAM3 frame metadata index mismatch")
        if index in indices:
            selected_records[index] = record
        seen = set()
        for obj in record["objects"]:
            tid = obj.get("track_id", f"{manifest.get('prompt')}:{obj['object_id']}")
            if tid in seen:
                raise ValueError("Duplicate track ID in frame metadata")
            seen.add(tid)
            summary = coverage.setdefault(tid, {"track_id": tid, "reported_frame_count": 0,
                                                "presence_ranges": [], "presence_range_count": 0})
            if obj.get("mask_area_pixels") == 0:
                continue
            summary["reported_frame_count"] += 1
            if summary.get("last_frame") != index-1:
                summary["presence_range_count"] += 1
                if len(summary["presence_ranges"]) < 32:
                    summary["presence_ranges"].append([index, index])
            elif summary["presence_range_count"] <= 32:
                summary["presence_ranges"][-1][1] = index
            summary["last_frame"] = index
    for summary in coverage.values():
        summary.pop("last_frame", None)
        summary["ranges_truncated"] = summary["presence_range_count"] > 32
    tiles, records = [], []
    for index in indices:
        name = f"{index:06d}"
        record = selected_records[index]
        with Image.open(checked(root / "overlays" / f"{name}.jpg")) as raw:
            tile = raw.convert("RGB")
        tile.thumbnail((640, 640), Image.Resampling.LANCZOS)
        tiles.append(tile)
        records.append(record)
    columns = min(2, len(tiles))
    cell_w, cell_h = max(t.width for t in tiles), max(t.height for t in tiles) + 24
    sheet = Image.new("RGB", (columns * cell_w, math.ceil(len(tiles) / columns) * cell_h), "#161616")
    draw = ImageDraw.Draw(sheet)
    for i, (tile, record) in enumerate(zip(tiles, records)):
        x, y = (i % columns) * cell_w, (i // columns) * cell_h
        draw.text((x + 5, y + 4), f"frame {record['frame_index']} | {record['seconds']:.3f}s", fill="white")
        sheet.paste(tile, (x, y + 24))
        record["sheet_image_box"] = [x, y + 24, x + tile.width, y + 24 + tile.height]
    buffer = io.BytesIO()
    sheet.save(buffer, format="JPEG", quality=95)
    return {
        "results_path": str(root), "source_sha256": manifest["source_sha256"],
        "prompt": manifest.get("prompt"),
        "prompts": manifest["prompts"] if manifest["schema_version"] == 2 else [manifest["prompt"]],
        "frame_count": n, "sampling_policy": policy, "sampled_frame_indices": indices,
        "track_coverage": list(coverage.values()),
        "coverage_note": "Coverage is computed from all frame metadata, not the displayed samples. "
                         "Ranges are inclusive; only the first 32 ranges per track are listed. "
                         "Reported mask presence does not establish correct identity. Absence in "
                         "an overview tile does not imply absence between tiles.",
        "source_width": manifest["width"], "source_height": manifest["height"],
        "coordinate_system": manifest["coordinate_system"],
        "identity_note": manifest["identity_note"],
        "prompt_mode": manifest.get("prompt_mode", "text"), "seed": manifest.get("seed"),
        "score_note": manifest.get("score_note", "Stored initial detection scores, not per-frame identity confidence."),
        "verification_status": "unverified",
        "next_action": "Select a track_id and inspect clean/mask crops with sam3_inspect on consecutive frames. "
                       "Reject wrong-object tracks. A geometric retry is optional if it would resolve a relevant uncertainty; source inspection may suffice.",
        "frames": records,
    }, buffer.getvalue()
