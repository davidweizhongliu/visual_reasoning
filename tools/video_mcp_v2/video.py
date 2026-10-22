"""Decode bounded local clips, retaining source frame indices and timestamps."""

import io
import json
import math
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw
from frame_sampling import select_frames


class VideoInspector:
    """Inspect videos beneath one workdir; tools never accept network URLs."""

    def __init__(self, workspace: Path, timeout: float = 30, max_duration: float = 600):
        self.workspace = workspace.resolve(strict=True)
        self.timeout = timeout
        self.max_duration = max_duration
        self._cached_key = None
        self._cached_video = None

    def _run(self, args: list[str]) -> bytes:
        try:
            result = subprocess.run(args, capture_output=True, timeout=self.timeout, check=True)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Video command exceeded {self.timeout} seconds") from exc
        except subprocess.CalledProcessError as exc:
            raise ValueError(exc.stderr.decode(errors="replace")[-1500:]) from exc
        return result.stdout

    def _load(self, video_path: str) -> dict:
        path = (self.workspace / video_path).resolve(strict=True)
        if not path.is_relative_to(self.workspace):
            raise ValueError("Video must be inside this session's workspace")
        if not path.is_file() or path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}:
            raise ValueError("Expected a local video file")
        stat = path.stat()
        key = (path, stat.st_size, stat.st_mtime_ns)
        if key == self._cached_key:
            return self._cached_video
        probe = ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
                 "-select_streams", "v:0"]
        info = json.loads(self._run(probe + ["-show_streams", "-show_format", "-of", "json", str(path)]))
        if not info.get("streams"):
            raise ValueError("File has no video stream")
        stream = info["streams"][0]
        duration = float(stream.get("duration") or info.get("format", {}).get("duration") or 0)
        if not math.isfinite(duration) or not 0 < duration <= self.max_duration:
            raise ValueError(f"Video duration must be positive and at most {self.max_duration}s")
        frames = json.loads(self._run(probe + ["-show_frames", "-show_entries",
                            "frame=best_effort_timestamp_time", "-of", "json", str(path)]))["frames"]
        try:
            pts = [float(frame["best_effort_timestamp_time"]) for frame in frames]
        except (KeyError, ValueError) as exc:
            raise ValueError("Video lacks usable frame timestamps") from exc
        if not pts or not all(math.isfinite(t) for t in pts) or any(b < a for a, b in zip(pts, pts[1:])):
            raise ValueError("Video frame timestamps must be finite and ordered")
        elapsed = [t - pts[0] for t in pts]
        if elapsed[-1] > self.max_duration:
            raise ValueError("Frame timeline exceeds the configured duration limit")
        result = {
            "path": str(path), "width": stream["width"], "height": stream["height"],
            "duration_seconds": duration, "average_frame_rate": stream.get("avg_frame_rate"),
            "frame_count": len(pts), "pts": pts, "elapsed": elapsed,
            "coordinate_system": "Encoded pixels, top-left origin; rotation metadata is not applied",
        }
        self._cached_key, self._cached_video = key, result
        return result

    def info(self, video_path: str) -> dict:
        """Return metadata without flooding the model with the full timestamp index."""
        video = self._load(video_path)
        return {k: v for k, v in video.items() if k not in {"pts", "elapsed"}} | {
            "first_frame_seconds": video["elapsed"][0],
            "last_frame_seconds": video["elapsed"][-1],
            "frame_index_base": 0,
        }

    def frames(self, video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
               count: int = 6, frame_indices: list[int] | None = None,
               roi: list[int] | None = None, tile_width: int = 480) -> tuple[dict, bytes]:
        """Return a labeled sheet and the exact source frame/crop mapping for each tile."""
        if (frame_indices is None and not 1 <= count <= 8) or not 128 <= tile_width <= 640:
            raise ValueError("count must be 1..8 and tile_width must be 128..640")
        video = self._load(video_path)
        elapsed = video["elapsed"]
        if frame_indices is not None:
            if not 1 <= len(frame_indices) <= 8 or any(i < 0 or i >= len(elapsed) for i in frame_indices):
                raise ValueError("Provide 1..8 frame indices within the video")
            indices = sorted(set(frame_indices))
        else:
            end = elapsed[-1] if end_seconds is None else end_seconds
            if not math.isfinite(start_seconds) or not math.isfinite(end) or not 0 <= start_seconds <= end <= video["duration_seconds"]:
                raise ValueError("Expected 0 <= start_seconds <= end_seconds <= duration")
            candidates = [i for i, t in enumerate(elapsed) if start_seconds <= t <= end]
            if not candidates:
                raise ValueError("No source frame falls within this interval")
            # Uniform time sampling, using actual timestamps rather than assuming constant FPS.
            targets = [start_seconds + (end - start_seconds) * j / max(1, count - 1) for j in range(count)]
            indices = sorted({min(candidates, key=lambda i: abs(elapsed[i] - t)) for t in targets})
        return self._render(video, indices, roi, tile_width)[0]

    def inspect_frames(self, video_path, *, mode='overview', start_seconds=0,
                       end_seconds=None, count=None, frame_indices=None, roi=None,
                       tile_width=480, center_seconds=None, previous_frame_indices=None,
                       overview_spacing_seconds=2):
        """Dynamic selection with up to six sheets, each mapped to source frames."""
        if not 128 <= tile_width <= 640:
            raise ValueError('tile_width must be 128..640')
        video = self._load(video_path)
        indices, sampling = select_frames(video, mode=mode, start_seconds=start_seconds,
            end_seconds=end_seconds, count=count, frame_indices=frame_indices,
            center_seconds=center_seconds, previous_frame_indices=previous_frame_indices,
            overview_spacing_seconds=overview_spacing_seconds)
        pages = self._render(video, indices, roi, tile_width)
        for number, (metadata, _) in enumerate(pages, 1):
            metadata.update(sampling=sampling, sheet_number=number, sheet_count=len(pages))
        return pages

    def _render(self, video, indices, roi, tile_width):
        """Decode the selected frames once, then render bounded sheets."""
        elapsed = video['elapsed']
        crop = [0, 0, video["width"], video["height"]] if roi is None else roi
        if len(crop) != 4:
            raise ValueError("roi must be [left, top, right, bottom] in encoded source pixels")
        x0, y0, x1, y1 = crop
        if not 0 <= x0 < x1 <= video["width"] or not 0 <= y0 < y1 <= video["height"]:
            raise ValueError("roi lies outside the encoded frame")
        with tempfile.TemporaryDirectory(prefix="video-mcp-") as tmp:
            pattern = str(Path(tmp) / "%03d.png")
            select = "+".join(f"eq(n\\,{i})" for i in indices)
            self._run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                       "-protocol_whitelist", "file,pipe", "-noautorotate", "-i", video["path"],
                       "-map", "0:v:0", "-vf", f"select={select}", "-vsync", "0",
                       "-frames:v", str(len(indices)), "-threads", "1", pattern])
            files = sorted(Path(tmp).glob("*.png"))
            if len(files) != len(indices):
                raise ValueError("Decoder returned an unexpected frame count")
            tiles, mapping = [], []
            for index, file in zip(indices, files):
                with Image.open(file) as raw:
                    if raw.size != (video["width"], video["height"]):
                        raise ValueError("Encoded frame dimensions changed during the clip")
                    tile = raw.convert("RGB").crop(tuple(crop))
                tile.thumbnail((tile_width, tile_width), Image.Resampling.LANCZOS)
                tiles.append(tile)
                mapping.append({"frame_index": index, "seconds": elapsed[index],
                                "source_pts_seconds": video["pts"][index], "roi": crop,
                                "rendered_width": tile.width, "rendered_height": tile.height})
        return [self._sheet(video, tiles[offset:offset+8], mapping[offset:offset+8])
                for offset in range(0, len(tiles), 8)]

    @staticmethod
    def _sheet(video, tiles, mapping):
        columns = min(2, len(tiles))
        cell_w = max(t.width for t in tiles)
        cell_h = max(t.height for t in tiles) + 24
        sheet = Image.new("RGB", (columns * cell_w, math.ceil(len(tiles) / columns) * cell_h), "#161616")
        draw = ImageDraw.Draw(sheet)
        for position, (tile, item) in enumerate(zip(tiles, mapping)):
            x, y = position % columns * cell_w, position // columns * cell_h
            draw.text((x + 5, y + 4), f"frame {item['frame_index']} | {item['seconds']:.3f}s", fill="white")
            sheet.paste(tile, (x, y + 24))
            item["sheet_image_box"] = [x, y + 24, x + tile.width, y + 24 + tile.height]
        buffer = io.BytesIO()
        sheet.save(buffer, format="JPEG", quality=92)
        return {"video_path": video["path"], "coordinate_system": video["coordinate_system"],
                "sheet_width": sheet.width, "sheet_height": sheet.height, "frames": mapping,
                "note": "Tiles read left-to-right then top-to-bottom. Sparse samples may miss brief changes; use sequence mode and crops around uncertain moments."}, buffer.getvalue()
