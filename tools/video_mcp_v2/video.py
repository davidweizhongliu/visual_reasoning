"""Decode bounded local clips, retaining source frame indices and timestamps."""

import hashlib
import io
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw
from frame_sampling import select_frames

# HDR transfer functions (HLG, PQ). Frames decoded from these without tone mapping come out
# washed out (white surfaces lose all detail), so frames are read from an SDR proxy instead.
HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}
SDR_PROXY_TIMEOUT = 900


SEEK_GROUP_SECONDS = 4.0  # selected frames this close together are decoded after one seek
SEEK_BACK_SECONDS = 1.0   # seek this far before a group's first frame (the demuxer backs up to a keyframe)


def _half_gap(pts, i):
    gaps = ([pts[i] - pts[i - 1]] if i > 0 else []) + ([pts[i + 1] - pts[i]] if i + 1 < len(pts) else [])
    return min(gaps) / 2 if gaps else 0.5


def _seek(video, first):
    """Input options that start decoding just before frame `first` and keep source timestamps."""
    return ['-ss', f'{max(0.0, video["pts"][first] - SEEK_BACK_SECONDS):.6f}', '-noaccurate_seek', '-copyts']


def range_select(video, first, last):
    """(input options, select expression) for source frames first..last. Decoding starts near the first
    frame instead of at the start of the video; frames are picked by presentation time (timestamps kept
    with -copyts), which identifies the same frames as counting from the start. HDR sources decode from a
    re-encoded proxy whose timestamps are not the source's, so they keep the counting selection."""
    if video['decode_path'] != video['path']:
        return [], f'between(n\\,{first}\\,{last})'
    pts = video['pts']
    lo, hi = pts[first] - _half_gap(pts, first), pts[last] + _half_gap(pts, last)
    return _seek(video, first), f'between(t\\,{lo:.6f}\\,{hi:.6f})'


def decode_frames(run, video, indices, vf, out_dir):
    """PNG paths of the selected source frames (in the order of `indices`), after the filter chain vf
    ('' or e.g. a crop). Frames within SEEK_GROUP_SECONDS share one seek and each is picked by its
    presentation time, so a frame deep into a long video costs one keyframe interval, not the whole
    video. A group that does not return exactly its frames is decoded the exact slow way, counting
    frames from the start; HDR proxies always are (see range_select)."""
    pts, out_dir = video['pts'], Path(out_dir)
    tail = (',' + vf) if vf else ''
    proxy = video['decode_path'] != video['path']
    groups = []
    for i in sorted(set(indices)):
        if groups and not proxy and pts[i] - pts[groups[-1][-1]] <= SEEK_GROUP_SECONDS:
            groups[-1].append(i)
        else:
            groups.append([i])
    if proxy:
        groups = [sorted(set(indices))]

    def decode(group, name, seek):
        pattern = out_dir / f'{name}_%05d.png'
        if seek:
            select = '+'.join(f'between(t\\,{pts[i] - _half_gap(pts, i):.6f}\\,{pts[i] + _half_gap(pts, i):.6f})'
                              for i in group)
            inputs = _seek(video, group[0])
        else:
            select, inputs = '+'.join(f'eq(n\\,{i})' for i in group), []
        run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-protocol_whitelist', 'file,pipe',
             '-noautorotate', *inputs, '-i', video['decode_path'], '-map', '0:v:0',
             '-vf', f'select={select}{tail}', '-vsync', '0', '-frames:v', str(len(group)), '-threads', '1',
             str(pattern)])
        return sorted(out_dir.glob(f'{name}_*.png'))

    paths = {}
    for k, group in enumerate(groups):
        files = decode(group, f'g{k:04d}', not proxy)
        if len(files) != len(group):
            for f in files:
                f.unlink()
            files = decode(group, f'x{k:04d}', False)  # exact fallback
            if len(files) != len(group):
                raise ValueError('Decoder returned an unexpected frame count')
        paths.update(zip(group, files))
    return [paths[i] for i in indices]


def sdr_proxy(path: Path, stream: dict, frame_count: int, cache: Path) -> Path | None:
    """Tone-mapped BT.709 copy of an HDR video with the same frames (no resampling), cached
    under `cache`; None if the source is not HDR or the copy's frame count differs."""
    transfer = stream.get("color_transfer")
    if transfer not in HDR_TRANSFERS:
        return None
    stat = path.stat()
    key = hashlib.sha256(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:16]
    proxy = cache / f"{key}.mp4"
    if proxy.is_file():
        return proxy
    cache.mkdir(parents=True, exist_ok=True)
    primaries = stream.get("color_primaries") or "bt2020"
    matrix = stream.get("color_space") or "bt2020nc"
    chain = (f"zscale=tin={transfer}:pin={primaries}:min={matrix}:t=linear:npl=100,format=gbrpf32le,"
             "zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
    partial = proxy.with_suffix(".partial.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-noautorotate", "-i", str(path), "-map", "0:v:0",
                    "-vf", chain, "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", "12", "-preset", "veryfast",
                    "-an", str(partial)], check=True, capture_output=True, timeout=SDR_PROXY_TIMEOUT)
    counted = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                              "stream=nb_read_frames", "-of", "csv=p=0", str(partial)],
                             check=True, capture_output=True, timeout=SDR_PROXY_TIMEOUT).stdout.decode().strip()
    if counted != str(frame_count):
        partial.unlink(missing_ok=True)
        return None
    partial.replace(proxy)
    return proxy


PROBE_CACHE_VERSION = 1


def probe_cache_dir():
    """Shared on-disk cache of ffprobe results (stream info and frame timestamps): listing every frame of a long film
    reads the whole file, and each process/stage/copy of the same video would otherwise repeat it."""
    return Path(os.environ.get('VR_VIDEO_PROBE_CACHE') or Path(__file__).resolve().parent / '.probe_cache')


def content_fingerprint(path, size):
    """Size plus the first and last 4 MB: identifies a video's content across copies without reading all of it."""
    h = hashlib.sha256(f'{PROBE_CACHE_VERSION}:{size}:'.encode())
    with open(path, 'rb') as f:
        h.update(f.read(4 << 20))
        if size > 8 << 20:
            f.seek(size - (4 << 20)); h.update(f.read(4 << 20))
    return h.hexdigest()


class VideoInspector:
    """Inspect videos beneath one workdir; tools never accept network URLs."""

    def __init__(self, workspace: Path, timeout: float = 30, max_duration: float | None = None):
        self.workspace = workspace.resolve(strict=True)
        self.timeout = timeout
        # No duration limit by default. A caller's limit (e.g. SAM3/D4RT, which load the whole video) can be
        # raised with VR_MAX_VIDEO_SECONDS.
        self.max_duration = (math.inf if max_duration is None
                             else max(max_duration, float(os.environ.get('VR_MAX_VIDEO_SECONDS') or 0)))
        self._cached_key = None
        self._cached_video = None
        self._decode_timeout = timeout

    def _run(self, args: list[str], timeout: float | None = None, unlimited: bool = False) -> bytes:
        timeout = None if unlimited else (timeout or self._decode_timeout)
        try:
            result = subprocess.run(args, capture_output=True, timeout=timeout, check=True)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Video command exceeded {timeout} seconds") from exc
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
        cache_file = probe_cache_dir() / (content_fingerprint(path, stat.st_size) + '.json')
        cached = None
        try:
            cached = json.loads(cache_file.read_text())
        except (OSError, ValueError):
            pass
        if cached:
            info, pts = cached['info'], cached['pts']
        else:
            info = json.loads(self._run(probe + ["-show_streams", "-show_format", "-of", "json", str(path)]))
        if not info.get("streams"):
            raise ValueError("File has no video stream")
        stream = info["streams"][0]
        duration = float(stream.get("duration") or info.get("format", {}).get("duration") or 0)
        if not math.isfinite(duration) or not 0 < duration <= self.max_duration:
            raise ValueError(f"Video duration must be positive and at most {self.max_duration}s")
        if not cached:
            # Listing every frame decodes the whole video (~250 s for a 100-minute video, longer for high-resolution
            # HEVC). No time limit: a video that is merely slow to decode must not fail here.
            frames = json.loads(self._run(probe + ["-show_frames", "-show_entries",
                                "frame=best_effort_timestamp_time", "-of", "json", str(path)],
                                unlimited=True))["frames"]
            try:
                pts = [float(frame["best_effort_timestamp_time"]) for frame in frames]
            except (KeyError, ValueError) as exc:
                raise ValueError("Video lacks usable frame timestamps") from exc
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(f'.{os.getpid()}.tmp')
                tmp.write_text(json.dumps(dict(info=info, pts=pts)))
                tmp.replace(cache_file)
            except OSError:
                pass   # a read-only location only loses the cache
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
        # Frames of HDR sources are decoded from a tone-mapped proxy with identical frames.
        proxy = sdr_proxy(path, stream, len(pts), self.workspace / ".video_sdr")
        result["decode_path"] = str(proxy or path)
        if stream.get("color_transfer") in HDR_TRANSFERS:
            result["dynamic_range"] = ("HDR " + stream["color_transfer"] + (", frames tone-mapped to SDR"
                                       if proxy else ", tone-mapping failed: frames may look washed out"))
        # Exact frame selection decodes from the first frame (seeking would renumber frames); one thread
        # decodes 1080p HEVC at ~180 fps. Later decodes of this video get 50 frames per second of timeout.
        self._decode_timeout = max(self.timeout, len(pts) / 50)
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
        if frame_indices is None and not 1 <= count <= 8:
            raise ValueError("count must be 1..8")
        tile_width = min(640, max(128, int(tile_width)))  # clamp: a larger request gets the maximum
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
        tile_width = min(640, max(128, int(tile_width)))  # clamp: a larger request gets the maximum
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
            files = decode_frames(self._run, video, indices, '', tmp)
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
