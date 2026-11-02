"""Bounded CPU motion proposals. Candidate IDs are local hypotheses, not identities."""

import argparse
import colorsys
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from video import VideoInspector, decode_frames, range_select

cv2.setNumThreads(2)


def align(previous, current):
    """Estimate previous->current background motion with LK and robust affine fit."""
    identity = np.array([[1., 0., 0.], [0., 1., 0.]])
    points = cv2.goodFeaturesToTrack(previous, 500, .015, 8)
    if points is None or len(points) < 12:
        return identity, False
    target, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if target is None:
        return identity, False
    back, valid, _ = cv2.calcOpticalFlowPyrLK(current, previous, target, None)
    if back is None:
        return identity, False
    keep = (status.ravel() == 1) & (valid.ravel() == 1) & (np.linalg.norm(back - points, axis=2).ravel() < 1.5)
    if keep.sum() < 12:
        return identity, False
    transform, inliers = cv2.estimateAffinePartial2D(points[keep], target[keep], method=cv2.RANSAC,
                                                   ransacReprojThreshold=2, maxIters=500)
    if transform is None or inliers.sum() < 12 or inliers.mean() < .5:
        return identity, False
    scale = np.linalg.norm(transform[0, :2])
    if not np.isfinite(transform).all() or not .9 < scale < 1.1:
        return identity, False
    return transform, True


def blobs(previous, current, following, forward, backward, min_area, max_area):
    height, width = current.shape
    p = cv2.warpAffine(previous, forward, (width, height))
    n = cv2.warpAffine(following, backward, (width, height))
    valid = np.ones(current.shape, np.uint8)
    valid = cv2.warpAffine(valid, forward, (width, height)) & cv2.warpAffine(valid, backward, (width, height))
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
    # Intersection rejects many trails left at the object's old/new positions.
    residual = np.minimum(cv2.absdiff(current, p), cv2.absdiff(current, n))
    values = residual[valid > 0]
    if not len(values):
        return [], True
    median = np.median(values)
    if median > 45:
        return [], True
    threshold = max(18., float(median + 5 * np.median(np.abs(values.astype(float) - median))))
    binary = ((residual > threshold) & (valid > 0)).astype(np.uint8)
    # Cuts, flashes, and failed alignment must not create a screenful of tracks.
    if binary.mean() > .18:
        return [], True
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    proposals = []
    for label in range(1, len(stats)):
        x, y, w, h, area = map(int, stats[label])
        if not min_area <= area <= max_area or max(w / h, h / w) > 4:
            continue
        ys, xs = np.nonzero(labels[y:y+h, x:x+w] == label)
        # Choose an observed pixel near the centroid, not the center of a hollow mask.
        center = centroids[label]
        nearest = np.argmin((xs + x - center[0])**2 + (ys + y - center[1])**2)
        proposals.append({"xy": [float(x + xs[nearest]), float(y + ys[nearest])],
                          "box": [x, y, x+w, y+h], "area": area,
                          "strength": float(residual[y+ys, x+xs].mean())})
    proposals.sort(key=lambda p: p["strength"], reverse=True)
    return proposals[:150], False


def associate(detections, transforms, timestamps, max_step, barriers=()):
    tracks = []
    for frame, proposals in enumerate(detections):
        matches = []
        for ti, track in enumerate(tracks):
            last = track[-1]
            gap = frame - last["index"]
            if not 1 <= gap <= 2 or any(k in barriers for k in range(last["index"], frame+1)):
                continue
            projected = np.array(last["xy"])
            for step in range(last["index"], frame):
                projected = transforms[step] @ np.append(projected, 1)
            velocity = np.zeros(2)
            if len(track) >= 2:
                earlier = track[-2]
                old = np.array(earlier["xy"])
                for step in range(earlier["index"], last["index"]):
                    old = transforms[step] @ np.append(old, 1)
                dt = timestamps[last["index"]] - timestamps[earlier["index"]]
                if dt > 0:
                    velocity = (np.array(last["xy"]) - old) / dt
            predicted = projected + velocity * (timestamps[frame] - timestamps[last["index"]])
            for pi, proposal in enumerate(proposals):
                distance = np.linalg.norm(np.array(proposal["xy"]) - predicted)
                ratio = proposal["area"] / last["area"]
                if distance <= max_step and .2 <= ratio <= 5:
                    matches.append((distance + 3 * abs(math.log(ratio)), ti, pi, float(distance)))
        used_tracks, used_proposals = set(), set()
        for _, ti, pi, error in sorted(matches):
            if ti not in used_tracks and pi not in used_proposals:
                tracks[ti].append(dict(proposals[pi], index=frame, link_error=error))
                used_tracks.add(ti)
                used_proposals.add(pi)
        for pi, proposal in enumerate(proposals):
            if pi not in used_proposals:
                tracks.append([dict(proposal, index=frame)])
    return [t for t in tracks if len(t) >= 3]


def analyze_frames(frames, timestamps, min_area=3, max_area=300, max_step=35, timeout=30):
    start = time.monotonic()
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    transforms, aligned = [], []
    for a, b in zip(gray, gray[1:]):
        if time.monotonic() - start > timeout:
            raise ValueError("Motion analysis exceeded its time budget")
        transform, ok = align(a, b)
        transforms.append(transform)
        aligned.append(ok)
    detections = [[] for _ in frames]
    skipped = []
    for i in range(1, len(frames) - 1):
        if time.monotonic() - start > timeout:
            raise ValueError("Motion analysis exceeded its time budget")
        detections[i], cut = blobs(gray[i-1], gray[i], gray[i+1], transforms[i-1],
                                   cv2.invertAffineTransform(transforms[i]), min_area, max_area)
        if cut:
            skipped.append(i)
    tracks = associate(detections, transforms, timestamps, max_step, skipped)
    ranked = []
    for track in tracks:
        distances = []
        for a, b in zip(track, track[1:]):
            predicted = np.array(a["xy"])
            for i in range(a["index"], b["index"]):
                predicted = transforms[i] @ np.append(predicted, 1)
            distances.append(float(np.linalg.norm(np.array(b["xy"]) - predicted)))
        movement = sum(distances)
        if movement < 3:  # Residual flicker that barely moves is not a useful seed.
            continue
        rank = len(track) * math.sqrt(movement / max(1, len(distances))) / (1 + np.median([o.get("link_error", 0) for o in track[1:]]))
        ranked.append((rank, track))
    return sorted(ranked, key=lambda t: t[0], reverse=True), aligned, skipped


def sheets(frames, indices, timestamps, candidates, roi):
    selected = sorted({round(i * (len(frames)-1) / 7) for i in range(8)})
    height, width = frames[0].shape[:2]
    scale = min(640 / width, 400 / height)
    tw, th = round(width * scale), round(height * scale)
    clean = Image.new("RGB", (tw * 2, (th + 24) * math.ceil(len(selected)/2)), "#161616")
    annotated = clean.copy()
    mapping = []
    for pos, i in enumerate(selected):
        x, y = pos % 2 * tw, pos // 2 * (th+24)
        raw = Image.fromarray(frames[i]).resize((tw, th), Image.Resampling.LANCZOS)
        for sheet in (clean, annotated):
            sheet.paste(raw, (x, y+24))
            ImageDraw.Draw(sheet).text((x+4, y+4), f"frame {indices[i]} | {timestamps[i]:.3f}s", fill="white")
        draw = ImageDraw.Draw(annotated)
        for candidate in candidates:
            rgb = tuple(round(v * 255) for v in colorsys.hsv_to_rgb(candidate["candidate_id"] * .618 % 1, .8, 1))
            visible = [o for o in candidate["observations"] if indices[max(0, i-8)] <= o["frame_index"] <= indices[i]]
            def location(o):
                return (x+(o["point_xy"][0]-roi[0])*tw/width,
                        y+24+(o["point_xy"][1]-roi[1])*th/height)
            for a, b in zip(visible, visible[1:]):
                if b["frame_index"] == a["frame_index"] + 1:
                    draw.line([location(a), location(b)], fill=rgb, width=2)
            for observation in visible:
                if observation["frame_index"] == indices[i]:
                    px, py = location(observation)
                    draw.ellipse((px-4, py-4, px+4, py+4), outline=rgb, width=2)
                    label = f"M{candidate['candidate_id']}"
                    draw.text((min(px+5, x+tw-30), max(y+24, py-14)), label, fill=rgb, stroke_width=1, stroke_fill="black")
        mapping.append({"frame_index": indices[i], "seconds": timestamps[i], "roi": roi,
                        "sheet_image_box": [x, y+24, x+tw, y+24+th]})
    result = []
    for sheet in (clean, annotated):
        buffer = io.BytesIO()
        sheet.save(buffer, "JPEG", quality=95)
        result.append(buffer.getvalue())
    return mapping, result


def seed_sheets(frames, indices, timestamps, candidates, roi):
    """Show every returned candidate at its seed, without selecting an identity.

    Reuse decoded pixels. Each row has three consecutive frames in one fixed
    crop; separate clean/marked pages keep tiny targets visible beneath markers.
    Image indices refer to the motion response's image list (overview = 0, 1).
    """
    previews, images = [], []
    tw, th, header, page_header = 192, 160, 40, 28
    height, width = frames[0].shape[:2]
    for offset in range(0, len(candidates), 4):
        group = candidates[offset:offset+4]
        clean = Image.new('RGB', (3*tw, page_header+len(group)*(th+header)), '#161616')
        marked = clean.copy()
        ImageDraw.Draw(clean).text((4, 6), 'SEED CANDIDATES - CLEAN source pixels', fill='white')
        ImageDraw.Draw(marked).text((4, 6), 'SEED CANDIDATES - motion hypotheses, NOT identities', fill='white')
        for row, candidate in enumerate(group):
            seed = candidate['seed']
            center = indices.index(seed['frame_index'])
            start = max(0, min(center-1, len(frames)-3))
            selected = list(range(start, start+3))
            observations = {o['frame_index']: o for o in candidate['observations']}
            boxes = [observations[indices[i]]['box_xyxy'] for i in selected if indices[i] in observations]
            crop = [max(roi[0], min(b[0] for b in boxes)-16),
                    max(roi[1], min(b[1] for b in boxes)-16),
                    min(roi[0]+width, max(b[2] for b in boxes)+16),
                    min(roi[1]+height, max(b[3] for b in boxes)+16)]
            cw, ch = crop[2]-crop[0], crop[3]-crop[1]
            scale = min(6, tw/cw, th/ch)
            rw, rh = max(1, round(cw*scale)), max(1, round(ch*scale))
            mapping = []
            for col, i in enumerate(selected):
                index = indices[i]
                obs = observations.get(index)
                tile = Image.fromarray(frames[i]).crop((crop[0]-roi[0], crop[1]-roi[1],
                                                        crop[2]-roi[0], crop[3]-roi[1]))
                tile = tile.resize((rw, rh), Image.Resampling.NEAREST)
                left, top = col*tw, page_header+row*(th+header)
                x, y = left+(tw-rw)//2, top+header+(th-rh)//2
                title = f'M{candidate["candidate_id"]} f{index} {timestamps[i]:.3f}s'
                if index == seed['frame_index']:
                    title += ' SEED'
                for sheet in (clean, marked):
                    sheet.paste(tile, (x, y))
                    draw = ImageDraw.Draw(sheet)
                    draw.text((left+4, top+3), title, fill='white')
                    if obs:
                        px, py = obs['point_xy']
                        detail = f'source point ({px:g}, {py:g})'
                    else:
                        detail = 'NO OBSERVATION'
                    draw.text((left+4, top+20), detail, fill='white')
                if obs:
                    px = x+(obs['point_xy'][0]-crop[0])*rw/cw
                    py = y+(obs['point_xy'][1]-crop[1])*rh/ch
                    ImageDraw.Draw(marked).ellipse((px-6, py-6, px+6, py+6), outline='red', width=2)
                mapping.append(dict(frame_index=index, seconds=timestamps[i], roi=crop,
                                    point_xy=obs['point_xy'] if obs else None,
                                    is_seed=index == seed['frame_index'],
                                    sheet_image_box=[x, y, x+rw, y+rh],
                                    rendered_scale_xy=[rw/cw, rh/ch]))
            previews.append(dict(candidate_id=candidate['candidate_id'], seed=seed,
                                 clean_image_index=2+len(images), marked_image_index=3+len(images),
                                 frames=mapping, verification_status='unverified'))
        for sheet in (clean, marked):
            buffer = io.BytesIO()
            sheet.save(buffer, 'JPEG', quality=95)
            images.append(buffer.getvalue())
    return previews, images


def motion_candidates(inspector, video_path, start_frame=0, frame_count=24, roi=None,
                      max_candidates=8, min_area=3, max_area=300, max_step=35):
    if not 5 <= frame_count <= 48 or not 1 <= max_candidates <= 12:
        raise ValueError("frame_count must be 5..48 and max_candidates 1..12")
    if not 1 <= min_area <= max_area <= 2000 or not math.isfinite(max_step) or not 1 <= max_step <= 100:
        raise ValueError("Expected 1 <= min_area <= max_area <= 2000 and max_step 1..100")
    video = inspector._load(video_path)
    if not 0 <= start_frame <= video["frame_count"] - frame_count:
        raise ValueError("Requested frame window lies outside the video")
    crop = [0, 0, video["width"], video["height"]] if roi is None else roi
    if (len(crop) != 4 or any(not isinstance(v, int) for v in crop)
            or not 0 <= crop[0] < crop[2] <= video["width"]
            or not 0 <= crop[1] < crop[3] <= video["height"]):
        raise ValueError("roi must be [left, top, right, bottom] in source pixels")
    x, y, right, bottom = crop
    if (right-x) * (bottom-y) > 1920 * 1080:
        raise ValueError("Motion crop must be at most 1920*1080 pixels; supply a smaller roi")
    with tempfile.TemporaryDirectory(prefix="motion-") as tmp:
        seek, between = range_select(video, start_frame, start_frame+frame_count-1)
        select = f"select={between},crop={right-x}:{bottom-y}:{x}:{y}:exact=1"
        inspector._run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-protocol_whitelist", "file,pipe",
                        "-noautorotate", *seek, "-i", video["decode_path"], "-map", "0:v:0", "-vf", select,
                        "-vsync", "0", "-frames:v", str(frame_count), "-threads", "1", str(Path(tmp)/"%03d.png")])
        frames = []
        for path in sorted(Path(tmp).glob("*.png")):
            with Image.open(path) as raw:
                frames.append(np.array(raw.convert("RGB")))
    if len(frames) != frame_count:
        raise ValueError("Decoder returned an unexpected frame count")
    indices = list(range(start_frame, start_frame+frame_count))
    timestamps = [video["elapsed"][i] for i in indices]
    ranked, aligned, skipped = analyze_frames(frames, timestamps, min_area, max_area, max_step, inspector.timeout)
    candidates = []
    for number, (rank, track) in enumerate(ranked[:max_candidates], 1):
        observations = [{"frame_index": indices[o["index"]], "seconds": timestamps[o["index"]],
                         "point_xy": [o["xy"][0]+x, o["xy"][1]+y],
                         "box_xyxy": [o["box"][0]+x, o["box"][1]+y, o["box"][2]+x, o["box"][3]+y],
                         "area_pixels": o["area"]} for o in track]
        seed = observations[max(range(len(track)), key=lambda i: track[i]["strength"] * math.sqrt(track[i]["area"]))]
        candidates.append({"candidate_id": number, "ranking_score": rank, "observations": observations,
                           "seed": {"frame_index": seed["frame_index"], "point_xy": seed["point_xy"]}})
    mapping, images = sheets(frames, indices, timestamps, candidates, crop)
    previews, closeups = seed_sheets(frames, indices, timestamps, candidates, crop)
    images.extend(closeups)
    with Path(video["path"]).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"schema_version": 1, "kind": "motion_candidates", "source_video": video["path"],
            "source_sha256": digest, "width": video["width"], "height": video["height"],
            "roi": crop, "frame_indices": indices, "candidates": candidates, "sheet_frames": mapping,
            "seed_previews": previews,
            "image_order": "Clean overview, trajectories, then clean/marked seed pages (up to four candidates per page).",
            "unaligned_frame_pairs": [[indices[i], indices[i+1]] for i, ok in enumerate(aligned) if not ok],
            "skipped_frames": [indices[i] for i in skipped],
            "note": "Motion hypotheses, not ball detections or verified identities. Scores only rank motion. "
                    "Inspect the clean sheet first, then the annotated sheet. Seed coordinates are source pixels. "
                    "Every returned candidate has a magnified three-frame seed preview, even if absent from the overview. "
                    "Review all preview pages; ranking is not identity. Call video_motion_inspect for a promising candidate before submitting. "
                    "Unaligned pairs use an identity transform; cuts/flashes may suppress frames. "
                    "Endpoints have no three-frame detections; missing observations are not interpolated."}, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New report directory")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-count", type=int, default=24)
    parser.add_argument("--roi", type=int, nargs=4)
    parser.add_argument("--max-candidates", type=int, default=8)
    args = parser.parse_args()
    path = args.video.resolve(strict=True)
    if args.output.exists():
        parser.error("output directory already exists")
    metadata, images = motion_candidates(VideoInspector(path.parent), path.name, args.start_frame,
                                         args.frame_count, args.roi, args.max_candidates)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"candidates.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for name, image in zip(("clean.jpg", "trajectories.jpg"), images):
        (args.output/name).write_bytes(image)
    print(f"Saved {len(metadata['candidates'])} motion candidates to {args.output}")


if __name__ == "__main__":
    main()
