"""Stdio MCP entry point. stdout is reserved for protocol messages."""

import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image

from video import VideoInspector
from sam3_results import track_frames
from sam3_inspect import inspect_track
from tracking_workflow import TRACKING_GUIDANCE
from motion import motion_candidates
from motion_review import MotionReports
from sam3_jobs import Sam3Jobs


def create_server(workspace: Path, timeout: float = 30, max_duration: float = 600) -> FastMCP:
    """Expose inspection tools scoped to a single session workspace."""
    inspector = VideoInspector(workspace, timeout, max_duration)
    jobs = Sam3Jobs(workspace, inspector)
    motion_reports = MotionReports(inspector)
    server = FastMCP("video", instructions=(
        "Use video_info and video_frames to inspect the provided local video. "
        "Frame indices are zero-based and timestamps are seconds since its first frame. "
        "Use a coarse overview, then inspect consecutive frames or a crop around uncertain events. "
        "Use video_motion_candidates for short motion hypotheses and video_motion_inspect to review your selected candidates before submitting a seed. "
        "Decide which objects need tracking from the question and original frames. "
        "Use sam3_submit with your chosen text prompts, or point_xy and prompt_frame from a "
        "visually checked motion candidate's seed. This submits a Slurm GPU job. "
        "Continue inspecting video while it queues; poll sam3_status (wait_seconds up to 30). "
        "When complete, use the returned results_path with sam3_tracks. "
        "Identical requests reuse cached jobs/results. The default budget is 4 distinct requests. "
        "Do not claim to have inspected results while a job is queued, failed, or unfinished. "
        "SAM3 IDs are fallible track hypotheses, scoped to each run. Sparse frames and masks "
        "do not establish contacts or events; distinguish observations from guesses.\n"
        + TRACKING_GUIDANCE
    ))

    @server.tool()
    def video_info(video_path: str) -> dict:
        """Read a workspace video's dimensions, duration, frame count, and time conventions."""
        return inspector.info(video_path)

    @server.tool(structured_output=False)
    def video_frames(video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
                     count: int = 6, frame_indices: list[int] | None = None,
                     roi: list[int] | None = None, tile_width: int = 480) -> list:
        """Return a timestamped frame sheet as an image plus exact per-tile coordinates.

        Use count (1..8) samples within an inclusive interval, or frame_indices
        (1..8 exact zero-based indices, sorted/deduplicated; overrides interval/count).
        roi is [left, top, right, bottom] in encoded source pixels. tile_width is
        128..640; crops are never upscaled. Video inputs must be inside the workdir.
        """
        metadata, jpeg = inspector.frames(video_path, start_seconds, end_seconds, count,
                                           frame_indices, roi, tile_width)
        return [json.dumps(metadata), Image(data=jpeg, format="jpeg")]

    @server.tool(structured_output=False)
    def video_motion_candidates(video_path: str, start_frame: int = 0, frame_count: int = 24,
                                roi: list[int] | None = None, max_candidates: int = 8,
                                min_area: int = 3, max_area: int = 300, max_step: float = 35) -> list:
        """Propose short moving-region tracks; returns JSON, clean sheet, annotated sheet.

        Uses 5..48 consecutive frames at original resolution, background alignment,
        three-frame differences and trajectory association. ROI is source-pixel
        [left, top, right, bottom]; crop <=1920*1080 pixels. min/max_area are blob
        areas (1..2000 pixels), max_step is association tolerance (1..100 pixels).
        At most 12 candidates. M1 etc. are local hypotheses, NOT verified objects.
        Inspect clean crops and adjacent source frames before accepting a seed.
        Candidate seed.frame_index and seed.point_xy are original source coordinates,
        usable as sam3_submit(prompt_frame=seed.frame_index, point_xy=seed.point_xy).
        Inspect the clean images and choose the candidate yourself; this tool does not run SAM3.
        """
        metadata, images = motion_candidates(inspector, video_path, start_frame, frame_count,
                                              roi, max_candidates, min_area, max_area, max_step)
        metadata["motion_report_id"] = motion_reports.register(metadata)
        metadata["next_action"] = (
            "Choose candidates from the clean and trajectory sheets, then call video_motion_inspect "
            "with this motion_report_id and your candidate_id. M1 is a motion rank, not a target verdict. "
            "After checking the exact seed, submit the selected report/candidate to sam3_submit.")
        return [json.dumps(metadata), *(Image(data=data, format="jpeg") for data in images)]

    @server.tool(structured_output=False)
    def video_motion_inspect(motion_report_id: str, candidate_id: int, zoom: float = 4) -> list:
        """Inspect YOUR chosen motion candidate before initializing SAM3.

        Use a report ID returned by video_motion_candidates in this session and its
        integer candidate_id. Returns magnified CLEAN/marked source crops for five
        consecutive frames including the exact seed, with source coordinate mappings.
        zoom is 1..6; panels are capped at 512 pixels. Missing observations stay missing.
        Inspect alternatives if this is a distractor. No candidate is selected for you.
        If suitable, sam3_submit accepts this motion_report_id and candidate_id directly;
        the server requires inspection first and resolves the original point/frame.
        """
        metadata, jpeg = motion_reports.inspect(motion_report_id, candidate_id, zoom)
        return [json.dumps(metadata), Image(data=jpeg, format="jpeg")]


    previewed = set()

    def job_response(result):
        # Seed-local evidence accompanies the first completed point-job response;
        # do not rely on the model making an extra verification call to see it.
        result = dict(result)
        request = result.get("inspection_request")
        jpeg = None
        if request and result["request_id"] not in previewed:
            try:
                metadata, jpeg = inspect_track(inspector, **request)
                result["seed_inspection"] = metadata
                previewed.add(result["request_id"])
            except (OSError, ValueError) as exc:
                result["inspection_error"] = str(exc)
        content = [json.dumps(result)]
        if jpeg is not None:
            content.append(Image(data=jpeg, format="jpeg"))
        return content

    @server.tool(structured_output=False)
    def sam3_submit(video_path: str, prompts: list[str] | None = None,
                    point_xy: list[float] | None = None, prompt_frame: int = 0,
                    label: str = "object", negative_points_xy: list[list[float]] | None = None,
                    threshold: float = 0.5, motion_report_id: str | None = None,
                    candidate_id: int | None = None) -> list:
        """Request SAM3 tracking of objects YOU select; starts/reuses a Slurm GPU job.

        Supply exactly one of prompts (1..4 text concepts), point_xy [x,y], or
        motion_report_id with candidate_id from video_motion_inspect. In candidate mode
        the server resolves the seed; omit point_xy and prompt_frame. The exact source
        video must match, and this candidate must have been inspected in this session.
        For geometry, choose prompt_frame and point_xy from original video pixels
        or a visually verified motion candidate's seed; label is only a display name.
        Optional negative_points_xy (up to 8) are on the same frame. threshold is 0..1.
        Full source video is tracked at original frame rate, without resampling.
        Returns request_id and state; poll sam3_status, then read sam3_tracks using
        its results_path. Identical requests reuse cache; default 4 distinct requests.
        No object targets are chosen automatically. Queue time can exceed the task budget.
        """
        if motion_report_id is not None or candidate_id is not None:
            if motion_report_id is None or candidate_id is None:
                raise ValueError("Supply both motion_report_id and candidate_id")
            if prompts is not None or point_xy is not None or prompt_frame != 0:
                raise ValueError("Candidate mode resolves its own point/frame; omit other seed arguments")
            seed = motion_reports.resolve_seed(video_path, motion_report_id, candidate_id)
            point_xy, prompt_frame = seed["point_xy"], seed["frame_index"]
        result = jobs.submit(video_path, prompts, point_xy, prompt_frame, label,
                             negative_points_xy, threshold)
        if motion_report_id is not None:
            motion_reports.submitted(motion_report_id, candidate_id, result["request_id"])
            result = dict(result, seed_origin=dict(kind="agent_selected_motion_candidate",
                          motion_report_id=motion_report_id, candidate_id=candidate_id,
                          frame_index=prompt_frame, point_xy=point_xy))
        return job_response(result)

    @server.tool(structured_output=False)
    def sam3_status(request_id: str, wait_seconds: float = 0) -> list:
        """Check a request from sam3_submit; optionally wait up to 30 seconds.

        On completion, stages isolated result copies into this workspace and returns
        results_path for sam3_tracks. The first completed point request also returns
        paired source/mask images near its seed. These images do not certify identity.
        queued/running/unknown are not usable results.
        No new job is submitted. Persistent jobs survive the evaluation's workdir cleanup.
        """
        return job_response(jobs.status(request_id, wait_seconds))

    @server.tool(structured_output=False)
    def sam3_inspect(video_path: str, results_path: str, track_id: str,
                     frame_indices: list[int], roi: list[int] | None = None,
                     zoom: float = 4) -> list:
        """Verify a selected track visually with paired CLEAN and single-mask source crops.

        Choose track_id from sam3_tracks and 1..8 exact original frame_indices;
        prefer 3..5 consecutive frames near a seed, then check farther away.
        Left column is clean source video; right overlays only the selected mask.
        Both use one fixed ROI across frames so object motion/drift stays visible.
        roi is optional [left, top, right, bottom] in original source pixels;
        otherwise crops enclose selected masks with context. zoom is 1..6, capped
        at 512 pixels per panel. JSON maps panels back to source coordinates.
        Missing masks are marked, never interpolated. No automatic class verdict.
        Reject wrong-object tracks; when a credible seed and budget remain,
        submit a geometric retry rather than treating text labels as identities.
        """
        metadata, jpeg = inspect_track(inspector, video_path, results_path, track_id,
                                        frame_indices, roi, zoom)
        return [json.dumps(metadata), Image(data=jpeg, format="jpeg")]

    @server.tool(structured_output=False)
    def sam3_tracks(results_path: str, frame_indices: list[int] | None = None,
                    count: int = 6, sampling: str = "auto") -> list:
        """Read a completed offline SAM3 result directory inside the workdir.

        Returns color-coded masks and object-ID labels as a frame sheet, plus
        per-frame IDs, prompt categories, scores, normalized xywh boxes, and source timestamps.
        Request 1..8 explicit zero-based frame_indices, or count samples (default 6).
        sampling="auto" shows consecutive frames near a geometric seed, otherwise an
        overview. Use sampling="overview" for clip-wide samples or "seed" near a seed.
        Also returns coverage/ranges from ALL frame records. Displayed samples alone
        do not describe track coverage. Presence is not proof of identity.
        Use track_id (e.g. person:4), not bare object_id, for multi-prompt results.
        IDs are hypotheses within one run; do not equate IDs across separate runs.
        Use sam3_inspect on consecutive frames to verify a selected track before relying on it.
        This tool reads saved outputs and does not run inference or submit jobs.
        """
        metadata, jpeg = track_frames(workspace, results_path, frame_indices, count, sampling)
        return [json.dumps(metadata), Image(data=jpeg, format="jpeg")]

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-duration", type=float, default=600)
    args = parser.parse_args()
    if args.timeout <= 0 or args.max_duration <= 0:
        parser.error("timeout and max-duration must be positive")
    create_server(args.workspace, args.timeout, args.max_duration).run(transport="stdio")
