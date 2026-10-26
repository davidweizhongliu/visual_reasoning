"""Stdio MCP entry point. stdout is reserved for protocol messages."""

import argparse
import json
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image

from video import VideoInspector
from video_evidence import EvidenceLedger
from sam3_results import track_frames
from sam3_inspect import inspect_track
from tracking_workflow import TRACKING_GUIDANCE, VIDEO_TOOLS_INTRO
from motion import motion_candidates
from motion_review import MotionReports
from sam3_jobs import Sam3Jobs


def create_server(workspace: Path, timeout: float = 30, max_duration: float = 600) -> FastMCP:
    """Expose inspection tools scoped to a single session workspace."""
    inspector = VideoInspector(workspace, timeout, max_duration)
    jobs = Sam3Jobs(workspace, inspector)
    motion_reports = MotionReports(inspector)
    evidence = EvidenceLedger(inspector)
    blocking_seconds = int(os.environ.get("VR_SAM3_WAIT_SECONDS", "0"))
    if not 0 <= blocking_seconds <= 86400:
        raise ValueError("VR_SAM3_WAIT_SECONDS must be 0..86400")
    wait_guidance = (
        f"SAM3 blocking mode is enabled: submit/status hold their tool response for up to {blocking_seconds} "
        "seconds until the job completes or fails. Wait for that response; do not detach the call or "
        "finalize with a requested job unresolved. If the wait expires, report it explicitly or wait again. "
        if blocking_seconds else
        "SAM3 uses asynchronous mode: poll sam3_status (wait_seconds up to 30). "
        "Do not abandon a requested job and guess solely because the queue is slow. "
    )
    server = FastMCP("video", instructions=(
        VIDEO_TOOLS_INTRO +
        "Frame indices are zero-based and timestamps are seconds since its first frame. "
        "If you choose tracking, submission starts or reuses a Slurm GPU job. "
        + wait_guidance +
        "Tool availability is not a requirement to submit jobs.\n"
        + TRACKING_GUIDANCE
    ))


    # D4RT runs in a separate GPU environment; registration imports only CPU helpers.
    from d4rt_jobs import D4rtJobs
    from d4rt_results import track_summary, inspect_points
    d4rt_jobs = D4rtJobs(workspace, inspector)
    d4rt_wait = int(os.environ.get("VR_D4RT_WAIT_SECONDS", str(blocking_seconds)))
    if not 0 <= d4rt_wait <= 86400:
        raise ValueError("VR_D4RT_WAIT_SECONDS must be 0..86400")

    @server.tool()
    def d4rt_submit(video_path: str, points_xy: list[list[float]], seed_frame: int,
                    start_frame: int, frame_count: int = 32, frame_step: int = 1,
                    labels: list[str] | None = None) -> dict:
        """Track YOUR visually selected source pixels using OpenD4RT on a Slurm GPU.

        Choose 1..64 points in ORIGINAL encoded pixels, all on seed_frame.
        Select 2..48 frames as start_frame + i*frame_step; seed_frame must be one
        of these exact frames. The checkpoint may impose a smaller capacity.
        Prefer step=1 for short events; step>1 skips frames and cannot prove what
        happened between samples. labels are display names, not semantic prompts.
        No target, seed, mask, or answer is selected automatically.
        Returns request_id/state; wait with d4rt_status. Completed results contain
        2D point correspondence, 3D coordinates in target/reference cameras, and
        predicted visibility/confidence, NOT calibrated distances or identities.
        There is no per-session call limit. Inspect clean frames with d4rt_inspect
        before relying on geometry. New windows/seeds are separate coordinate systems.
        """
        result = d4rt_jobs.submit(video_path, points_xy, seed_frame, start_frame,
                                  frame_count, frame_step, labels)
        if d4rt_wait and result["status"] in {"queued", "running", "unknown"}:
            result = d4rt_jobs.wait_for_result(result["request_id"], d4rt_wait)
        return result

    @server.tool()
    def d4rt_status(request_id: str, wait_seconds: float = 0) -> dict:
        """Await a request made in this workspace; never submits another GPU job.

        wait_seconds is 0..30 in async mode. If VR_D4RT_WAIT_SECONDS is nonzero,
        wait up to that budget for completion/failure. No results_path is returned
        for unfinished jobs; do not finalize as if pending geometry were observed.
        """
        result = d4rt_jobs.status(request_id, wait_seconds)
        if d4rt_wait and result["status"] in {"queued", "running", "unknown"}:
            result = d4rt_jobs.wait_for_result(request_id, d4rt_wait)
        return result

    @server.tool()
    def d4rt_tracks(results_path: str) -> dict:
        """List completed D4RT point IDs, seed, reference camera, and exact source frames.

        Mask-free point trajectories; IDs are scoped to this result only.
        Visibility/confidence are predictions, not verified identity probabilities.
        Use d4rt_inspect to see clean source pixels and numerical 2D/3D samples.
        """
        return track_summary(workspace, results_path)

    @server.tool(structured_output=False)
    def d4rt_inspect(video_path: str, results_path: str, track_ids: list[str],
                     frame_indices: list[int], roi: list[int] | None = None,
                     zoom: float = 3) -> list:
        """Compare CLEAN frames with selected D4RT point predictions side by side.

        Select 1..16 track IDs and 1..8 exact SOURCE frame indices returned by
        d4rt_tracks. Unsampled frames are rejected, never interpolated.
        Fixed ROI [left,top,right,bottom] and zoom 1..6 preserve visible motion.
        Circles mark predicted-visible points; crosses mark predicted-hidden points.
        JSON includes original 2D pixels, visibility, raw confidence, and 3D
        camera/reference coordinates. No mask or semantic verification is produced.
        The returned inspection_id can support record_observation after YOU
        inspect the clean pixels; geometry alone does not prove an interaction.
        """
        metadata, jpeg = inspect_points(inspector, video_path, results_path,
                                       track_ids, frame_indices, roi, zoom)
        metadata = evidence.register(video_path, "d4rt_inspect", metadata, jpeg)
        return [json.dumps(metadata), Image(data=jpeg, format="jpeg")]

    @server.tool()
    def video_info(video_path: str) -> dict:
        """Read a workspace video's dimensions, duration, frame count, and time conventions."""
        return inspector.info(video_path)

    @server.tool(structured_output=False)
    def video_codec_motion(video_path: str, start_frame: int = 0, frame_count: int = 12,
                           roi: list[int] | None = None, vector_view: str = 'residual',
                           min_magnitude: float = 1, max_arrows: int = 64,
                           arrow_gain: float = 2, zoom: float = 2) -> list:
        """Inspect codec motion vectors over 2..24 consecutive original frames, on CPU.

        Returns CLEAN/vector pairs (four frames per sheet), time-versus-position
        activity plots, numerical summaries and a saved gzip JSON report of all exported
        ROI vectors. Choose roi=[left,top,right,bottom] to inspect a small region.
        vector_view='raw' shows forward-oriented prediction displacements; 'residual'
        subtracts the full-frame median separately for past/future references. This
        approximate translation removal can fail for zoom, rotation or large moving
        subjects. Cyan=past reference, magenta=future; exact reference frames are unknown.
        Vectors are pixels per reference displacement, NOT velocity or object tracks.
        min_magnitude filters arrows; max_arrows (1..256) caps strongest displayed
        arrows per frame; arrow_gain (1..8) exaggerates lengths and zoom (1..6) magnifies
        pixels. Numerical values remain unscaled. Raw report retains vectors hidden
        by display filters. Keyframes/unsupported decoders may export none; that is
        not evidence of no motion. No re-encoding or optical-flow fallback is performed.
        Read CLEAN panels before choosing a point_xy/prompt_frame for SAM3 or D4RT.
        Each paired sheet receives an inspection_id; the derived activity plot is not
        an additional source observation. No target identity or seed is chosen for you.
        """
        from codec_motion import inspect_codec_motion

        pages, summary, temporal_jpeg = inspect_codec_motion(inspector,video_path,
            start_frame,frame_count,roi,vector_view,min_magnitude,max_arrows,arrow_gain,zoom)
        content, inspection_ids = [], []
        for metadata, jpeg in pages:
            metadata = evidence.register(video_path, 'video_codec_motion', metadata, jpeg)
            inspection_ids.append(metadata['inspection_id'])
            content.extend([json.dumps(metadata), Image(data=jpeg,format='jpeg')])
        summary['inspection_ids'] = inspection_ids
        content.extend([json.dumps(summary), Image(data=temporal_jpeg,format='jpeg')])
        return content

    @server.tool(structured_output=False)
    def video_frames(video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
                     count: int | None = None, frame_indices: list[int] | None = None,
                     roi: list[int] | None = None, tile_width: int = 480,
                     mode: str = 'overview', center_seconds: float | None = None,
                     previous_frame_indices: list[int] | None = None,
                     overview_spacing_seconds: float = 2) -> list:
        """Inspect source frames in overview, sequence or refine mode, with exact timestamps.

        overview (default): duration-aware uniform timestamps, aiming at 2-second
        spacing with at least 6 target samples, capped at 48. Override spacing or
        count (1..48). The cap can leave large gaps: narrow the interval as needed.
        sequence: consecutive source frames starting at start_seconds or centered
        on center_seconds, bounded by the interval; default count=16, maximum 48.
        refine: supply previous_frame_indices (up to 512) as anchors. Adds up to
        count new frames (default 8) by splitting the largest temporal gaps between
        anchors within the interval. Anchors do not establish inspected evidence.
        frame_indices (1..48 exact indices) overrides mode-specific selection.
        Returns alternating metadata/image blocks, at most 8 frames per sheet;
        each sheet has its own inspection_id. Sampling metadata lists omitted
        frame ranges, which must not be treated as continuously observed evidence.
        roi is [left, top, right, bottom] in encoded source pixels. tile_width is
        128..640; crops are never upscaled. Video inputs must be inside the workdir.
        """
        pages = inspector.inspect_frames(video_path, mode=mode, start_seconds=start_seconds,
            end_seconds=end_seconds, count=count, frame_indices=frame_indices, roi=roi,
            tile_width=tile_width, center_seconds=center_seconds,
            previous_frame_indices=previous_frame_indices,
            overview_spacing_seconds=overview_spacing_seconds)
        content = []
        batch_ids = []
        for metadata, jpeg in pages:
            metadata = evidence.register(video_path, "video_frames", metadata, jpeg)
            batch_ids.append(metadata["inspection_id"])
            content.extend([json.dumps(metadata), Image(data=jpeg, format="jpeg")])
        evidence.mark_batch(video_path, batch_ids)
        return content

    @server.tool(structured_output=False)
    def video_periodicity(video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
                          sample_fps: float = 4, roi: list[int] | None = None,
                          min_period_seconds: float = 1, max_period_seconds: float | None = None,
                          phases: int = 4) -> list:
        """Detect whether the VIEW recurs (rotating/moving camera, laps, loops) and align cycles.

        Samples low-resolution frames (0.5..10 fps), removes static content, and finds
        peaks in frame similarity versus time lag. Returns up to three period candidates
        with a robust score and a verdict (clear/weak/none). For clear or weak periods,
        returns a sheet with one row per cycle and one column per phase (2..8): each
        column shows the same view on successive passes; roi crops only the tiles.
        Use it before counting things passed or revisited repeatedly: apply ONE criterion
        to every cycle, and check partial cycles at the clip edges. A recurring view is
        not a recurring event; verify tiles and inspect between samples where needed.
        The sheet has an inspection_id usable in record_observation.
        """
        from periodicity import inspect_periodicity

        metadata, jpeg = inspect_periodicity(inspector, video_path, start_seconds, end_seconds,
            sample_fps, roi, min_period_seconds, max_period_seconds, phases)
        if jpeg is None:
            return [json.dumps(metadata)]
        metadata = evidence.register(video_path, 'video_periodicity', metadata, jpeg)
        return [json.dumps(metadata), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def video_motion_candidates(video_path: str, start_frame: int = 0, frame_count: int = 24,
                                roi: list[int] | None = None, max_candidates: int = 8,
                                min_area: int = 3, max_area: int = 300, max_step: float = 35) -> list:
        """Propose moving-region tracks with overviews AND magnified seed previews.

        Uses 5..48 consecutive frames at original resolution, background alignment,
        three-frame differences and trajectory association. ROI is source-pixel
        [left, top, right, bottom]; crop <=1920*1080 pixels. min/max_area are blob
        areas (1..2000 pixels), max_step is association tolerance (1..100 pixels).
        At most 12 candidates. M1 etc. are local hypotheses, NOT verified objects.
        Every returned candidate has three consecutive CLEAN/marked seed crops,
        including lower-ranked candidates. Review every page; ranking is not identity.
        Call video_motion_inspect for a promising candidate before accepting its seed.
        Candidate seed.frame_index and seed.point_xy are original source coordinates,
        usable as sam3_submit(prompt_frame=seed.frame_index, point_xy=seed.point_xy).
        Inspect the clean images and choose the candidate yourself; this tool does not run SAM3.
        """
        metadata, images = motion_candidates(inspector, video_path, start_frame, frame_count,
                                              roi, max_candidates, min_area, max_area, max_step)
        metadata["motion_report_id"] = motion_reports.register(metadata)
        metadata["next_action"] = (
            "Review ALL seed-preview pages, CLEAN before marked. Select a promising candidate and "
            "call video_motion_inspect with this motion_report_id and its candidate_id now. "
            "M1 is a motion rank, not a target verdict; lower-ranked candidates may fit your target. "
            "If no candidate fits, narrow the ROI to exclude observed distractors or change the window "
            "and generate another report. After inspection, submit credible geometry to sam3_submit "
            "as a hypothesis to verify, not as an already-proven identity.")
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
        video_path = metadata["submit_arguments"]["video_path"]
        metadata = evidence.register(video_path, "video_motion_inspect", metadata, jpeg)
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
                metadata = evidence.register(request["video_path"], "sam3_seed_inspection", metadata, jpeg)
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
        its results_path. Identical requests reuse cache. There is no per-session call-count limit.
        When VR_SAM3_WAIT_SECONDS is enabled, this call blocks until completion/failure
        or its wait budget expires. Await the response; do not detach it or finalize
        while it runs. No object targets are chosen automatically.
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
        if blocking_seconds and result["status"] in {"queued", "running", "unknown"}:
            origin = result.get("seed_origin")
            result = jobs.wait_for_result(result["request_id"], blocking_seconds)
            if origin is not None:
                result["seed_origin"] = origin
        return job_response(result)

    @server.tool(structured_output=False)
    def sam3_status(request_id: str, wait_seconds: float = 0) -> list:
        """Check a request from sam3_submit; optionally wait up to 30 seconds.

        On completion, stages isolated result copies into this workspace and returns
        results_path for sam3_tracks. The first completed point request also returns
        paired source/mask images near its seed. These images do not certify identity.
        In blocking mode it waits for completion/failure up to the configured wait
        budget regardless of wait_seconds. queued/running/unknown are not usable results.
        No new job is submitted. Persistent jobs survive the evaluation's workdir cleanup.
        """
        result = jobs.status(request_id, wait_seconds)
        if blocking_seconds and result["status"] in {"queued", "running", "unknown"}:
            result = jobs.wait_for_result(request_id, blocking_seconds)
        return job_response(result)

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
        Reject wrong-object tracks. Choose source inspection or, if useful for a
        specific uncertainty, a geometric retry. Text labels do not establish identity.
        """
        metadata, jpeg = inspect_track(inspector, video_path, results_path, track_id,
                                        frame_indices, roi, zoom)
        metadata = evidence.register(video_path, "sam3_inspect", metadata, jpeg)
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

    from v2_tools import register_tools
    register_tools(server, inspector, evidence)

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
