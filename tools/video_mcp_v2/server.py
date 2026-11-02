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


def create_server(workspace: Path, timeout: float = 30, max_duration: float | None = None) -> FastMCP:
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
        "Video inspection tools for the file in this workspace." if os.environ.get("VR_MINIMAL_GUIDANCE") == "1" else
        VIDEO_TOOLS_INTRO +
        "Frame indices are zero-based and timestamps are seconds since its first frame. "
        "If you choose tracking, submission starts or reuses a Slurm GPU job. "
        + wait_guidance +
        "Tool availability is not a requirement to submit jobs.\n"
        + TRACKING_GUIDANCE
    ))
    # Other packages that build on this server (expanded answering) reuse the same SAM3 job state.
    server.sam3_jobs, server.sam3_wait_seconds = jobs, blocking_seconds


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
    def video_dense_scan(video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
                         fps: float = 12, roi: list[int] | None = None, page: int = 0) -> list:
        """Scan an interval as numbered contact sheets: 24 consecutive samples per page (6x4),
        each tile labelled with frame and time. At the default 12 fps a page covers 2 s, so a
        quick action or a run of them appears whole with its build-up and return. For counting
        actions, start here over the WHOLE interval (every page), list candidates, then zoom.
        roi crops (source pixels) to the region of action; fps 4..30. Registered inspection_id.
        """
        from dense_scan import dense_scan

        summary, metadata, jpeg = dense_scan(inspector, video_path, start_seconds, end_seconds, fps, roi, page)
        metadata = evidence.register(video_path, 'video_dense_scan', metadata, jpeg)
        return [json.dumps(dict(summary, inspection_id=metadata['inspection_id'])), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def video_settled_steps(video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
                            fps: float = 4, results_path: str | None = None, track_ids: list[str] | None = None,
                            roi: list[int] | None = None, page: int = 0) -> list:
        """Count discrete changes to ONE object as steps between its settled states.

        Samples the object at fps (2..4, default 4; higher rates split one action into
        several steps) using its SAM3 track (results_path,
        optional track_ids; preferred) or a fixed roi, skips samples where it is moving,
        aligns each pair of consecutive settled samples and measures how much of the
        object changed colour. Steps without measurable change are set aside (listed on
        page 0 for spot checks); every changed step S001.. is shown as a large
        before/after pair, 8 per page, with the changed area outlined. Give each step a
        verdict with video_settled_steps_review: one change, several, a whole-object
        reorientation (same pattern seen from elsewhere: not an action), no change, or
        unclear. Use ONE analysis over the whole counting interval. The page has an
        inspection_id.
        """
        from settled_steps import inspect_settled_steps

        summary, metadata, jpeg = inspect_settled_steps(inspector, video_path, start_seconds, end_seconds, fps,
                                                        results_path, track_ids, roi, page)
        if jpeg is None:
            return [json.dumps(summary)]
        metadata = evidence.register(video_path, 'video_settled_steps', metadata, jpeg)
        return [json.dumps(dict(summary, inspection_id=metadata['inspection_id'])), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def video_contact_sheet(video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
                            fps: float = 4, results_path: str | None = None, track_ids: list[str] | None = None,
                            roi: list[int] | None = None, page: int = 0) -> list:
        """Dense time-ordered contact sheet of ONE object, for counting rapid discrete changes.

        Samples the interval at fps (1..15, default 4) and crops every tile with one fixed
        box: the object's SAM3 track over the interval (results_path, optional track_ids)
        or a fixed roi. 48 numbered tiles per page with timestamps; later pages begin with
        the previous page's last frame as a grey "prev" tile. Orange "~" tiles catch the
        object moving (a change in progress). Count changes between consecutive SETTLED
        tiles: one change spread over several tiles is one change, and a mid-change tile
        (flagged or not) is not a separate change. Record each page with
        video_contact_sheet_review. Changes faster than the sampling interval can fall
        between tiles: raise fps or narrow the interval where a difference is ambiguous.
        The sheet has an inspection_id.
        """
        from contact_sheet import inspect_contact_sheet

        summary, metadata, jpeg = inspect_contact_sheet(inspector, video_path, start_seconds, end_seconds, fps,
            roi, results_path, track_ids, page)
        metadata = evidence.register(video_path, 'video_contact_sheet', metadata, jpeg)
        return [json.dumps(dict(summary, inspection_id=metadata['inspection_id'])), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def video_event_strips(video_path: str, events: list[dict], roi: list[int] | None = None,
                           margin_seconds: float = 0.15, frames_per_event: int = 8, motion_onset: bool = False,
                           page: int = 0) -> list:
        """Dense strips for BRIEF events (a flip, hit, touch, release, swap): one row per event
        window, sampled up to the native frame rate across that window plus margin_seconds
        before and after, so each event's start, middle and end are visible. events lists
        windows [{"start_seconds": s, "end_seconds": e}] (1..60, each <= 10 s), e.g. candidates
        from your table or from video_change_events. roi crops to the region of action.
        frames_per_event 4..12. Six events per page. Decide every event from its OWN row
        (did it happen, which way, who or what), then record each with video_event_review.
        motion_onset adds a rough hint of which half the motion starts in; it is often wrong
        (hands, camera motion) and never decides an event. Returns an inspection_id.
        """
        from event_strips import inspect_event_strips

        summary, metadata, jpeg = inspect_event_strips(inspector, video_path, events, roi, margin_seconds,
            frames_per_event, motion_onset, page)
        metadata = evidence.register(video_path, 'video_event_strips', metadata, jpeg)
        return [json.dumps(dict(summary, inspection_id=metadata['inspection_id'])), Image(data=jpeg, format='jpeg')]

    @server.tool()
    def video_event_review(strips_id: str, verdicts: list[dict], revision_reason: str = '') -> dict:
        """Record one verdict per event of a video_event_strips run: {event: "E01", decision:
        "include"|"exclude", label: short category such as a direction or identity, note: what
        that event's own strip shows, inspection_id: the strips page that showed it}. Returns
        tallies per label among included events and the events not yet reviewed; changing a
        recorded verdict needs revision_reason. Compute the answer from the tallies.
        """
        from event_strips import review_event_strips

        return review_event_strips(evidence, inspector.workspace, strips_id, verdicts, revision_reason)

    @server.tool(structured_output=False)
    def video_follow_sheet(video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
                           fps: float = 6, results_path: str | None = None, track_ids: list[str] | None = None,
                           point_xy: list[float] | None = None, point_seconds: float | None = None,
                           box: int | None = None, zoom: float | None = None, page: int = 0) -> list:
        """Zoom sheet that FOLLOWS one moving subject: each tile is cropped around the subject's
        position in that frame and magnified, so small actions of a small or moving subject
        (a far player's stroke, a hand on an object, which horse is where) become visible.

        Follow either a SAM3 track (results_path, optional track_ids) or a point: point_xy on the
        subject at point_seconds (default start_seconds), with box = template size in source pixels
        (default 64; about the subject's size). Point following checks every frame against the
        subject's original appearance; tiles where it is uncertain are flagged orange "?", and after
        a cut or loss tiles show "no position". When the subject crosses a LOOK-ALIKE, the track
        forks and the sheet shows one lane per continuation (A, B, ...): decide which lane is the
        subject from its distinguishing features (cap or shirt colour, number, markings). In SAM3
        mode, crossings lists moments where the subject overlapped another tracked object or was
        partly hidden, and later tiles are flagged until you confirm its identity. zoom fixes the
        magnification (default: the crop is 1.6x the subject size). fps 1..15, 24 tiles per page,
        at most 240 tiles. Returns an inspection_id; each tile's roi/magnification is in the metadata.
        """
        from follow_sheet import inspect_follow_sheet

        summary, metadata, jpeg = inspect_follow_sheet(inspector, video_path, start_seconds, end_seconds, fps,
            results_path, track_ids, point_xy, point_seconds, box, zoom, page)
        metadata = evidence.register(video_path, 'video_follow_sheet', metadata, jpeg)
        return [json.dumps(dict(summary, inspection_id=metadata['inspection_id'])), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def video_contact_view(video_path: str, object_points: list[list[float]], results_path: str | None = None,
                           track_ids: list[str] | None = None, frame: int | None = None, span: int = 5,
                           box: int = 96, zoom: int = 4) -> list:
        """Find where an object's motion changes and show which bodies are at it then.

        object_points: [[frame_index, x, y], ...] source-pixel positions of ONE object (a
        ball, puck, tool...) from any track or model output (e.g. external_model_query),
        at least 3 frames. The frame with the largest velocity change is the contact
        candidate (or pass frame=). Returns 2*span+1 consecutive native frames around it,
        zoomed with one fixed box (box source pixels, zoom 2..6), the object circled and
        SAM3 track outlines drawn (results_path, optional track_ids), plus each track's
        pixel distance to the object at the contact frame +/-2 and alternative change
        frames. Attribute the contact to the body at the object where its course changes,
        then follow that body before and after. The sheet has an inspection_id.
        """
        from contact_view import inspect_contact_view

        points = [[int(p[0]), p[1], p[2]] if len(p) == 3 else p for p in object_points]
        summary, metadata, jpeg = inspect_contact_view(inspector, video_path, points, results_path, track_ids,
                                                       frame, span, box, zoom)
        metadata = evidence.register(video_path, 'video_contact_view', metadata, jpeg)
        return [json.dumps(dict(summary, inspection_id=metadata['inspection_id'])), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def video_change_events(video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
                            results_path: str | None = None, track_ids: list[str] | None = None,
                            roi: list[int] | None = None, sensitivity: str = 'high',
                            min_gap_seconds: float = 0.2, page: int = 0) -> list:
        """Propose discrete change events on ONE object, in time order, with before/after views.

        Measures optical flow inside the object that its own overall motion does not
        explain (a part turns, flips, opens or moves), and splits the interval into
        numbered candidates C001, C002, ... at bursts of that motion. Region: a complete
        SAM3 result (results_path, optional track_ids; occluding hands are outside the
        mask) or a fixed roi [left, top, right, bottom]; prefer SAM3 masks. sensitivity
        high/medium/low; high over-proposes so that real changes are rarely missed.
        Returns the candidate list and a motion plot (page 0), then a sheet of 12
        before/after pairs per page (same crop per pair; registered inspection_id).
        Use it to LOCATE spans where the object may change, not to count: candidates are
        over-proposed, one change can make two bursts (so a "before" view may be
        mid-change), and regrips or whole-object moves also burst. Count actions on an
        object with video_contact_sheet, comparing settled states. Analysis is cached;
        later pages are fast.
        """
        from change_events import inspect_change_events

        summary, plot, metadata, jpeg = inspect_change_events(inspector, video_path, start_seconds, end_seconds,
            results_path, track_ids, roi, sensitivity, min_gap_seconds, page)
        content = [json.dumps(summary)]
        if plot is not None:
            content.append(Image(data=plot, format='jpeg'))
        if jpeg is not None:
            metadata = evidence.register(video_path, 'video_change_events', metadata, jpeg)
            content.extend([json.dumps(metadata), Image(data=jpeg, format='jpeg')])
        return content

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
    parser.add_argument("--max-duration", type=float, default=None, help="seconds; default unlimited")
    args = parser.parse_args()
    if args.timeout <= 0 or (args.max_duration is not None and args.max_duration <= 0):
        parser.error("timeout and max-duration must be positive")
    create_server(args.workspace, args.timeout, args.max_duration).run(transport="stdio")
