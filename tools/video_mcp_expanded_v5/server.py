"""Final answering tools: v2 source/SAM3/D4RT tools plus acquired model predictions."""
import argparse
import json
import os
from pathlib import Path
import shared
from mcp.server.fastmcp import Image
from external_results import ExternalModels
from reruns import ExternalReruns


def create_server(workspace, timeout=30, max_duration=None):
    server = shared.load('server').create_server(workspace, timeout, max_duration)
    # Model selection/setup is upstream; prepared adapters can rerun during QA.
    for name in ('specialist_search','specialist_card','specialist_download','specialist_submit',
                 'specialist_status','specialist_results','model_repository_search','model_repository_files',
                 'model_repository_read','model_repository_follow','model_builder_submit',
                 'model_builder_status','model_builder_results'):
        server.remove_tool(name)
    external = ExternalModels(workspace)
    reruns = ExternalReruns(workspace)

    @server.tool()
    def external_model_catalog(video_path: str) -> dict:
        """List selected external models, exact checkpoints, coverage, validation and blockers."""
        return external.catalog(video_path)

    @server.tool()
    def external_model_query(video_path: str, model_id: str, start_frame: int = 0,
        end_frame: int | None = None, offset: int = 0, limit: int = 30) -> dict:
        """Read up to 100 predictions for a source-frame interval; follow next_offset.
        Predictions are hypotheses. This does not create evidence or interpolate missing frames.
        """
        return external.query(video_path, model_id, start_frame, end_frame, offset, limit)

    @server.tool(structured_output=False)
    def external_model_inspect(video_path: str, model_id: str, frame_indices: list[int],
        roi: list[int] | None = None, zoom: float = 2) -> list:
        """Show 1..8 frames clean beside the same frames with the model's predictions drawn,
        plus the prediction JSON. roi crops (source pixels); zoom magnifies. Returns
        inspection_ids usable in record_observation and the existing event/evidence ledger.
        Judge each drawn prediction against the clean panel: explain visible support,
        disagreement, occlusion and model limitations; proximity alone is not a contact.
        """
        return [item for metadata,jpeg in external.inspect(video_path, model_id, frame_indices, roi, zoom)
                for item in (json.dumps(metadata), Image(data=jpeg, format='jpeg'))]
    from events import EventLedger
    import actor_actions
    events = EventLedger(external.inspector, external.evidence)

    @server.tool(structured_output=False)
    def external_model_actor_series(video_path: str, model_id: str, point_xy: list[float] | None = None,
                                    point_frame: int | None = None, results_path: str | None = None,
                                    track_id: str | None = None, start_frame: int | None = None,
                                    end_frame: int | None = None) -> list:
        """START HERE to count actions by ONE person (strikes, throws, touches, steps) when a
        pose model (COCO skeletons) is available. Identify the person by a point on their body
        (point_xy [x,y] in source pixels at point_frame, where they are clearly separate from
        others); SAM3 then tracks them (about 1-2 minutes) - or pass an existing SAM3
        results_path and track_id. Each frame's skeleton is bound to that person's mask, so the
        pose model's own ids (which switch between bodies), merged boxes and left/right swaps
        do not matter; frames where the model missed the person's wrists become gap candidates
        instead of silent omissions. Returns a plot of wrist reach toward the nearest other
        person over the interval and candidates: peaks (a window can hold several quick
        actions, or none) and gaps. Review every candidate with external_model_actor_sheet and
        external_model_actor_review; use frame inspection to check candidates, not to replace them.
        """
        if (point_xy is None) == (results_path is None):
            raise ValueError('Give point_xy with point_frame (SAM3 is run for you), or results_path with track_id')
        if point_xy is not None:
            if point_frame is None:
                raise ValueError('point_xy needs point_frame')
            job = server.sam3_jobs.submit(video_path, None, point_xy, point_frame, 'actor', None, 0.5)
            if job['status'] in {'queued', 'running', 'unknown', 'building'}:
                job = server.sam3_jobs.wait_for_result(job['request_id'], max(server.sam3_wait_seconds, 1800))
            if job['status'] != 'complete' or not job.get('results_path'):
                return [json.dumps(dict(sam3=job, next_action='SAM3 has not completed. Wait with sam3_status, then call '
                                        'this tool with its results_path and track_id.'))]
            results_path = job['results_path']
            manifest = json.loads((Path(workspace) / results_path / 'manifest.json').read_text())
            tracks = [t['track_id'] for t in manifest.get('tracks', []) if t.get('track_id')]
            if not tracks:
                raise ValueError('SAM3 found no object at that point; choose a point on the person\'s torso')
            track_id = tracks[0]
        elif not track_id:
            raise ValueError('results_path needs track_id (from sam3_tracks)')
        summary, metadata, png = actor_actions.series(external.inspector, video_path, model_id,
            external.skeletons(video_path, model_id), results_path, track_id, start_frame, end_frame)
        metadata = external.evidence.register(video_path, 'external_model_actor_series', metadata, png)
        summary.update(inspection_id=metadata['inspection_id'], results_path=results_path)
        return [json.dumps(summary), Image(data=png, format='png')]

    @server.tool(structured_output=False)
    def external_model_actor_sheet(video_path: str, model_id: str, analysis_id: str, candidate_id: str,
                                   other_tracks: list[dict] | None = None) -> list:
        """One candidate from external_model_actor_series as dense tiles (~20 fps) in the identity
        view: the person tinted orange, other people you have SAM3 tracks for tinted in cool
        colours (other_tracks: [{results_path, track_id, label}], e.g. the opponent), every pose
        skeleton white, reach peaks marked. Returns a registered inspection_id for the review.
        """
        summary, metadata, jpeg = actor_actions.sheet(external.inspector, video_path, analysis_id, candidate_id,
                                                      external.skeletons(video_path, model_id), other_tracks)
        metadata = external.evidence.register(video_path, 'external_model_actor_sheet', metadata, jpeg)
        summary['inspection_id'] = metadata['inspection_id']
        return [json.dumps(summary), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def external_model_identity_view(video_path: str, model_id: str, tracks: list[dict], start_frame: int,
                                     end_frame: int, fps: float = 15) -> list:
        """Who moves which limb: frames of a window (up to 24 tiles, fps 2..30) with each SAM3 track
        tinted and labelled (tracks: 1..4 of {results_path, track_id, label}; the first is orange,
        the rest blue/green/purple/yellow) and the pose model's skeletons drawn in white on top.
        Use it wherever people overlap or act at the same moment. Registered inspection_id.
        """
        summary, metadata, jpeg = actor_actions.identity_view(external.inspector, video_path, tracks,
            external.skeletons(video_path, model_id), start_frame, end_frame, fps)
        metadata = external.evidence.register(video_path, 'external_model_identity_view', metadata, jpeg)
        summary['inspection_id'] = metadata['inspection_id']
        return [json.dumps(summary), Image(data=jpeg, format='jpeg')]

    @server.tool()
    def external_model_actor_review(video_path: str, analysis_id: str, inspection_id: str, verdicts: list[dict],
                                    actor: str, action: str, revision_reason: str = '') -> dict:
        """Verdicts for candidates shown on an external_model_actor_sheet inspection:
        {candidate_id, verdict: actions (with count 1..10) | none | other_person | unclear, note}.
        Each becomes an observation plus event rows (actor, action) in the event ledger; returns
        the running count and unreviewed candidates. Revisions need revision_reason.
        """
        return actor_actions.review(events, video_path, analysis_id, inspection_id, verdicts, actor, action,
                                    revision_reason)

    @server.tool()
    def external_model_submit(video_path: str, model_id: str, start_frame: int, end_frame: int,
        frame_step: int = 1, span_reason: str = '') -> dict:
        """Rerun a prepared specialized model on a source-frame interval (host GPU first, else Slurm).
        start_frame/end_frame are required: run the span this question needs, not the whole video by
        default. A run of more than 300 processed frames needs span_reason
        (why that much is needed). Reuses its checkpoint, adapter and environment; no downloads or installation.
        Select a model with rerun_available in the catalog. Identical requests reuse
        saved jobs/results. Poll external_model_status; completed runs return a new
        model_id for external_model_query/inspect. No ROI or adapter changes here.
        """
        return reruns.submit(video_path,model_id,start_frame,end_frame,frame_step,span_reason)

    @server.tool()
    def external_model_status(video_path: str, request_id: str, wait_seconds: float | None = None) -> dict:
        """Wait for a specialized-model rerun; never resubmits. Use 0 for a snapshot
        or omit for the configured blocking wait (six hours in the full pipeline).
        Explicit waits may not exceed VR_EXTERNAL_WAIT_SECONDS. Complete
        results return a model_id for query/inspect; queued jobs are not failures.
        """
        return reruns.status(video_path,request_id,wait_seconds)

    @server.tool()
    def external_model_withdraw(video_path: str, request_id: str, reason: str) -> dict:
        """Set aside a rerun you started that has not finished (e.g. it stays queued), with a concrete reason: what
        you will rely on instead, or why its result is not needed. The evidence audit then stops waiting for it and its
        outputs are never used. Prefer waiting (external_model_status) when the result would decide the answer."""
        return reruns.withdraw(video_path, request_id, reason)

    @server.tool()
    def external_model_logs(video_path: str, request_id: str, tail_bytes: int = 8000) -> dict:
        """Read bounded local-GPU/Slurm logs for this question's specialized-model rerun."""
        return reruns.logs(video_path,request_id,tail_bytes)

    # v4: exact-frame segments, so the heavy tools (SAM3, D4RT) run on long videos within their 600 s caps.
    from segments import cut_segment

    @server.tool()
    def video_segment(video_path: str, start_frame: int, end_frame: int) -> dict:
        """Cut source frames start_frame..end_frame (inclusive, at most 600 s) into a new video in this workspace.
        SAM3 and D4RT track a whole video and refuse videos longer than 600 s: on a longer video, cut the span
        you need and run them on the returned segment_path. Segment frame i is source frame start_frame + i;
        convert back before recording observations on the source video. Identical requests reuse the segment."""
        return cut_segment(external.inspector, video_path, start_frame, end_frame)

    # v4: tools the build stage built and validated for this question, callable on any span.
    from built_tools import BuiltTools
    built = BuiltTools(workspace, external.inspector, external.evidence)

    @server.tool()
    def built_tool_list(video_path: str) -> dict:
        """Tools built and validated for this question: what each computes, how to call it (parameters, specialist
        inputs it needs), its validation and limitations, and specs that could not be built."""
        external.evidence.source(video_path)
        return built.list()

    @server.tool()
    def built_tool_run(video_path: str, tool_id: str, start_frame: int | None = None, end_frame: int | None = None,
                       params: dict | None = None, inputs: list[dict] | None = None) -> dict:
        """Run a built tool on a span (at most 600 s) of the question video or of a segment (video_path), with
        params overriding its defaults and inputs naming the specialist outputs it needs ({kind, results_path} or
        {kind: "external", model_id}). Returns run_id and an output summary; inspect before relying on it."""
        return built.run(video_path, tool_id, start_frame, end_frame, params, inputs)

    @server.tool()
    def built_tool_query(run_id: str, start_frame: int = 0, end_frame: int | None = None, offset: int = 0,
                         limit: int = 30, series_offset: int = 0, events_offset: int = 0) -> dict:
        """Records, series and events of a built tool run, each paged (next_offset / next_series_offset /
        next_events_offset). Values only."""
        return built.query(run_id, start_frame, end_frame, offset, limit, series_offset, events_offset)

    @server.tool(structured_output=False)
    def built_tool_inspect(run_id: str, frame_indices: list[int], roi: list[int] | None = None, zoom: float = 2) -> list:
        """1..8 frames clean beside the same frames with the run's output drawn. Returns inspection_ids usable in
        record_observation and the event ledger. Judge the drawing against the clean panel."""
        metadata, jpeg = built.inspect(run_id, frame_indices, roi, zoom)
        return [json.dumps(metadata), Image(data=jpeg, format='jpeg')]

    @server.tool()
    def built_tool_dismiss(tool_id: str, reason: str) -> dict:
        """Set a built tool aside with a concrete reason (what it does not establish here, or what frames contradict)."""
        return built.dismiss(tool_id, reason)

    # v7 (VR_ANSWER_GUIDANCE=tools): v5's answering guidance as procedures the agent asks for, not prompt text.
    import tracking_workflow
    if tracking_workflow.ANSWER_GUIDANCE == 'tools':
        for name in tracking_workflow.HIDDEN_TOOLS:
            server.remove_tool(name)
        add_procedure_tools(server, tracking_workflow.PROCEDURES)
        if tracking_workflow.PROCEDURE_SET in tracking_workflow.INSPECT_SETS:
            add_referent_tools(server, external)
    elif tracking_workflow.PROCEDURE_SET == 'planonly':   # v5/v8 answering plus a required self-written plan
        add_plan_only(server)
    elif tracking_workflow.EXTRA_PROCEDURES:   # v8 + inspect: v5's full tool set plus the new tools
        add_procedure_tools(server, tracking_workflow.EXTRA_PROCEDURES)
        add_referent_tools(server, external)
        bind_procedures_to_contract(server, tracking_workflow)
    elif tracking_workflow.MEASURE_TOOLS:   # v5/v9 + VR_MEASURE_TOOLS=1: the three measuring tools, optional, no gates
        add_referent_tools(server, external)

    return server


def _xyxy(item):
    """A box or segment as {x0, y0, x1, y1, label} from any of the shapes agents send: [x0, y0, x1, y1],
    {x0, y0, x1, y1}, {x1, y1, x2, y2}, {box | xyxy | bbox: [...]}, with label or name. (HSS-44 GPT run: about a third
    of the measuring-tool calls failed on 'x0' or 'x' only because of the shape.)"""
    if isinstance(item, (list, tuple)):
        item = dict(box=list(item))
    item = dict(item)
    label = item.get('label') or item.get('name')
    coords = next((item[k] for k in ('box', 'xyxy', 'bbox', 'line') if isinstance(item.get(k), (list, tuple))), None)
    if coords is not None:
        if len(coords) != 4:
            raise ValueError('A box or line needs four numbers [x0, y0, x1, y1]')
        x0, y0, x1, y1 = coords
    elif all(k in item for k in ('x0', 'y0', 'x1', 'y1')):
        x0, y0, x1, y1 = item['x0'], item['y0'], item['x1'], item['y1']
    elif all(k in item for k in ('x1', 'y1', 'x2', 'y2')):
        x0, y0, x1, y1 = item['x1'], item['y1'], item['x2'], item['y2']
    else:
        raise ValueError('Give each box or line as {x0, y0, x1, y1, label} in source pixels')
    out = dict(x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1))
    if label:
        out['label'] = str(label)
    return out


def _xy(item):
    """A point as {x, y, label} from {x, y}, {xy | point: [x, y]} or [x, y], with label or name."""
    if isinstance(item, (list, tuple)):
        item = dict(xy=list(item))
    item = dict(item)
    label = item.get('label') or item.get('name')
    coords = next((item[k] for k in ('xy', 'point') if isinstance(item.get(k), (list, tuple))), None)
    x, y = (coords[0], coords[1]) if coords is not None else (item.get('x'), item.get('y'))
    if x is None or y is None:
        raise ValueError('Give each point as {x, y, label} in source pixels')
    out = dict(x=float(x), y=float(y))
    if label:
        out['label'] = str(label)
    return out


def add_referent_tools(server, external):
    """v8 + inspect: close inspection, size comparison and depth (referent_view.py). Fast modes take boxes, points or
    lines on one frame (seconds); text modes run SAM3 (minutes). A successful call marks the session as measured.
    Also offered as optional tools in v5/v9 answering with VR_MEASURE_TOOLS=1 (no procedures, no gates)."""
    import referent_view
    from change_events import _decode
    inspector, evidence = external.inspector, external.evidence
    decode = lambda video, indices: _decode(video, indices, 600)
    state = server.__dict__.setdefault('v8_state', dict(kinds=[], measured=[]))

    @server.tool(structured_output=False)
    def video_referent_view(video_path: str, start_seconds: float, end_seconds: float, box: list[int] | None = None,
                            text: str | None = None, fps: float = 2) -> list:
        """Show a named object or person LARGE over a span. FAST: box=[x0, y0, x1, y1] (source pixels) gives that
        region enlarged at fps over the span (seconds). SLOWER: text (a short description) runs SAM3 (minutes),
        finds every instance in the span (at most 600 s) and returns tight crops with outlines and pixel lengths.
        Use it whenever the question names something thin, small, distant, partly hidden or at the frame edge,
        before judging its size, shape, state or identity from a full frame."""
        if box is not None:
            b = _xyxy(box)
            box, text = [int(b['x0']), int(b['y0']), int(b['x1']), int(b['y1'])], None   # box wins when both given
        if box is None and not text:
            raise ValueError('Give box=[x0, y0, x1, y1] (fast) or text (SAM3)')
        if box is not None:
            summary, sheet = referent_view.box_view(inspector, evidence, decode, video_path, box, start_seconds,
                                                    end_seconds, max(fps, 1))
            images = [sheet]
        else:
            summary, sheet, full, _ = referent_view.referent_view(server, inspector, evidence, decode, video_path,
                                                                  text, start_seconds, end_seconds, fps)
            images = [i for i in (sheet, full) if i]
        state['measured'].append('video_referent_view')
        return [json.dumps(summary)] + [Image(data=i, format='jpeg') for i in images]

    @server.tool(structured_output=False)
    def video_depth(video_path: str, seconds: float, boxes: list[dict] | None = None, points: list[dict] | None = None,
                    referents: list[str] | None = None) -> list:
        """Which things are nearer or farther from the camera at one moment. FAST (about a minute; repeat calls on the same frame are
        instant): boxes [{x0, y0, x1, y1, label}] or points [{x, y, label}] in source pixels. SLOWER: referents (1..4 short
        descriptions; SAM3 finds each). Returns each one's relative nearness (0..1 in this frame, 1 = nearest), its
        ground-contact row (lower in the image = nearer on level ground), a nearest-to-farthest order, and the frame
        beside its depth map. Use it whenever being close in the IMAGE might not mean close in the SCENE (could it
        fall onto, reach, hit, block, or be seen from). Relative, not metres: convert with known sizes."""
        boxes = [_xyxy(b) for b in boxes] if boxes else None
        points = [_xy(p) for p in points] if points else None
        summary, image = referent_view.depth_view(server, inspector, evidence, decode, video_path, seconds, referents,
                                                  points, boxes)
        state['measured'].append('video_depth')
        return [json.dumps(summary), Image(data=image, format='jpeg')]

    @server.tool(structured_output=False)
    def video_compare_extent(video_path: str, seconds: float, lines: list[dict] | None = None, first: str | None = None,
                             second: str | None = None, axis: str = 'major') -> list:
        """Compare sizes at one moment instead of eyeballing. FAST (about a minute, includes a depth check; repeat calls on the same
        frame are instant): lines [{x0, y0, x1, y1, label}] - draw a
        segment along each thing to compare (e.g. the trailer's length, the road's width); returns pixel lengths,
        the ratio first/second and each line's relative depth, with a warning when they lie at different depths.
        SLOWER: first and second as short descriptions (SAM3 masks; axis major/horizontal/vertical/first_major).
        A 2D measurement: compare things at a similar depth, or use known sizes as references."""
        if lines:
            lines = [_xyxy(l) for l in lines]
            summary, image = referent_view.line_extent(inspector, evidence, decode, video_path, seconds, lines)
        elif first and second:
            summary, image = referent_view.compare_extent(server, inspector, evidence, decode, video_path, seconds,
                                                          first, second, axis)
        else:
            raise ValueError('Give lines (fast) or both first and second (SAM3)')
        state['measured'].append('video_compare_extent')
        return [json.dumps(summary)] + ([Image(data=image, format='jpeg')] if image else [])

    import tracking_workflow
    if tracking_workflow.PROCEDURE_SET == 'inspect2':
        add_inspect2_tools(server, external, inspector, evidence, decode, state)


# inspect2: the tool each question kind must use before answering (or explain why not in measurement_note). In the
# first inspect2 runs (hss_fix6) agents never called these optional tools, so the fixes never reached the answers.
INSPECT2_REQUIRED_TOOLS = {
    'which_moment': 'video_activity_timeline',
    'state_change': 'video_activity_timeline',
    'intent': 'video_activity_timeline',
    'viewpoint': 'video_people_map',
    'motion': 'video_people_map',
}

PEOPLE_MAP_PYTHON = os.environ.get('VR_PEOPLE_MAP_PYTHON', '/scratch/gpfs/KARTHIKN/dl3533/conda/envs/vstat/bin/python')


def add_inspect2_tools(server, external, inspector, evidence, decode, state):
    """inspect2: activity timeline, people map and the hypothesis ledger (reviews/hss44_failure_modes.md)."""
    import subprocess
    import activity_timeline
    import referent_view
    hyps = state.setdefault('hypotheses', {})

    @server.tool(structured_output=False)
    def video_activity_timeline(video_path: str, start_seconds: float, end_seconds: float,
                                roi: list[int] | None = None, top: int = 4) -> list:
        """Where in a window something happens, read from EVERY frame (seconds per minute of video, CPU). Measures
        frame-to-frame change inside roi=[x0, y0, x1, y1] (source pixels; default the whole frame) after removing
        camera shift, and returns the change curve with ranked spikes, cuts and the busiest seconds, plus an every-frame
        strip around each spike. Use it for brief or repeated events (a spark, a page turned, a twist, a sway, a knock,
        a replay) and before concluding that nothing happened: samples seconds apart miss short events. Crop roi to
        the hands, object or region the question is about; inside continuous motion (a conductor's beat, walking) a
        short action shows as a busy second rather than a clean spike, so also look at busiest_seconds. It says where
        change happens, not what it is: look at the strips. At most 600 s per call."""
        summary, images = activity_timeline.activity_timeline(inspector, evidence, decode, video_path, start_seconds,
                                                              end_seconds, roi, top)
        state['measured'].append('video_activity_timeline')
        return [json.dumps(summary)] + [Image(data=i, format='jpeg') for i in images]

    @server.tool(structured_output=False)
    def video_people_map(video_path: str, start_seconds: float, end_seconds: float, fps: float = 3,
                         prompt: str = 'person') -> list:
        """Number every person (or every match of prompt, e.g. 'child', 'referee', 'dog') in a window (at most 40 s;
        about 1-2 minutes, GPU). Returns an overlay of sampled frames with numbered boxes and, per ID: when seen,
        boxes, median height in pixels, motion RELATIVE TO THE LOCAL BACKGROUND (camera pans and parallax cancel; image
        directions: right/left, up = away from camera, down = toward camera), box-height changes (bending, crouching,
        sitting, hopping) and facing from pose when the person is at least 40 px tall (otherwise unknown). Groups of
        people close together are summarised. Use it to bind the question's description of a person to one ID by
        position (check every candidate; never relax a stated attribute such as 'riding' or 'in the middle'), and to
        read walking direction or posture changes from positions over time instead of single silhouettes."""
        if not 0 < end_seconds - start_seconds <= 40:
            raise ValueError('Give a window of at most 40 s')
        source = inspector._load(video_path)
        out = inspector.workspace / 'people_map' / f'{Path(video_path).stem}_{start_seconds:.2f}_{end_seconds:.2f}_' \
                                                    f'{fps:g}_{"".join(c for c in prompt if c.isalnum())[:20]}'
        if not (out / 'people_map.json').is_file():
            out.mkdir(parents=True, exist_ok=True)
            subprocess.run([PEOPLE_MAP_PYTHON, str(Path(__file__).with_name('people_map_worker.py')), source['path'],
                            str(start_seconds), str(end_seconds), str(max(0.5, min(fps, 6))), str(out), '--prompt',
                            prompt], check=True, capture_output=True, timeout=1500,
                           env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'))
        summary = json.loads((out / 'people_map.json').read_text())
        sheet = (out / 'overlay.jpg').read_bytes()
        el = source['elapsed']
        picks = [min(range(source['frame_count']), key=lambda i: abs(el[i] - t)) for t in summary.get('overlay_times', [])]
        meta = evidence.register(video_path, 'video_people_map', dict(frames=[dict(frame_index=i, seconds=el[i])
                                                                             for i in picks]), sheet)
        summary['inspection_id'] = meta['inspection_id']
        summary['limitation'] = ('Detections can miss small or occluded people or include look-alikes; IDs can split '
                                 'when people cross or the camera pans fast. Motion is in image directions relative to '
                                 'the nearby background; convert to scene directions with landmarks.')
        state['measured'].append('video_people_map')
        return [json.dumps(summary), Image(data=sheet, format='jpeg')]

    def _new_hypothesis(statement, start_seconds, end_seconds, expected):
        hid = f'H{len(hyps) + 1}'
        hyps[hid] = dict(id=hid, statement=statement, window=[float(start_seconds), float(end_seconds)],
                         expected=expected, checks=[], status='open', finding='')
        return hyps[hid]

    state['new_hypothesis'] = _new_hypothesis
    state['load'] = inspector._load

    @server.tool()
    def record_plan(video_path: str, decision_rule: str, requirements: list[dict],
                    alternative_readings: list[str] | None = None, revision_reason: str = '') -> dict:
        """Record your plan after a brief overview, before investigating further (video tools refuse more than 6 calls
        without it). decision_rule: what observation decides the answer, in the question's own terms (what "main",
        "first", "after", "can see" means here); not stricter than the wording. requirements: 1-5 items
        {needed: the specific fact, state, time, order, direction or identity to establish, in visual terms;
        how: how you will establish it (where and when to look, at what rate or crop, which tool or measurement, how
        you will find every candidate rather than the first)}. alternative_readings: other ways to read the question
        or the scene that would change the answer. Do not guess the answer here. Revise later with revision_reason."""
        if not 1 <= len(requirements or []) <= 5:
            raise ValueError('Give 1-5 requirements, each {needed, how}')
        clean = []
        for r in requirements:
            needed, how = str(r.get('needed', '')).strip(), str(r.get('how', '')).strip()
            if len(needed) < 15 or len(how) < 25:
                raise ValueError('Each requirement needs a concrete "needed" (what to establish) and "how" (where, '
                                 'when and how you will look); one-word entries are not a plan')
            clean.append(dict(needed=needed, how=how))
        if len(decision_rule.strip()) < 25:
            raise ValueError('decision_rule must say what observation decides the answer, in the question\'s terms')
        if state.get('plan') and not revision_reason.strip():
            raise ValueError('A plan exists; give revision_reason to revise it')
        state['plan'] = dict(decision_rule=decision_rule.strip(), requirements=clean,
                             alternative_readings=list(alternative_readings or []),
                             revisions=state.get('plan', {}).get('revisions', 0) + (1 if state.get('plan') else 0))
        return dict(state['plan'], next_step='Carry out each requirement; record alternative readings and candidate '
                    'explanations with record_hypothesis; revise the plan when the frames contradict it.')

    @server.tool()
    def record_hypothesis(video_path: str, statement: str, start_seconds: float, end_seconds: float,
                          if_true_you_would_see: str) -> dict:
        """Record a candidate explanation, cause, referent, moment or answer as soon as you think of it, including
        unlikely ones, with the window where it would be visible and what you would see if it were true. It stays
        open until resolve_hypothesis; a rejection needs check_hypothesis on its window first. Returns its id."""
        if end_seconds <= start_seconds:
            raise ValueError('end_seconds must be after start_seconds')
        return dict(_new_hypothesis(statement, start_seconds, end_seconds, if_true_you_would_see),
                    next_step='check_hypothesis on this window before rejecting it')

    @server.tool(structured_output=False)
    def check_hypothesis(video_path: str, hypothesis_id: str, start_seconds: float | None = None,
                         end_seconds: float | None = None, box: list[int] | None = None) -> list:
        """Look at a hypothesis's window at full rate: up to 6 s, a strip of frames at 8 fps or more (every frame for
        windows up to 3 s), cropped to box=[x0, y0, x1, y1] if given (crop to the hands, object or person: small
        details need it). For longer windows it returns an activity timeline of the window first; check its spikes
        with shorter windows. Defaults to the hypothesis's own window. Records the check on the hypothesis."""
        h = hyps.get(hypothesis_id)
        if h is None:
            raise ValueError(f'Unknown hypothesis_id; recorded: {sorted(hyps)}')
        s = h['window'][0] if start_seconds is None else float(start_seconds)
        e = h['window'][1] if end_seconds is None else float(end_seconds)
        source = inspector._load(video_path)
        W, H = source['width'], source['height']
        if e - s > 6:
            summary, images = activity_timeline.activity_timeline(inspector, evidence, decode, video_path, s, e, box)
            h['checks'].append(dict(kind='activity_timeline', window=[s, e], fps=summary['fps'], box=box))
            return [json.dumps(dict(summary, hypothesis=hypothesis_id,
                                    next_step='This window is long: check_hypothesis again on 1-6 s around the '
                                              'spikes or busiest seconds that could show it.'))] + \
                [Image(data=i, format='jpeg') for i in images]
        native = (source['frame_count'] - 1) / max(source['elapsed'][-1], 1e-6)
        fps = min(native, max(8.0, 24 / max(e - s, 1e-3)))
        summary, sheet = referent_view.box_view(inspector, evidence, decode, video_path, box or [0, 0, W, H], s, e, fps)
        used = min(fps, (summary['frames'] - 1) / max(e - s, 1e-6)) if summary['frames'] > 1 else 0
        h['checks'].append(dict(kind='strip', window=[s, e], fps=round(used, 1), box=box))
        return [json.dumps(dict(summary, hypothesis=hypothesis_id, window=[s, e], fps=round(used, 1)))] + \
            [Image(data=sheet, format='jpeg')]

    @server.tool()
    def resolve_hypothesis(hypothesis_id: str, verdict: str, finding: str) -> dict:
        """Close a hypothesis as supported, rejected or undetermined with what the frames showed. Rejected requires a
        check_hypothesis covering most of its window at 8 fps or more (or an activity timeline of it whose spikes
        were then checked)."""
        h = hyps.get(hypothesis_id)
        if h is None:
            raise ValueError(f'Unknown hypothesis_id; recorded: {sorted(hyps)}')
        if verdict not in ('supported', 'rejected', 'undetermined'):
            raise ValueError('verdict must be supported, rejected or undetermined')
        if verdict == 'rejected':
            lo, hi = h['window']
            covered = sum(max(0.0, min(hi, c['window'][1]) - max(lo, c['window'][0]))
                          for c in h['checks'] if c['kind'] == 'strip' and c['fps'] >= 7.5)
            if covered < 0.6 * (hi - lo) and covered < 4.0:
                raise ValueError(f'{hypothesis_id} has not been looked at closely: call check_hypothesis on its '
                                 f'window {h["window"]} (several calls of up to 6 s for longer windows, cropped to '
                                 'where it would show) before rejecting it. A different moment or a coarse overview '
                                 'does not test it.')
        h.update(status=verdict, finding=finding)
        return dict(h)


PLAN_INSTRUCTIONS = (
    'After a brief overview of the clip (at most 6 inspection calls), write your plan with record_plan: what decides '
    'the answer, the decision rule in the question\'s own terms (not stricter than its wording), and for each fact '
    'you must establish, how you will establish it (where and when to look, at what rate or crop, which tool or '
    'measurement, how you will find every candidate rather than the first), plus alternative readings that would '
    'change the answer. Write it from your own viewing, without guessing the answer. Video tools refuse further work '
    'until it exists, and submit_evidence_answer requires it. Then carry out the plan and revise it (revision_reason) '
    'when the frames contradict it.')


def add_plan_only(server):
    """VR_PROCEDURE_SET=planonly: v5/v8 answering unchanged plus one step - contract first, a brief overview, then a
    self-written plan in research's brief structure (record_plan), required before further looking and before
    submitting. No hypothesis ledger, new tools or tool gates. Separates "self-written plan vs research's brief" from
    "inspect2's extra machinery" (inspect2 on Video-Index q32/q58/q76 went 0/5 with good plans)."""
    st = server.__dict__.setdefault('v8_state', dict(kinds=[], measured=[]))

    @server.tool()
    def record_plan(video_path: str, decision_rule: str, requirements: list[dict],
                    alternative_readings: list[str] | None = None, revision_reason: str = '') -> dict:
        """Record your plan after a brief overview, before investigating further (video tools refuse more than 6 calls
        without it). decision_rule: what observation decides the answer, in the question's own terms; not stricter
        than the wording. requirements: 1-5 items {needed: the fact, state, time, order, direction or identity to
        establish, in visual terms; how: where and when to look, at what rate or crop, which tool or measurement, how
        you will find every candidate}. alternative_readings: other readings that would change the answer. Do not
        guess the answer here. Revise later with revision_reason."""
        if not 1 <= len(requirements or []) <= 5:
            raise ValueError('Give 1-5 requirements, each {needed, how}')
        clean = []
        for r in requirements:
            needed, how = str(r.get('needed', '')).strip(), str(r.get('how', '')).strip()
            if len(needed) < 15 or len(how) < 25:
                raise ValueError('Each requirement needs a concrete "needed" and "how"; one-word entries are not a plan')
            clean.append(dict(needed=needed, how=how))
        if len(decision_rule.strip()) < 25:
            raise ValueError('decision_rule must say what observation decides the answer, in the question\'s terms')
        if st.get('plan') and not revision_reason.strip():
            raise ValueError('A plan exists; give revision_reason to revise it')
        st['plan'] = dict(decision_rule=decision_rule.strip(), requirements=clean,
                          alternative_readings=list(alternative_readings or []))
        return dict(st['plan'], next_step='Carry out each requirement; revise the plan when the frames contradict it.')

    original = server._tool_manager.get_tool('question_contract').fn
    server.remove_tool('question_contract')

    def question_contract(video_path: str, task_kind: str, target: str, start_frame: int, end_frame: int,
                          inclusion_rule: str, boundary_rule: str, output_unit: str, decimals: int = 0,
                          ambiguity: str = '', alternatives: list[str] | None = None, revision_reason: str = '',
                          count_unit: str = 'events') -> dict:
        result = original(video_path, task_kind, target, start_frame, end_frame, inclusion_rule, boundary_rule,
                          output_unit, decimals, ambiguity, alternatives, revision_reason, count_unit)
        st['contract'] = True
        return dict(result, plan_required=PLAN_INSTRUCTIONS)

    question_contract.__doc__ = (original.__doc__ or '').rstrip() + '\n        Make it FIRST: video tools refuse until it exists.'
    server.tool()(question_contract)

    original_submit = server._tool_manager.get_tool('submit_evidence_answer').fn
    server.remove_tool('submit_evidence_answer')

    def submit_evidence_answer(video_path: str, derivation: str, coverage: str, operation: str = 'manual',
                               event_ids: list[str] | None = None, answer: str | None = None,
                               observation_ids: list[str] | None = None, confidence: str = 'low',
                               unresolved_event_ids: list[str] | None = None, no_further_check_reason: str = '',
                               revision_reason: str = '', alternate_answers: list[dict] | None = None,
                               count_summary: dict | None = None, answer_option: str | None = None,
                               option_text: str = '') -> dict:
        if not st.get('plan'):
            raise ValueError('Record your plan with record_plan first, then answer from what the plan established.')
        return original_submit(video_path, derivation, coverage, operation, event_ids, answer, observation_ids,
                               confidence, unresolved_event_ids, no_further_check_reason, revision_reason,
                               alternate_answers, count_summary, answer_option, option_text)

    submit_evidence_answer.__doc__ = (original_submit.__doc__ or '').rstrip() + '\n        Requires record_plan first.'
    server.tool()(submit_evidence_answer)

    allowed = {'video_info', 'question_contract', 'evidence_timeline'}
    plan_free = {'record_plan', 'record_observation', 'resolve_event_candidate', 'built_tool_list',
                 'external_model_catalog', 'submit_evidence_answer'}
    for tool in list(server._tool_manager.list_tools()):
        if tool.name in allowed or tool.name.startswith('procedure_'):
            continue
        inner = tool.fn

        def gated(*args, _inner=inner, _name=tool.name, **kwargs):
            if not st.get('contract'):
                raise ValueError(f'Call question_contract before {_name}. Only video_info is available before it.')
            if _name not in plan_free and not st.get('plan'):
                st['pre_plan_calls'] = st.get('pre_plan_calls', 0) + 1
                if st['pre_plan_calls'] > 6:
                    raise ValueError('Record your plan with record_plan before investigating further. ' + PLAN_INSTRUCTIONS)
            return _inner(*args, **kwargs)
        tool.fn = gated


def bind_procedures_to_contract(server, tw):
    """v8 + inspect: question_contract additionally requires question_kinds and returns the matching procedures."""
    original = server._tool_manager.get_tool('question_contract').fn
    server.remove_tool('question_contract')
    kinds_doc = '; '.join(f'{k} = {d}' for k, (_, d) in tw.QUESTION_KINDS.items())

    def question_contract(video_path: str, task_kind: str, target: str, start_frame: int, end_frame: int,
                          inclusion_rule: str, boundary_rule: str, output_unit: str, question_kinds: list[str],
                          decimals: int = 0, ambiguity: str = '', alternatives: list[str] | None = None,
                          revision_reason: str = '', count_unit: str = 'events') -> dict:
        unknown = [k for k in question_kinds if k not in tw.QUESTION_KINDS]
        if not question_kinds or unknown:
            raise ValueError('question_kinds must list one or more of: ' + ', '.join(tw.QUESTION_KINDS)
                             + (f' (unknown: {unknown})' if unknown else ''))
        result = original(video_path, task_kind, target, start_frame, end_frame, inclusion_rule, boundary_rule,
                          output_unit, decimals, ambiguity, alternatives, revision_reason, count_unit)
        procedures, notes = {}, []
        st = server.__dict__.setdefault('v8_state', dict(kinds=[], measured=[]))
        if 'hypotheses' in tw.EXTRA_PROCEDURES:          # inspect2: always, and the contract's alternatives open
            procedures['procedure_measurement_plan'] = tw.EXTRA_PROCEDURES['measurement_plan']
            procedures['procedure_hypotheses'] = tw.EXTRA_PROCEDURES['hypotheses']
            make = st.get('new_hypothesis')
            if make and alternatives:
                known = {h['statement'] for h in st.get('hypotheses', {}).values()}
                el = st['load'](video_path)['elapsed']
                s_t = el[max(0, min(start_frame, len(el) - 1))]
                e_t = el[max(0, min(max(end_frame, start_frame + 1), len(el) - 1))]
                for alt in alternatives:
                    if alt not in known:
                        make(alt, s_t, max(e_t, s_t + 0.5), 'stated as an alternative in question_contract')
        for kind in question_kinds:
            name = tw.QUESTION_KINDS[kind][0]
            if name in tw.EXTRA_PROCEDURES:
                procedures['procedure_' + name] = tw.EXTRA_PROCEDURES[name]
            elif name:
                notes.append(f'{kind}: follow the {name.replace("_", " ")} guidance in your instructions.')
        server.__dict__.setdefault('v8_state', dict(kinds=[], measured=[]))['kinds'] = list(question_kinds)
        result = dict(result, question_kinds=question_kinds, procedures_to_follow=procedures)
        if st.get('hypotheses'):
            result['open_hypotheses'] = [dict(id=h['id'], statement=h['statement'], window=h['window'])
                                         for h in st['hypotheses'].values() if h['status'] == 'open']
        if 'hypotheses' in tw.EXTRA_PROCEDURES:
            req = {k: v for k, v in INSPECT2_REQUIRED_TOOLS.items() if k in question_kinds}
            result['plan_required'] = ('After a brief overview (at most 6 inspection calls), call record_plan; video '
                                       'tools refuse further work until it exists, and submit requires it.')
            if req:
                result['required_before_answer'] = (
                    'submit_evidence_answer will require: ' + '; '.join(f'{k} -> {v}' for k, v in req.items())
                    + ('; intent -> the asked-about action located (a supported hypothesis checked with '
                       'check_hypothesis)' if 'intent' in question_kinds else '')
                    + '. Run them early: they decide where to look.')
        if 'viewpoint' in question_kinds:
            result['measurement_required'] = ('This is a viewpoint question: before submit_evidence_answer, place the '
                                              'observer and target with video_people_map (and video_depth for what '
                                              'lies between them).')
        if 'spatial' in question_kinds:
            result['measurement_required'] = ('This is a spatial question: before submit_evidence_answer, measure with '
                                              'video_depth, video_compare_extent or video_referent_view (fast modes '
                                              'take boxes, points or lines: about a minute, no SAM3).')
        if notes:
            result['guidance_notes'] = notes
        if procedures:
            result['next_step'] = ('Follow these procedures while you investigate, together with the evidence '
                                   'workflow; your answer must be consistent with what they ask you to check.')
        return result

    question_contract.__doc__ = ((original.__doc__ or '').rstrip() + '\n        question_kinds (required): every kind '
                                 'that applies - ' + kinds_doc + '. The result includes the matching procedures '
                                 'to follow.')
    server.tool()(question_contract)

    if 'hypotheses' in tw.EXTRA_PROCEDURES:
        # inspect2: contract first. In q193 the agent investigated for 3/4 of its run, settled on an answer, and only
        # then called question_contract, so the procedures (describe actions before naming an activity, record every
        # hypothesis) arrived after the decision. Every inspection tool now refuses until the contract exists.
        allowed = {'video_info', 'question_contract', 'evidence_timeline'}
        # Bookkeeping tools do not look at the video, so they do not count toward the pre-plan overview.
        plan_free = {'record_plan', 'record_hypothesis', 'resolve_hypothesis', 'record_observation',
                     'resolve_event_candidate', 'built_tool_list', 'external_model_catalog', 'submit_evidence_answer'}
        for tool in list(server._tool_manager.list_tools()):
            if tool.name in allowed or tool.name.startswith('procedure_'):
                continue
            inner = tool.fn

            def gated(*args, _inner=inner, _name=tool.name, **kwargs):
                st = server.__dict__.setdefault('v8_state', dict(kinds=[], measured=[]))
                if not st.get('kinds'):
                    raise ValueError(f'Call question_contract (with question_kinds) before {_name}: it returns the '
                                     'procedures to follow while you investigate. Only video_info is available before '
                                     'it.')
                if _name not in plan_free and not st.get('plan'):
                    st['pre_plan_calls'] = st.get('pre_plan_calls', 0) + 1
                    if st['pre_plan_calls'] > 6:
                        raise ValueError('Record your plan with record_plan before investigating further (what decides '
                                         'the answer, the decision rule, and how you will establish each fact). You '
                                         'have had your overview.')
                return _inner(*args, **kwargs)
            tool.fn = gated

    original_submit = server._tool_manager.get_tool('submit_evidence_answer').fn
    server.remove_tool('submit_evidence_answer')

    def submit_evidence_answer(video_path: str, derivation: str, coverage: str, operation: str = 'manual',
                               event_ids: list[str] | None = None, answer: str | None = None,
                               observation_ids: list[str] | None = None, confidence: str = 'low',
                               unresolved_event_ids: list[str] | None = None, no_further_check_reason: str = '',
                               revision_reason: str = '', alternate_answers: list[dict] | None = None,
                               count_summary: dict | None = None, answer_option: str | None = None,
                               option_text: str = '', measurement_note: str = '') -> dict:
        st = server.__dict__.setdefault('v8_state', dict(kinds=[], measured=[]))
        if 'spatial' in st['kinds'] and not st['measured'] and len(measurement_note.strip()) < 40:
            raise ValueError('This contract has question_kinds "spatial" but nothing was measured. Before answering, '
                             'measure with video_depth (boxes/points), video_compare_extent (lines) or '
                             'video_referent_view (box) - about a minute, no SAM3 - or, if no measurement is possible '
                             'here, explain why in measurement_note (one or two sentences).')
        if 'hypotheses' in tw.EXTRA_PROCEDURES:          # inspect2 gates
            if not st.get('plan'):
                raise ValueError('Record your plan with record_plan first (decision rule and how you established each '
                                 'fact), then answer from what the plan established.')
            hyps = st.get('hypotheses', {})
            open_ = [f"{h['id']}: {h['statement']} {h['window']}" for h in hyps.values() if h['status'] == 'open']
            if open_:
                raise ValueError('Resolve every recorded hypothesis first (check_hypothesis on its window, then '
                                 'resolve_hypothesis as supported, rejected or undetermined): ' + '; '.join(open_))
            missing = [f'{kind}: {tool}' for kind, tool in INSPECT2_REQUIRED_TOOLS.items()
                       if kind in st['kinds'] and tool not in st['measured']]
            if missing and len(measurement_note.strip()) < 40:
                raise ValueError('Required for these question kinds before answering (they read what spaced samples and '
                                 'single frames miss): ' + '; '.join(missing) + '. Run them on the relevant span and '
                                 'region, or explain in measurement_note why they cannot help here.')
            if 'intent' in st['kinds'] and len(hyps) < 2:
                raise ValueError('This contract has question_kinds "intent": record at least two explanations with '
                                 'record_hypothesis (yours and the strongest alternative), check and resolve them.')
            if 'intent' in st['kinds'] and not any(h['status'] == 'supported' and any(
                    c['kind'] == 'strip' for c in h['checks']) for h in hyps.values()):
                raise ValueError('This contract has question_kinds "intent": locate the action the question asks about '
                                 'before explaining it. Record a hypothesis "the action happens at <time>", look at that '
                                 'window with check_hypothesis (full rate, cropped), and resolve it as supported. An '
                                 'action you have not seen cannot be explained.')
        result = original_submit(video_path, derivation, coverage, operation, event_ids, answer, observation_ids,
                                 confidence, unresolved_event_ids, no_further_check_reason, revision_reason,
                                 alternate_answers, count_summary, answer_option, option_text)
        if measurement_note.strip():
            result = dict(result, measurement_note=measurement_note.strip())
        return result

    submit_evidence_answer.__doc__ = ((original_submit.__doc__ or '').rstrip() + '\n        When the contract\'s '
                                      'question_kinds include "spatial", a measurement tool must have been used first, '
                                      'or measurement_note must say why none is possible.')
    server.tool()(submit_evidence_answer)


def add_procedure_tools(server, procedures):
    import tracking_workflow

    def procedure(name):
        def tool() -> dict:
            return dict(procedure=name, steps=procedures[name])
        tool.__name__ = 'procedure_' + name
        tool.__doc__ = ('Call this BEFORE investigating whenever ' + tracking_workflow.TRIGGERS[name]
                        + ' Returns the steps to follow for ' + tracking_workflow.PROCEDURE_LINES[name])
        server.tool()(tool)

    for name in procedures:
        procedure(name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    create_server(args.workspace).run(transport='stdio')
