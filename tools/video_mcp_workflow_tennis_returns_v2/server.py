"""Workflow harness, tennis_returns_v2: tennis_returns_v1 with measured point-structure gates in workflow_shot_owners
(serve evidence, one contact per shot, returns that send the ball back toward the opponent; rally_checks.py) and
stable stroke-side measurements binding in workflow_strokes (workflow_stroke_side may be re-centred on the contact).

Workflow harness, tennis_returns_v1: tennis_bounce_v1 plus the return_ledger family (a player's returns read
from each point's shot sequence: workflow_players, workflow_shot_owners with measured court ends and enforced
alternation, workflow_shot_frames, workflow_stroke_side measuring stroke side and facing from a pose model,
workflow_strokes; shot_owners.py, stroke_side.py).

Workflow harness, tennis_bounce_v1: tennis_v7 plus the bounce_ledger family (where the ball lands: the court
fitted from its corners, each point's flights, a bounce per flight mapped to a zone; court.py).

Workflow harness, tennis_v7: tennis_v6 plus implied hits from the rally's structure (two same-end hits in
one point mean the other player hit in between), ball_after_contact for every counted response, and static-ball
hits barred from responses.

Workflow harness, tennis_v6: tennis_v5 plus contact_motion per measured hit (a ball that does not move at
"contact" is flagged static) and a recorded swing (racket back, then through, on the key frames) for every
included response.

Workflow harness, tennis_v5: tennis_v4 plus measured starts of play (no hit since the last cut, no incoming
ball, toss shape) that cannot be counted as returns or dropped from a count of serves without the opponent's
earlier hit shown in key frames.

Workflow harness, tennis_v4: tennis_v3 with rows split at measured hits and key frames required to
exclude a measured hit (see workflow.py).

Workflow harness: the expanded answering tools plus required, recorded workflow steps.

The base tools are unchanged. workflow_* tools record the steps of the declared question family
(see workflow.py); workflow_answer returns the answer only when every step is recorded, and the
evaluator's gate (evidence_repair.py here) resumes the session until the final ANSWER line equals it.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPANDED = HERE.parent / 'video_mcp_expanded'
V2 = HERE.parent / 'video_mcp_v2'
for folder in (EXPANDED, V2):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

from mcp.server.fastmcp import Image  # noqa: E402
from video import VideoInspector  # noqa: E402
from video_evidence import EvidenceLedger  # noqa: E402
from workflow import Workflow, FAMILIES  # noqa: E402


def _expanded_server():
    spec = importlib.util.spec_from_file_location('_workflow_expanded_server', EXPANDED / 'server.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_server(workspace, timeout=30, max_duration=600):
    server = _expanded_server().create_server(workspace, timeout, max_duration)
    inspector = VideoInspector(Path(workspace), timeout, max_duration)
    evidence = EvidenceLedger(inspector)
    flow = Workflow(workspace, inspector)

    # Follow sheets keep their crossing/fork summary for the identity checks.
    original_follow = server._tool_manager.get_tool('video_follow_sheet').fn
    doc = original_follow.__doc__
    server.remove_tool('video_follow_sheet')

    def video_follow_sheet(video_path: str, start_seconds: float = 0, end_seconds: float | None = None,
                           fps: float = 6, results_path: str | None = None, track_ids: list[str] | None = None,
                           point_xy: list[float] | None = None, point_seconds: float | None = None,
                           box: int | None = None, zoom: float | None = None, page: int = 0) -> list:
        content = original_follow(video_path, start_seconds, end_seconds, fps, results_path, track_ids,
                                  point_xy, point_seconds, box, zoom, page)
        summary = json.loads(content[0])
        flow.record_follow(summary['inspection_id'], summary)
        return content
    video_follow_sheet.__doc__ = doc
    server.tool(structured_output=False)(video_follow_sheet)

    @server.tool()
    def workflow_start(video_path: str, family: str, counting_unit: str, excluded_types: list[str] | None = None,
                       why_other: str = '', counts_responses: bool | None = None) -> dict:
        """CALL THIS FIRST. Declare the question family and the counting unit; returns the steps
        this question requires. Families: quick_events (counts, signed sums or ratios of brief
        actions: page turns, strokes, hits, throws, moves, steps, passes, goals), subject_at_end
        (rank/position/state of one particular subject at a later moment), bounce_ledger (where the ball lands
        in a rally: the zone of a given bounce of a point, or the most frequent zone), return_ledger (counts or
        ratios of one player's returns or shots in a rally game of a court sport - how many returns, how many
        forehand/backhand returns, what share - read from each point's shot sequence; use it rather than
        quick_events for such questions), distinct_entities (how
        many DIFFERENT people/objects do or meet something), other. counting_unit: one sentence on
        what counts as one occurrence or entity and what is excluded. excluded_types (quick_events,
        required): the kinds of action the counting unit does NOT count, e.g. a question about returns
        or replies does not count the actions that start play (serves, kick-offs, throw-ins); [] only
        if nothing similar is excluded. "other" needs why_other (why no specific family fits) and is not
        available once a specific family was started. counts_responses (quick_events, required): true when the
        counted actions answer an incoming ball or object (returns, replies, rebounds, saves). The final
        answer must be the one workflow_answer returns; it
        is computed from the recorded steps."""
        return flow.start(video_path, family, counting_unit, excluded_types, why_other, counts_responses)

    @server.tool()
    def workflow_status(video_path: str) -> dict:
        """The declared family, each required step (done or what remains), and the recorded answer."""
        state = flow.load()
        if not state.get('family'):
            return dict(family=None, families=FAMILIES, next='workflow_start')
        result = dict(family=state['family'], steps=flow.steps(state), answer=state.get('answer'))
        if flow.phase() == 'answer':
            included = [dict(event=k, **{f: v.get(f) for f in ('label', 'key_moment_seconds', 'actor_seen', 'event_type')})
                        for k, v in sorted(state.get('verdicts', {}).items()) if v['decision'] == 'include']
            result.update(phase='answer: labels locked', included_events=included,
                          labels=list((state.get('reference') or {}).get('labels', {})))
        return result

    @server.tool()
    def workflow_reference(video_path: str, actor: str, viewpoint: str, labels: dict, label_rule: str,
                           inspection_id: str, subject_appearance: str, side_labels: dict | None = None) -> dict:
        """quick_events step: settle the reference BEFORE labelling any event. actor: who performs the
        events (and which hand/side they use, judged from a clear example). viewpoint: where the camera
        is relative to them, and how image-left/right map to their own left/right (mirrored when the
        camera faces them). labels: each possible label with its numeric value, e.g.
        {"forward": 1, "backward": -1} or {"kind A": 1, "kind B": 1}. label_rule: how a label follows
        from where the moving part STARTS, the key moment and where it ENDS, in image terms.
        inspection_id: a view that shows the reference. side_labels: when a label is decided by which side
        of the actor's own body the action is on, map the actor's OWN sides to labels, e.g. for a
        right-handed player {"own-right": "forehand", "own-left": "backhand"}; every included event then
        records actor_facing and contact_side_image and the tool converts them to the actor's own side. subject_appearance: how to recognise the person
        or object whose events are counted (e.g. clothing colours); every included event must be checked
        against it, and after every scene cut the subject must be found again (players change ends,
        the camera changes)."""
        return flow.reference(video_path, actor, viewpoint, labels, label_rule, inspection_id, side_labels,
                              subject_appearance)

    @server.tool(structured_output=False)
    def workflow_ball_hits(video_path: str, cuts_seconds: list[float] | None = None, net_y: float | None = None,
                           page: int = 0) -> list:
        """quick_events, ball games: MEASURE every hit from a ball tracker plus a person detector (about
        3 minutes the first time, then cached). Scene cuts are detected automatically; cuts_seconds
        may add ones it missed.
        net_y (optional) only names halves. Each hit B01.. reports when (contact_seconds), who (the
        hitter's box, court half far/near, torso colours), incoming (was the ball at a player on the
        OTHER end shortly before - the opponent's shot: a return answers it, the first stroke of a point
        has none), implied (hits I01..: the rally continued - two consecutive hits from the same end - so
        the other player hit the ball in between although the tracker missed it; find that stroke in the
        frames), contact_motion (the ball's largest step at the contact; static true = the ball did
        not move, often the tracker on a still player rather than a hit), start_of_play (first_hit_since_cut: no hit by anyone measured since the last scene
        cut or the start, so nothing could have been returned; toss: the ball held nearly still above
        the hitter's head just before contact, as in a serve - in a high camera view a ball arriving from
        the far end also appears above a near player, but it travels in from far away) and side (the ball's offset from the hitter's torso at contact, in
        IMAGE terms; their own side depends on facing). Returns an analysis_id for workflow_candidates
        and a tile sheet (8 hits per page: hitter box, ball before contact red, after yellow). These are
        measurements to confirm in key frames; review rules require a reason to contradict them."""
        from ball_hits import hits_report, sheet
        analysis_id, hits, track = hits_report(inspector, video_path, net_y, cuts_seconds or [])
        pages = max(1, -(-len(hits) // 8))
        content = [json.dumps(dict(analysis_id=analysis_id, hits=len(hits), page=page, pages=pages,
                                   detected_cuts_seconds=track.get('detected_cuts_seconds', []),
                                   models=track['models'],
                                   items=[{k: h[k] for k in ('hit_id', 'contact_seconds', 'points', 'hitter', 'incoming', 'start_of_play', 'contact_motion', 'side', 'implied') if k in h}
                                          for h in hits],
                                   note='Pass analysis_id to workflow_candidates (with any other analyses). '
                                        'Hits between points (ball bounced or handed back) also appear; decide each '
                                        'from its key frames.'))]
        if hits:
            jpeg, mapping = sheet(inspector, video_path, hits, track, page)
            video = inspector._load(video_path)
            metadata = evidence.register(video_path, 'workflow_ball_hits', dict(
                video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
            content[0] = json.dumps(dict(json.loads(content[0]), inspection_id=metadata['inspection_id']))
            content.append(Image(data=jpeg, format='jpeg'))
        return content

    @server.tool()
    def workflow_subject_candidates(video_path: str, segments: list[dict], sensitivity: str = 'high') -> dict:
        """quick_events step: candidate actions of the SUBJECT, following it through the video. segments:
        one per stretch where the subject is continuously visible (split at scene cuts), each
        {"start_seconds", "end_seconds", "point_xy": [x, y] source pixels on the subject at
        "point_seconds", "box": the subject's size in source pixels}. Motion is measured in a box
        re-centred on the subject every frame, so its own limb/tool movements become candidates even
        when it is small or far away. Returns an analysis_id for workflow_candidates (required there,
        covering most of the video). Over-proposes on purpose."""
        from subject_motion import subject_candidates
        return subject_candidates(inspector, video_path, segments, sensitivity)

    @server.tool()
    def workflow_candidates(video_path: str, analysis_ids: list[str], extra_events: list[dict] | None = None) -> dict:
        """quick_events step: turn every video_change_events burst into an event row E01, E02, ...
        analysis_ids: from video_change_events runs that together cover the whole relevant video
        (run it with sensitivity high and an roi around where the action happens, or a SAM3 result
        of the acting object). extra_events: [{"start_seconds", "end_seconds", "why"}] for events you
        saw that it missed. Overlapping windows are merged. Every row must then be shown with
        workflow_strips and decided with workflow_review: a burst is excluded only from its own strip."""
        return flow.candidates(video_path, analysis_ids, extra_events)

    @server.tool(structured_output=False)
    def workflow_strips(video_path: str, page: int = 0, roi: list[int] | None = None,
                        event_rois: dict | None = None, frames_per_event: int = 10, tile_width: int = 240,
                        margin_seconds: float = 0.2) -> list:
        """quick_events step: dense strips of the event rows, six per page, one row per event sampled
        up to the native frame rate across its window plus margin. roi crops every row (source
        pixels [left, top, right, bottom]); event_rois {"E03": [...]} crops single rows, e.g. to
        follow a moving actor or zoom in. View every page. Decide each event from its own row:
        where the moving part STARTS, the key moment, where it ENDS. Returns an inspection_id to cite
        in workflow_review. Re-run a page with a tighter roi or more frames when a row is unclear."""
        from event_strips import inspect_event_strips
        events, roi, pages = flow.strip_events(page, event_rois, roi)
        # Each page is its own strips call, so the number of event rows is not limited.
        summary, metadata, jpeg = inspect_event_strips(inspector, video_path, events, roi, margin_seconds,
                                                       frames_per_event, False, 0, tile_width)
        metadata = evidence.register(video_path, 'video_event_strips', metadata, jpeg)
        flow.record_strip(metadata['inspection_id'])
        peaks = {e['event']: e.get('motion_peaks_seconds', []) for e in flow.load().get('events', [])}
        for row in summary['events']:
            row['motion_peaks_seconds'] = peaks.get(row['event'], [])
        summary = dict(summary, page=page, pages=pages, inspection_id=metadata['inspection_id'],
                       note='One row per event, left to right in time. Record each event with workflow_review.')
        summary.pop('strips_id', None)
        return [json.dumps(summary), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def workflow_key_frames(video_path: str, event: str, center_seconds: float | None = None, roi: list[int] | None = None,
                            tile_width: int = 240) -> list:
        """quick_events step: EVERY native frame (12 consecutive) around one event's decisive moment,
        magnified by roi (source pixels; crop tightly around the action, e.g. the actor and racket,
        the hand and page). A quick action's decisive frame (contact, release, the part turning over)
        lasts one or two frames and falls between a strip's samples; the longest-held pose is often
        the follow-through, which can look like the opposite action. Find the frame where the
        decisive moment happens (e.g. where the ball meets the racket), decide the label there,
        and cite this inspection_id with key_moment_seconds in workflow_review. Re-centre if the
        moment is within two frames of either end. center_seconds defaults to the event's measured
        motion peak (motion_peaks_seconds from workflow_candidates), where a swing's contact or a
        flip's turn usually is."""
        from event_strips import inspect_event_strips
        window = flow.key_window(video_path, event, center_seconds)
        summary, metadata, jpeg = inspect_event_strips(inspector, video_path, [window], roi, 0, 12, False, 0,
                                                       tile_width)
        metadata = evidence.register(video_path, 'video_event_strips', metadata, jpeg)
        flow.record_key(metadata['inspection_id'], event)
        frames = [dict(frame_index=f['frame_index'], seconds=round(f['seconds'], 3)) for f in metadata['frames']]
        return [json.dumps(dict(event=event, inspection_id=metadata['inspection_id'], frames=frames,
                                note='Consecutive native frames, left to right; each tile is labelled with its time.')),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_review(video_path: str, verdicts: list[dict], revision_reason: str = '') -> dict:
        """quick_events step: one verdict per event row, from that row's strip:
        {"event": "E04", "start": "where/how the moving part starts, with time",
         "key_moment": "where the decisive moment happens (contact, release, turning over)",
         "key_moment_seconds": time of the decisive frame (include only),
         "key_frames_inspection_id": a workflow_key_frames view of this event showing that frame
         and two native frames either side (include only), "key_offset_reason": required when the
         decisive frame is more than 0.25 s from the event's measured motion peak (say what the
         peak frames show), "measurement_override_reason": required when a stable
         workflow_side_measure result maps to a different label, "end": "where it ends, with time",
         "decision": "include" | "exclude", "label": one of the workflow_reference labels (include only),
         "actor_seen": who performs the action in its key frames (clothing/appearance, magnified),
         "actor_is_subject": true only when that is the subject from workflow_reference (include only;
         an action by anyone else is an exclusion), with side_labels also "actor_facing": "toward camera" |
         "away from camera" at the decisive moment (in net/court sports players face the net, so a player
         beyond the net faces the camera) and "contact_side_image": "image-left" | "image-right" (where the
         action is relative to the actor IN THE IMAGE; the tool mirrors it for an actor facing the camera
         and checks the label), "event_type": what kind of action it is, from its key
         frames (include only; e.g. answers an incoming ball, or starts play as the first action after a
         cut or dead ball) - a type listed in excluded_types cannot be included, with counts_responses also
         "ball_before": "arriving from another player" | "tossed or held by the actor" | "not visible"
         (where the ball is in the key frames just before the decisive moment; tossed/held = starts play,
         cannot be included; not visible needs "ball_reason"),
         "note": "what the strip shows", "inspection_id": the workflow_strips page that showed it}.
        start and end are required for exclusions too: an exclusion says why the strip shows no
        counted event. A row holding a measured ball hit (ball_hits from workflow_candidates) is
        excluded only with key_moment_seconds at that hit and key_frames_inspection_id from
        workflow_key_frames for that row; when counts_responses is false, excluding a hit with no
        incoming ball (as at the start of a point) also needs "start_of_play_reason" (what the key
        frames show instead). A measured start of play (start_of_play.first_hit_since_cut with no
        incoming ball) is neither included as a response nor excluded from a count of starts of play
        unless "opponent_hit_seconds" (the opponent's contact after that cut) and
        "opponent_hit_inspection_id" (a workflow_key_frames view showing it) are given; another
        player's start of play is excluded with actor_is_subject false. With counts_responses, every
        included event also needs "swing_back_seconds" and "swing_through_seconds" (frames of its key
        frames where the racket is drawn back, then through the ball, the contact between them) and
        "swing_seen" (what the arm and racket do): a player who does not swing has not returned the
        ball. With counts_responses every included event also needs "ball_after_contact" ("back toward the
        opponent" | "into the net" | "out" | "not visible" - a ball he does not reach is no return) and
        "ball_after_seconds" (a frame of its key frames after contact); a static-ball hit cannot be
        included as a response; a row holding an implied hit is excluded only with "implied_reason" (which
        bracketing hit is not a real hit). Returns tallies; changing a
        verdict needs revision_reason."""
        return flow.review(video_path, verdicts, revision_reason)

    @server.tool(structured_output=False)
    def workflow_side_measure(video_path: str, event: str, subject_xy: list[float],
                              key_moment_seconds: float | None = None, box: int | None = None) -> list:
        """quick_events, optional: MEASURE which side of the actor (in the image) the action starts on,
        as a check on your own reading. subject_xy: [x, y] source
        pixels on the actor at the decisive moment (default: the event's measured motion peak). A pose
        model finds the actor's fastest-moving wrist and reports its side relative to the torso centre
        at the START of the swing (0.16-0.08 s before the wrist speed peak) and at the peak, in image
        terms, with a skeleton overlay. "stable" means all start samples agree; "uncertain" means decide
        from the frames. box: crop side in source pixels (default 45% of the frame height); use a
        smaller box when other people are close. Takes about 30-60 s."""
        from pose_side import measure, overlay
        state = flow.load()
        row = next((e for e in state.get('events', []) if e['event'] == event), None)
        if row is None:
            raise ValueError(f'{event!r}: not an event id from workflow_candidates')
        if key_moment_seconds is None:
            key_moment_seconds = (row.get('motion_peaks_seconds') or [(row['start_seconds'] + row['end_seconds']) / 2])[0]
        result, frames, crop, indices, track, pick = measure(inspector, video_path, key_moment_seconds, subject_xy, box)
        video = inspector._load(video_path)
        sheet, chosen, boxes = overlay(frames, indices, video['elapsed'], track, pick)
        import io
        buffer = io.BytesIO(); sheet.save(buffer, format='JPEG', quality=90)
        mapping = [dict(frame_index=indices[n], seconds=video['elapsed'][indices[n]], roi=list(crop), event=event,
                        sheet_image_box=b) for n, b in zip(chosen, boxes)]
        metadata = evidence.register(video_path, 'workflow_side_measure', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), buffer.getvalue())
        flow.record_side(event, result, metadata['inspection_id'])
        return [json.dumps(dict(result, event=event, key_moment_seconds=round(float(key_moment_seconds), 3),
                                inspection_id=metadata['inspection_id'])), Image(data=buffer.getvalue(), format='jpeg')]

    @server.tool()
    def workflow_confirm_separate(video_path: str, events: list[str], inspection_ids: list[str], note: str) -> dict:
        """quick_events step: two INCLUDED events whose decisive moments are under 1 s apart may be one
        action split across two rows (its preparation and its contact, or contact and follow-through).
        If the frames show two separate actions, confirm them here, citing strips or key-frames views
        that show both and a note on what happens between them. If they are one action, instead
        exclude one row with workflow_review (revision_reason)."""
        return flow.confirm_separate(video_path, events, inspection_ids, note)

    @server.tool()
    def workflow_subject(video_path: str, identifier: str, features: str, seed_seconds: float,
                         seed_xy: list[float], inspection_id: str) -> dict:
        """subject_at_end step: the subject's identifier as read (number, lane, gate...), its
        distinguishing features (colours, cap, markings), and where it is at seed_seconds
        (seed_xy, source pixels), citing a magnified view that shows it."""
        return flow.subject(video_path, identifier, features, seed_seconds, seed_xy, inspection_id)

    @server.tool()
    def workflow_identity_check(video_path: str, follow_inspection_id: str, at_seconds: float, verdict: str,
                                features_seen: str, inspection_id: str) -> dict:
        """subject_at_end step: at a crossing or fork reported by a video_follow_sheet run (any page's
        inspection_id identifies the run), compare the followed subject after that moment with the
        recorded features in a magnified view: verdict same / different / unclear."""
        return flow.identity_check(video_path, follow_inspection_id, at_seconds, verdict, features_seen,
                                   inspection_id)

    @server.tool()
    def workflow_end_state(video_path: str, moment_seconds: float, follow_inspection_ids: list[str],
                           subject_inspection_id: str, identification: str, ahead: list[dict]) -> dict:
        """subject_at_end step: the subject at the asked moment. follow_inspection_ids: the follow
        sheets that carry it from the seed to that moment (every page viewed; a different/unclear
        identity check ends a sheet's confirmed span). subject_inspection_id + identification: the
        magnified view and features identifying it then. ahead: [{"description", "inspection_id"}]
        for EVERY subject ahead of it at that moment (including any already past the frame)."""
        return flow.end_state(video_path, moment_seconds, follow_inspection_ids, subject_inspection_id,
                              identification, ahead)

    @server.tool(structured_output=False)
    def workflow_court(video_path: str, corners: list[list[float]], seconds: float, inspection_id: str) -> list:
        """bounce_ledger and return_ledger step: the court's four OUTER (doubles) corners in source pixels, in the order far-left,
        far-right, near-right, near-left (image left/right), read on a clear frame at seconds (inspection_id: a
        view showing that frame). Returns that frame with every court line the fit implies drawn on it (service
        lines, centre line, singles sidelines, net): check they lie on the real lines, and call again with
        corrected corners if they do not."""
        import cv2
        import court as C
        state = flow.set_court(video_path, corners, seconds, inspection_id)
        video = inspector._load(video_path)
        index = min(range(len(video['elapsed'])), key=lambda i: abs(video['elapsed'][i] - float(seconds)))
        cap = cv2.VideoCapture(video['decode_path'])
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError('Could not read that frame')
        scale = 2.0 if video['width'] < 1000 else 1.0
        fit_px = C.line_residual(frame, state['homography'])
        img = C.draw(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), state['homography'], scale)
        jpeg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        metadata = evidence.register(video_path, 'workflow_court', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'],
            frames=[dict(frame_index=index, seconds=video['elapsed'][index])]), jpeg)
        flow.record_court_view(metadata['inspection_id'], fit_px)
        return [json.dumps(dict(inspection_id=metadata['inspection_id'], fit_px=fit_px and round(fit_px, 2),
                                note='Yellow: the court lines implied by your corners; magenta: the net line on the '
                                     'ground. They should lie on the painted lines; fit_px is their measured typical '
                                     'distance from them.')),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_rallies(video_path: str, rallies: list[dict], revision_reason: str = '') -> dict:
        """bounce_ledger and return_ledger step: each point the question needs: {"point": 1, "start_seconds", "end_seconds", "shots":
        [contact seconds of every shot in order, the serve first - workflow_ball_hits measures them; add any it
        missed], "ending": how the point ended}. Each flight P<point>F<n> runs from shot n to the next shot (the
        last one to end_seconds). Returns the flights, each with the receiver measured at the next shot: where the
        hitter's feet are on the court (metres in front of their baseline; negative = behind it) when a measured
        hit is there."""
        import court as C
        from ball_hits import tracks, analyse
        saved = flow.set_rallies(video_path, rallies, revision_reason)
        homography = flow.load()['court']['homography'] if flow.load().get('court') else None
        track = tracks(inspector, video_path)
        hits = analyse(track, cuts_seconds=track.get('detected_cuts_seconds', []))
        out = []
        for r in saved:
            for n, fid in enumerate(r['flights']):
                start, end = r['windows'][fid]
                item = dict(flight=fid, from_seconds=start, to_seconds=end)
                nxt = r['shots'][n + 1] if n + 1 < len(r['shots']) else None
                hit = min(hits, key=lambda h: abs(h['contact_seconds'] - nxt), default=None) if nxt is not None else None
                if homography and hit and abs(hit['contact_seconds'] - nxt) <= 0.2 and isinstance(hit.get('hitter'), dict) \
                        and hit['hitter'].get('box'):
                    b = hit['hitter']['box']
                    cx, cy = C.to_court(homography, ((b[0] + b[2]) / 2, b[3]))
                    side = 'far' if cy < C.NET else 'near'
                    inside = cy if side == 'far' else C.LENGTH - cy
                    item['receiver_at_next_shot'] = dict(seconds=hit['contact_seconds'], side=side,
                                                         metres_in_front_of_baseline=round(inside, 2),
                                                         metres_behind_service_line=round((C.NET - C.SERVICE) - inside, 2),
                                                         across_metres=round(cx, 2))
                out.append(item)
        if flow.load().get('family') == 'return_ledger':
            return dict(points=[dict(point=r['point'], shots=[f'P{r["point"]}S{n + 1} {t}s' for n, t in enumerate(r['shots'])])
                                for r in saved],
                        note='Shot ids P<point>S<n> (S1 = the serve, or the first shot seen of a point already in '
                             'progress). Next: workflow_players, then workflow_shot_owners.')
        return dict(flights=out, note='Show every flight with workflow_flight_frames and record its bounce with '
                    'workflow_bounces. A receiver near or behind their baseline played a ball that bounced deep; '
                    'metres_behind_service_line > 0 means they stood behind their service line.')

    @server.tool(structured_output=False)
    def workflow_flight_frames(video_path: str, flight: str, half: str = 'receiving', start_seconds: float | None = None,
                               end_seconds: float | None = None) -> list:
        """bounce_ledger step: frames of one flight (up to 24, evenly spread; start/end_seconds narrow it to look
        at every frame near a bounce), magnified on one half of the court (half: far | near | receiving - the half
        the flight lands in, judged from the next shot's hitter, or full), with the court lines drawn and the ball
        tracker's position circled where it has one (it also fires on players and signs). The bounce is where the
        ball meets the ground: read its frame and point there."""
        import cv2
        import numpy as np
        import court as C
        from ball_hits import tracks
        state = flow.load()
        if not state.get('court'):
            raise ValueError('Call workflow_court first')
        rally, (start, end) = flow.flight(state, flight)
        start = max(start, float(start_seconds)) if start_seconds is not None else start
        end = min(end, float(end_seconds)) if end_seconds is not None else end
        video = inspector._load(video_path)
        H = state['court']['homography']
        idx = [i for i, t in enumerate(video['elapsed']) if start <= t <= end]
        if not idx:
            raise ValueError('No frames in that interval')
        if len(idx) > 24:
            idx = [idx[round(j * (len(idx) - 1) / 23)] for j in range(24)]
        if half == 'receiving':
            ball = tracks(inspector, video_path)['ball']
            ys = [ball[str(i)][1] for i in idx if str(i) in ball and ball[str(i)][2] > 0.3]
            half = 'full' if not ys else ('far' if np.median(ys) < C.to_image(H, (C.CENTRE, C.NET))[1] else 'near')
        lines = C.lines(H)
        xs = [p[0] for _, a, b in lines for p in (a, b)]
        top, net_y, bottom = C.to_image(H, (C.CENTRE, 0))[1], C.to_image(H, (C.CENTRE, C.NET))[1], C.to_image(H, (C.CENTRE, C.LENGTH))[1]
        if half == 'far':
            y0, y1 = top - 0.6 * (net_y - top), net_y + 0.15 * (net_y - top)
        elif half == 'near':
            y0, y1 = net_y - 0.1 * (bottom - net_y), bottom + 0.25 * (bottom - net_y)
        else:
            y0, y1 = 0, video['height']
        y0, y1 = max(0, int(y0)), min(video['height'], int(y1))
        inside = [p[0] for _, a, b in lines for p in (a, b) if y0 <= p[1] <= y1] or xs
        x0, x1 = max(0, int(min(inside)) - 25), min(video['width'], int(max(inside)) + 25)
        scale = min(6.0, 960 / max(1, x1 - x0))
        ball = tracks(inspector, video_path)['ball']
        cap = cv2.VideoCapture(video['decode_path'])
        tiles, mapping = [], []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                continue
            img = C.draw(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), H, scale)
            if str(i) in ball and ball[str(i)][2] > 0.3:
                bx, by = ball[str(i)][:2]
                cv2.circle(img, (int(bx * scale), int(by * scale)), int(4 * scale), (0, 0, 255), 1)
            crop = img[int(y0 * scale):int(y1 * scale), int(x0 * scale):int(x1 * scale)]
            cv2.putText(crop, f'f{i} {video["elapsed"][i]:.2f}s', (4, 18), 0, 0.55, (255, 255, 255), 2)
            tiles.append(crop)
            mapping.append(dict(frame_index=i, seconds=video['elapsed'][i], crop_source_box=[x0, y0, x1, y1], scale=round(scale, 3)))
        cap.release()
        columns = 4
        blank = np.zeros_like(tiles[0])
        rows = [np.hstack(tiles[r:r + columns] + [blank] * (columns - len(tiles[r:r + columns]))) for r in range(0, len(tiles), columns)]
        jpeg = cv2.imencode('.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        metadata = evidence.register(video_path, 'workflow_flight_frames', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        flow.record_flight_view(metadata['inspection_id'], flight)
        return [json.dumps(dict(flight=flight, half=half, inspection_id=metadata['inspection_id'],
                                to_source=f'source x = {x0} + tile x / {scale:.3f}; source y = {y0} + tile y / {scale:.3f}',
                                frames=[dict(frame_index=m['frame_index'], seconds=round(m['seconds'], 3)) for m in mapping])),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_bounces(video_path: str, bounces: list[dict], revision_reason: str = '') -> dict:
        """bounce_ledger step: one record per flight, citing a workflow_flight_frames view of it:
        {"flight": "P1F2", "inspection_id", "decision": "bounce seen" | "bounce inferred" | "no bounce", "note"}.
        A seen bounce also needs "seconds" (a frame of the view) and "xy" (the SOURCE-pixel point where the ball
        meets the ground; convert tile positions with the view's to_source) - the tool maps it to a zone, with
        its measured uncertainty (court fit, the ball's size there, and timing when you also give "ball_before_xy"
        and "ball_after_xy" - the ball in the frames just before and after, "frames_apart" frames apart in all).
        A point closer to a boundary than that
        uncertainty is returned with its candidate zones: then also give "play_continued" (did the rally go on
        after this bounce), "zone" (one of the candidates; not out if play continued) and "resolution" (the
        evidence that decides it). An
        inferred bounce (the ball not visible at the ground) needs "side" (far | near), "zone" (left service box |
        right service box | backcourt | out; left/right from the perspective of the player on that side) and
        "reason" (the visible evidence: e.g. the receiver measured near their baseline). "no bounce" is a volley,
        or a ball that never reached the ground in play. Recording a flight again needs revision_reason."""
        return flow.set_bounces(video_path, bounces, revision_reason)

    @server.tool()
    def workflow_players(video_path: str, players: dict, stroke_labels_for: list[str] | None = None,
                         revision_reason: str = '') -> dict:
        """return_ledger step: every player by a short name you choose: {"<name>": {"appearance": clothing colours
        as seen magnified, "hand": "right" | "left" | "unknown" (the hand holding the racket), "hand_evidence":
        {"inspection_id", "seconds": a frame of that view where the racket hand is clear, "note": what shows it}}}.
        Judge the hand from a clear stroke (e.g. a serve or a forehand seen side-on), not from a single blurred
        frame. stroke_labels_for: the players whose returns need a forehand/backhand label for this question ([]
        when only returns are counted); their hand must be known. Players change ends between games: which player is
        at which end is given per point in workflow_shot_owners."""
        return flow.set_players(video_path, players, stroke_labels_for, revision_reason)

    @server.tool(structured_output=False)
    def workflow_shot_frames(video_path: str, shot: str, center_seconds: float | None = None,
                             roi: list[int] | None = None, tile_width: int = 240) -> list:
        """return_ledger: EVERY native frame (12 consecutive) around one listed shot (id P<point>S<n> from
        workflow_rallies), magnified by roi (source pixels; crop tightly around the hitter and racket).
        center_seconds (within 0.5 s of the shot's contact time) re-centres it, e.g. to see the ball leave the
        racket. Cite its inspection_id in workflow_shot_owners (added shots, end overrides, rule exceptions) and
        workflow_strokes (the contact frame)."""
        from event_strips import inspect_event_strips
        window = flow.shot_window(video_path, shot, center_seconds)
        summary, metadata, jpeg = inspect_event_strips(inspector, video_path, [window], roi, 0, 12, False, 0,
                                                       tile_width)
        metadata = evidence.register(video_path, 'video_event_strips', metadata, jpeg)
        flow.record_shot_view(metadata['inspection_id'], shot)
        frames = [dict(frame_index=f['frame_index'], seconds=round(f['seconds'], 3)) for f in metadata['frames']]
        first = metadata['frames'][0]
        x0, y0, x1, y1 = first['roi']
        bx0, by0, bx1, by1 = first['sheet_image_box']
        sx, sy = (x1 - x0) / max(bx1 - bx0, 1), (y1 - y0) / max(by1 - by0, 1)
        return [json.dumps(dict(shot=shot, inspection_id=metadata['inspection_id'], frames=frames,
                                to_source=f'source x = {x0} + (x within a tile) * {sx:.4f}; source y = {y0} + (y within '
                                          f'a tile, from its top edge) * {sy:.4f}',
                                note='Consecutive native frames, left to right; each tile is labelled with its time.')),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_shot_owners(video_path: str, points: list[dict], revision_reason: str = '') -> dict:
        """return_ledger step: who hit each listed shot. points: one per point of workflow_rallies:
        {"point": 1, "far_player": name, "near_player": name (from workflow_players: who is at the far end - beyond
        the net - and who at the near end during this point), "inspection_id": a view showing them there,
        "start": "serve" (default: S1 is the point's serve) | "in progress" (the footage joins the point after its
        serve: allowed only when no other point's shot lies between the last scene cut, or the clip start, and S1),
        optional "rule_exceptions": [{"after_shot": n, "kind": "second serve" | "other", "reason",
        "inspection_id"}], "end_overrides": [{"shot": n, "end": "far" | "near", "reason", "inspection_id"}],
        "added_shots": [{"shot": n, "inspection_id", "stroke_seconds", "ball_leaving_seconds", "note"}],
        "serve_evidence": [{"shot": n, "inspection_ids": [workflow_shot_frames views of that shot], "toss_seconds",
        "note", optional "server_feet_xy", "feet_seconds"}], "ball_reads": [{"shot": n, "inspection_ids",
        "swing_back_seconds", "contact_seconds", "ball_after": [[seconds, x, y], ...], "ball_before": [...],
        "note"}]}.
        Each shot's end is MEASURED: its contact is matched to a hit from the ball tracker and the hitter's feet
        are mapped through the court. Consecutive shots of a live point come from opposite ends: two in a row from
        the same end are refused unless a rule exception (e.g. a second serve after a fault) is shown in
        workflow_shot_frames; usually one of them is not a shot or a shot between them is missing. A shot with no
        measured hit is kept only as an added shot: a workflow_shot_frames view with the stroke meeting the ball
        (stroke_seconds) and the ball leaving the racket (ball_leaving_seconds), and its end then follows from the
        alternation. end_overrides only when those frames show the measurement took the wrong player.
        Measured checks, from the ball track and the clip's own timing (returned as timing):
        - SERVE: a shot is a serve (S1 of a point starting with "serve", or a second serve) only with serve
          evidence: the ball dead before it (no listed shot within timing.dead_ball_seconds before it unless a
          scene cut lies between, and no ball measured at the opponent just before), a toss (measured by the
          tracker, or serve_evidence toss_seconds on a frame where the ball is released above the server's head),
          and the server's feet at or behind the baseline (measured from the hitter box; server_feet_xy only when
          no hitter box was measured). Without it the shot is a rally shot: merge the point into the previous one.
        - RETURN: a return must send the ball back toward the opponent; the ball track's direction just before and
          after the contact decides (shown in the reply). A candidate the track shows not going back is dismissed;
          ball_reads (the stroke and ball positions read on frames, source pixels) count only where the track is
          too sparse, or mid-rally when the opponent's next shot is a measured hit.
        - ONE CONTACT, ONE SHOT: one player's two shots closer than timing.same_player_min_seconds (twice the
          shortest flight measured in this clip) are refused unless the ball track shows the ball going to the
          opponent and back between them.
        A player's returns are his shots answering the opponent's previous shot. Motion that is not a listed shot
        never counts. Measured hits during a point that match no listed shot are returned as unlisted_hits: check
        each (a missed shot to add to workflow_rallies, or not a shot)."""
        from ball_hits import tracks, analyse
        from shot_owners import measure_ends
        import rally_checks
        state = flow.load()
        track = tracks(inspector, video_path)
        track.setdefault('frame_height', inspector._load(video_path)['height'])
        cuts = track.get('detected_cuts_seconds', [])
        hits = analyse(track, cuts_seconds=cuts)
        homography = (state.get('court') or {}).get('homography')
        measured, unlisted = measure_ends(state.get('rallies', []), hits, track['fps'], homography)
        timing = rally_checks.clip_timing(hits, cuts, track['fps'])
        evidence = dict(
            timing=timing, cuts=cuts, hits={h['hit_id']: h for h in hits},
            direction=lambda seconds, end, previous=None, following=None: rally_checks.direction(
                track, seconds, end, timing, cuts, homography, previous, following),
            there_and_back=lambda t1, t2, end: rally_checks.there_and_back(track, t1, t2, end, cuts, homography))
        result = flow.set_shot_owners(video_path, points, measured, revision_reason, evidence)
        asked = {int(p.get('point')) for p in points}
        result['unlisted_hits'] = {p: v for p, v in unlisted.items() if p in asked and v}
        result['timing'] = timing
        return result

    @server.tool(structured_output=False)
    def workflow_stroke_side(video_path: str, shot: str, subject_xy: list[float] | None = None,
                             box: int | None = None, contact_seconds: float | None = None) -> list:
        """return_ledger step (for every return that needs a label): MEASURE the stroke side of one shot with a
        pose model on the hitter around the contact: the acting wrist's image side of the torso at the start of
        the forward swing, which way the player faces (keypoint left/right order and court end; face visibility is only reported),
        his own side (mirrored when he faces the camera) and, with his hand, forehand or backhand. Every reading
        is in torso lengths and counts only beyond twice the track's measured keypoint noise. status "stable":
        side and facing cues agree; "uncertain": decide from the frames; "unavailable": the hitter could not be
        posed (recorded; it does not block). subject_xy: [x, y] source pixels on the hitter at contact (default:
        the measured hitter box); box: crop side in source pixels; contact_seconds (within 0.5 s of the listed
        shot time): centre the measurement on the frame where you see the racket meet the ball - a stable
        measurement must be taken within two frames of the contact workflow_strokes cites. hitter_check reports
        whether the posed person is the measured hitter. Takes about 30-60 s."""
        from stroke_side import measure
        from pose_side import overlay
        state = flow.load()
        row = next((r for r in flow.owned_shots(state) if r['shot'] == shot), None)
        if row is None:
            flow.shot(state, shot)
            raise ValueError(f'{shot}: record workflow_shot_owners for its point first')
        hand = ((state.get('players') or {}).get('players') or {}).get(row['player'], {}).get('hand')
        if subject_xy is None:
            b = (row.get('measured') or {}).get('box')
            if not b:
                raise ValueError(f'{shot}: no measured hitter box; give subject_xy, a point on the hitter at contact')
            subject_xy = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
        at = row['seconds'] if contact_seconds is None else float(contact_seconds)
        if abs(at - row['seconds']) > 0.5:
            raise ValueError(f'{shot}: contact_seconds within 0.5 s of its listed time {row["seconds"]}s')
        try:
            result, frames, crop, indices, track, pick = measure(inspector, video_path, at, subject_xy, box,
                                                                 row['end'], hand,
                                                                 hitter_box=(row.get('measured') or {}).get('box'))
        except Exception as error:  # no pose: say so, do not block
            result = dict(status='unavailable', reason=f'{type(error).__name__}: {str(error)[:300]}',
                          contact_seconds=round(at, 3))
            flow.record_stroke_measure(shot, result, None)
            return [json.dumps(dict(result, shot=shot, note='No measurement; label the stroke from its key frames.'))]
        video = inspector._load(video_path)
        sheet, chosen, boxes = overlay(frames, indices, video['elapsed'], track, pick)
        import io
        buffer = io.BytesIO(); sheet.save(buffer, format='JPEG', quality=90)
        mapping = [dict(frame_index=indices[n], seconds=video['elapsed'][indices[n]], roi=list(crop), event=shot,
                        sheet_image_box=b) for n, b in zip(chosen, boxes)]
        metadata = evidence.register(video_path, 'workflow_stroke_side', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), buffer.getvalue())
        flow.record_stroke_measure(shot, result, metadata['inspection_id'])
        return [json.dumps(dict(result, shot=shot, player=row['player'], contact_seconds=row['seconds'],
                                inspection_id=metadata['inspection_id'])), Image(data=buffer.getvalue(), format='jpeg')]

    @server.tool()
    def workflow_strokes(video_path: str, strokes: list[dict], revision_reason: str = '') -> dict:
        """return_ledger step: forehand or backhand for every counted return of the players in stroke_labels_for,
        each from its own workflow_shot_frames view: {"shot": "P2S3", "label": "forehand" | "backhand",
        "actor_facing": "toward camera" | "away from camera", "contact_side_image": "image-left" | "image-right"
        (where the racket meets the ball relative to the hitter's body IN THE IMAGE), "contact_seconds": the
        contact frame, "key_frames_inspection_id": the view showing it, "note": what the frames show}. The tool
        mirrors the image side for a player facing the camera (a player beyond the net faces it: his right is
        image-left) and checks the label against his hand. A facing that contradicts his court end needs
        "facing_note".
        A STABLE workflow_stroke_side measurement decides the label: it must have been taken within two frames of
        your contact_seconds (re-run workflow_stroke_side with contact_seconds otherwise), and a label against it is
        refused unless "measurement_override": "posed person is not the hitter" AND the measurement's own
        hitter_check shows the posed person away from the measured hitter. An "uncertain" or "unavailable"
        measurement leaves the label to the frames. "measurement_note" is optional context. Only listed shots that
        are returns can be labelled. Recording a shot again needs revision_reason."""
        return flow.set_strokes(video_path, strokes, revision_reason)

    @server.tool()
    def workflow_occurrences(video_path: str, rows: list[dict], replace: bool = False) -> dict:
        """distinct_entities step: one row per occurrence over the whole video:
        {"id": "O1", "seconds": t, "description": "appearance", "inspection_id": a magnified view
        showing it within 0.5 s}. Rows are added (replace=true starts over)."""
        return flow.occurrences(video_path, rows, replace)

    @server.tool()
    def workflow_groups(video_path: str, groups: dict) -> dict:
        """distinct_entities step: {"name": {"members": [occurrence ids], "features": "what
        distinguishes this entity"}}; every occurrence in exactly one group. Similar clothing is
        not the same person; two occurrences at the same time in different places are different."""
        return flow.groups(video_path, groups)

    @server.tool()
    def workflow_answer(video_path: str, operation: str, labels: list[str] | None = None,
                        value: str | None = None, derivation: str = '') -> dict:
        """Compute the answer from the recorded steps; lists missing steps instead while any remain.
        quick_events: count (included events) | sum (sum of label values) | count_labels (included
        events with one of labels) | percent (100 * count_labels / included, rounded).
        subject_at_end: rank (1 + subjects ahead) | free (value + derivation).
        bounce_ledger: bounce_zone (labels [point, k, from_end|from_start]) | most_frequent (labels [point]) |
        option (labels [bounce_zone or most_frequent, ...]; value: the option letter naming the computed zone;
        derivation quoting it).
        return_ledger: returns (labels [player]: his shots answering the opponent, serves excluded) |
        returns_with (labels [player, forehand|backhand]) | ratio (labels [player, forehand|backhand]: percent of
        his returns, rounded half up) | option (labels [returns|returns_with|ratio, player, ...]; value: the option
        letter stating the computed number; derivation quoting it).
        distinct_entities: groups. other: free (value + derivation). In a labelling pass: labels.
        End your reply with the returned final_line."""
        return flow.answer(video_path, operation, labels, value, derivation)

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    create_server(args.workspace).run(transport='stdio')
