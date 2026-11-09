"""Workflow harness, volleyball_contact_v4: volleyball_contact_v3 plus (workflow.py, contacts.py): a block whose ball
path is not measured needs block_evidence (a magnified view of the block frame +-1 showing the ball meeting the hands,
and the ball's direction before and after on frames of that view); two successive touches by different players
closer in time than the ball can fly between their bodies (at its measured speed) need a workflow_touch_view of both
touches (start_seconds) and both_touches_evidence; workflow_ball_track reports each candidate's strongest junction,
and a candidate with a measured turn is dismissed only with unchanged_evidence.

Workflow harness, volleyball_contact_v3: volleyball_contact_v2 plus (workflow.py, people.py, contacts.py): people
near the ball without a track at a contact (tracks absent there whose own boxes within 0.5 s put the ball in reach,
and person detections no track covers) are listed, shown in workflow_touch_view and must be ruled out; a player
credited without a track at the contact needs an identity_view; a block needs direction_frames and a measured
change of the ball's path (or a measurement_note); workflow_net marks the net so the ball's side is measured at every
hit, and a hit on the other team's side or without the ball coming over needs a rule_exception.

Workflow harness, volleyball_contact_v2: the contact_ledger family with every touch tied to a measured body
and to the rally's structure. workflow_player_tracks reads a SAM3 "person" result (people.py) and the registry links
each player to the person tracks that follow them; a hit or block names the player and the track, the ball must be
within that body's reach (relative to the player's own size in the image), every other person within reach is ruled
out after a workflow_touch_view, each rally has exactly one end contact with nothing after it, and the three-hit,
double-hit and block rules are enforced unless an exception with frame evidence is given (workflow.py).

The first contact_ledger harness: tilt_box_v1 plus the contact_ledger family (ball contacts in a
volleyball rally: players registered per team, a volleyball ball tracker with camera-pan compensation listing
contact candidates, every candidate viewed frame by frame, every contact recorded, the answer computed; contacts.py).

Workflow harness, tilt_box_v1: tennis_bounce_v1 plus the tilt_ledger family (where a hidden ball ends up in
a box that is tilted again and again: the box's pose measured in every frame from its SAM3 mask, every tilt
recorded with its lower edges, the final corner computed; box.py).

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
        in a rally: the zone of a given bounce of a point, or the most frequent zone), tilt_ledger (where a loose
        object such as a ball ends up inside a container that is tilted or turned, even hidden under a lid: the
        corner it rests at), contact_ledger (ball contacts in a volleyball rally or a similar team net game: how
        many times the ball is hit, how many different players of a team touch it or do not, the team order of
        touches), distinct_entities (how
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
        """bounce_ledger step: the court's four OUTER (doubles) corners in source pixels, in the order far-left,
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
        """bounce_ledger step: each point the question needs: {"point": 1, "start_seconds", "end_seconds", "shots":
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


    # -- tilt ledger -----------------------------------------------------------------------------
    def _pose_frames(video, indices):
        import cv2
        cap = cv2.VideoCapture(video['decode_path'])
        frames = {}
        for i in sorted(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if ok:
                frames[i] = frame
        cap.release()
        return frames

    def _sam3_root(results_path):
        workspace = Path(flow.workspace).resolve()
        root = (workspace / results_path).resolve(strict=True)
        if not root.is_relative_to(workspace):
            raise ValueError('results_path must be a SAM3 result inside this session (from sam3_status)')
        return root

    @server.tool()
    def workflow_object_start(video_path: str, corner: str, seconds: float, xy: list[float], inspection_id: str,
                              note: str) -> dict:
        """tilt_ledger step: where the loose object (the ball) is when last seen before it is hidden or the tilting
        starts. corner in camera terms: far-left | far-right | near-right | near-left (near = the side toward the
        camera, i.e. the bottom of the image; far = the top of the image; left/right as the image shows, whoever
        holds the box). seconds + xy (source pixels): the frame and point; inspection_id: a view showing it."""
        return flow.object_start(video_path, corner, seconds, xy, inspection_id, note)

    @server.tool(structured_output=False)
    def workflow_box_pose(video_path: str, results_path: str, rest_start_seconds: float, rest_end_seconds: float,
                          track_id: str | None = None) -> list:
        """tilt_ledger step: MEASURE the container's pose in every frame from its SAM3 mask (sam3_submit with a
        prompt such as "wooden box", then pass the results_path that sam3_status returns; track_id if several
        objects were found). rest_start/end_seconds: an interval where the closed container stands still on the
        table, untouched by tilting (the reference). Returns a plot of three signals against time with the rest
        range as a grey band - roll (the outline's bottom edge: + = right side lower) and shape (short/long side of
        the rectangle fitted around the outline, unaffected by roll: below rest = the far edge lower, the lid turned
        away; above rest = the near edge lower, the lid turned toward the camera) - and the candidate tilts
        T1.., every run of frames where a signal leaves its rest range, each with its peak and the measured reading.
        Show every candidate with workflow_tilt_frames."""
        import cv2
        import numpy as np
        import box as B
        video = inspector._load(video_path)
        root = _sam3_root(results_path)
        manifest, masks = B.load_masks(root, track_id)
        if not masks:
            raise ValueError('No masks in that SAM3 result' + (f' for track {track_id}' if track_id else ''))
        seconds = {}
        for i in masks:
            record = json.loads((root / 'frames' / f'{i:06d}.json').read_text())
            seconds[i] = float(record['seconds'])
        vidx = {i: min(range(len(video['elapsed'])), key=lambda k: abs(video['elapsed'][k] - s)) for i, s in seconds.items()}
        frames = _pose_frames(video, set(vidx.values()))
        grey = {i: cv2.cvtColor(frames[v], cv2.COLOR_BGR2GRAY) for i, v in vidx.items() if v in frames}
        values = B.series(grey, masks)
        a, b = float(rest_start_seconds), float(rest_end_seconds)
        rest = [i for i in values if a <= seconds[i] <= b]
        if len(rest) < 5:
            raise ValueError(f'Only {len(rest)} masked frames between {a} and {b} s; give a longer rest interval')
        ref = B.rest_reference(values, rest)
        elapsed = {i: seconds[i] for i in values}
        cands = B.candidates(values, ref, rest, elapsed)
        flow.set_pose(dict(results_path=str(root), track_id=track_id, rest=[a, b], reference=ref, candidates=cands,
                           frame_seconds={str(i): round(s, 4) for i, s in elapsed.items()},
                           video_index={str(i): v for i, v in vidx.items()},
                           values={str(i): {k: values[i][k] for k in ('box', 'roll_deg', 'aspect')}
                                   for i in values}))
        img = B.plot(values, ref, [elapsed[i] if i in elapsed else 0 for i in range(max(values) + 1)], cands)
        jpeg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        summary = [dict(candidate=c['candidate'], start_seconds=c['start_seconds'], end_seconds=c['end_seconds'],
                        peak_seconds=c['peak_seconds'], measured_reading=c['measured_reading'],
                        peak={k: v['from_rest'] for k, v in c['peak_deviation'].items()}) for c in cands]
        return [json.dumps(dict(masked_frames=len(values), rest_frames=len(rest),
                                rest_reference={k: v for k, v in ref.items() if k != 'bottom_y'},
                                candidates=summary,
                                note='Grey band = the range seen at rest; shaded = candidate tilts. The measured '
                                     'reading is a guide: decide every lower edge from the frames '
                                     '(workflow_tilt_frames), then workflow_tilts.')),
                Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def workflow_tilt_frames(video_path: str, candidate: str | None = None, start_seconds: float | None = None,
                             end_seconds: float | None = None) -> list:
        """tilt_ledger step: frames of one candidate tilt (or any interval), the first tile the container AT REST
        for comparison, then up to 11 frames across the tilt. Drawn on each: the SAM3 outline (green), its fitted
        bottom edge (red: sloping down to one side = that side lower) and the rectangle fitted around it (blue:
        its short/long shape flattens when the far edge is lower, fills out when the near edge is lower), with the
        measured values and reading. Compare each tile with the rest tile: a lid that
        shrinks or vanishes (only the front face left) = far edge lower; a lid that grows while the front face
        shrinks = near edge lower; an outline rotated = that side lower. A box held up level is seen a little more from
        the side than at rest and its outline looks slightly fuller, so judge a tilt by its change from the LEVEL
        frames just before and after it, not by its difference from rest alone. Camera terms: near = toward the camera."""
        import cv2
        import numpy as np
        import box as B
        state = flow.load()
        pose = state.get('pose')
        if not pose:
            raise ValueError('Call workflow_box_pose first')
        cands = {c['candidate']: c for c in pose['candidates']}
        if candidate:
            if candidate not in cands:
                raise ValueError(f'{candidate!r}: not a candidate from workflow_box_pose ({", ".join(cands)})')
            c = cands[candidate]
            half = max((c['end_seconds'] - c['start_seconds']) / 2, 0.2)
            start, end = c['start_seconds'] - half, c['end_seconds'] + half
        else:
            if start_seconds is None or end_seconds is None:
                raise ValueError('Give a candidate or start_seconds and end_seconds')
            start, end = float(start_seconds), float(end_seconds)
        secs = {int(i): s for i, s in pose['frame_seconds'].items()}
        inside = sorted(i for i, s in secs.items() if start <= s <= end)
        if not inside:
            raise ValueError('No measured frames in that interval')
        if len(inside) > 11:
            inside = [inside[round(j * (len(inside) - 1) / 10)] for j in range(11)]
            if candidate and cands[candidate]['peak_frame'] not in inside:
                inside[min(range(11), key=lambda j: abs(inside[j] - cands[candidate]['peak_frame']))] = cands[candidate]['peak_frame']
                inside = sorted(set(inside))
        a, b = pose['rest']
        rest = sorted(i for i, s in secs.items() if a <= s <= b)
        rest_i = rest[len(rest) // 2]
        _, masks = B.load_masks(pose['results_path'], pose.get('track_id'))
        video = inspector._load(video_path)
        vidx = {int(i): v for i, v in pose['video_index'].items()}
        frames = _pose_frames(video, {vidx[i] for i in [rest_i] + inside})
        ref = pose['reference']
        tiles, mapping = [], []
        for n, i in enumerate([rest_i] + inside):
            frame = frames.get(vidx[i])
            if frame is None or i not in masks:
                continue
            mask = masks[i]
            if mask.shape != frame.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0])) > 0
            m = pose['values'][str(i)]
            img = frame.copy()
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (0, 220, 0), 2)
            x0, y0, x1, y1 = m['box']
            if m['roll_deg'] is not None:
                ys, xs = np.nonzero(mask)
                cx = (x0 + x1) / 2
                cy = max(ys[np.abs(xs - cx) < 3].max() if (np.abs(xs - cx) < 3).any() else y1, 0)
                k = np.tan(np.radians(m['roll_deg']))
                cv2.line(img, (int(x0), int(cy + k * (x0 - cx))), (int(x1), int(cy + k * (x1 - cx))), (0, 0, 255), 2)
            ys_, xs_ = np.nonzero(mask)
            rect = cv2.minAreaRect(np.stack([xs_, ys_], 1).astype(np.float32))
            cv2.drawContours(img, [cv2.boxPoints(rect).astype(np.int32)], -1, (255, 80, 0), 1)
            pad = 30
            crop = img[max(0, y0 - pad):min(img.shape[0], y1 + pad), max(0, x0 - pad):min(img.shape[1], x1 + pad)]
            crop = cv2.resize(crop, (360, int(360 * crop.shape[0] / max(1, crop.shape[1]))))
            canvas = np.full((300, 360, 3), 30, np.uint8)
            h = min(crop.shape[0], 240)
            canvas[40:40 + h] = crop[:h]
            dev = B.deviations({k: m[k] for k in ('roll_deg', 'aspect')}, ref)
            label = 'REST' if n == 0 else f"{video['elapsed'][vidx[i]]:.2f}s"
            cv2.putText(canvas, f'{label}  roll {m["roll_deg"] or 0:+.1f}  shape {m["aspect"]:.2f} (rest {ref["aspect"]["median"]:.2f})',
                        (4, 16), 0, 0.42, (255, 255, 255), 1)
            cv2.putText(canvas, ', '.join(B.reading(dev))[:58] or 'within rest range', (4, 32), 0, 0.38, (120, 220, 255), 1)
            tiles.append(canvas)
            mapping.append(dict(frame_index=vidx[i], seconds=video['elapsed'][vidx[i]]))
        columns = 4
        blank = np.zeros_like(tiles[0])
        rows = [np.hstack(tiles[r:r + columns] + [blank] * (columns - len(tiles[r:r + columns]))) for r in range(0, len(tiles), columns)]
        jpeg = cv2.imencode('.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        metadata = evidence.register(video_path, 'workflow_tilt_frames', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        shown = [k for k, c in cands.items() if c['start_seconds'] <= end and c['end_seconds'] >= start]
        flow.record_tilt_view(metadata['inspection_id'], shown, [start, end])
        return [json.dumps(dict(inspection_id=metadata['inspection_id'], interval=[round(start, 3), round(end, 3)],
                                candidates_shown=shown,
                                frames=[dict(frame_index=m['frame_index'], seconds=round(m['seconds'], 3)) for m in mapping])),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_tilts(video_path: str, tilts: list[dict], dismissed: list[dict] | None = None,
                       revision_reason: str = '') -> dict:
        """tilt_ledger step: every tilt in time order: {"start_seconds", "end_seconds", "lower": the lower edge(s) in
        camera terms - one or two of far | near | left | right (a corner down = two, e.g. ["far", "right"]),
        "inspection_id": a workflow_tilt_frames view covering it, "seen": what the frames show that makes those
        edges lower}. When the measured reading of a candidate inside the tilt says the opposite edge, look again;
        keep your reading only with "measurement_note" saying why the measurement is wrong there. dismissed:
        [{"candidate", "inspection_id", "reason"}] for candidates where no edge is lower (lifted level, turned flat,
        the mask lost the container). Every candidate must be inside a tilt or dismissed. Returns the corner the
        object rolls to (it goes to the lower side on each axis)."""
        return flow.set_tilts(video_path, tilts, dismissed, revision_reason)

    # -- contact ledger --------------------------------------------------------------------------
    CONTACT_TILE = (320, 200)   # tile size in pixels; the crop is this divided by zoom
    CONTACT_MARGIN = 3          # native frames shown before and after a candidate
    CONTACT_PER_PAGE = 20
    TRACK_SHEET_WIDTH = 800     # px per frame on the person-track sheet
    TOUCH_HALF = 3              # native frames either side of the contact on the touch view
    TOUCH_TILE = 200            # px, square tile per player and frame
    TOUCH_MAX_TRACKS = 6
    TOUCH_MAX_ROWS = 16         # rows of a touch view extended back to an earlier touch (start_seconds)
    UPPER_BODY = 0.6            # touch-view crop: from the reach above the head down to this fraction of the box

    def _track_label(cv2, img, text, x, y, colour, scale=0.4):
        (w, h), _ = cv2.getTextSize(text, 0, scale, 1)
        x = int(min(max(0, x - w / 2), img.shape[1] - w - 2))
        y = int(min(max(h + 2, y), img.shape[0] - 2))
        cv2.rectangle(img, (x - 1, y - h - 2), (x + w + 1, y + 2), (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), 0, scale, colour, 1, cv2.LINE_AA)

    def _labels_at(state, t):
        """{track_id: 'N' or 'N=player'} for the links that hold at t."""
        players = state.get('players') or {}
        frame = flow._frame_seconds(state) if state.get('family') else 0.04
        out = {}
        for pid, p in players.items():
            for link in p.get('tracks', []):
                if link['start_seconds'] - frame <= t <= link['end_seconds'] + frame:
                    out[link['track_id']] = pid
        return out

    @server.tool(structured_output=False)
    def workflow_player_tracks(video_path: str, results_path: str, seconds: list[float] | None = None,
                               prompt: str = 'person') -> list:
        """contact_ledger step: the PERSON TRACKS that follow the players, so each registered player is tied to a
        measured body in every frame. First sam3_submit with prompts ["person"] (it tracks every person through the
        whole video), wait with sam3_status, then pass its results_path here. Returns every track (its label number,
        when it is present, its typical size and place) and a sheet of frames with each person's outline and track
        label drawn (label N = track_id "person:N"); seconds (up to 8) picks the frames, default 6 spread over the
        video. Call it again with other seconds to see where a track ends, restarts under a new number or switches
        to another person (players crossing). Then link each registered player to the track(s) on them in
        workflow_players, each link with the stretch of time where it holds, citing a view where the label is on
        that player. Tracks of people who are not players (referees, coaches, spectators) stay unlinked."""
        import cv2
        import numpy as np
        import people as P
        state = flow.load()
        if state.get('family') != 'contact_ledger':
            raise ValueError('workflow_player_tracks belongs to the contact_ledger workflow; call workflow_start first')
        video = inspector._load(video_path)
        elapsed = video['elapsed']
        root = _sam3_root(results_path)
        boxes, info = P.load(root, video, prompt)
        if not boxes:
            raise ValueError(f'No "{prompt}" masks in that SAM3 result')
        summary = P.summary(boxes, elapsed)
        cleared = flow.set_player_tracks(root, boxes, info, summary)
        if seconds:
            if len(seconds) > 8:
                raise ValueError('seconds: at most 8 frames per sheet')
            indices = sorted({min(range(len(elapsed)), key=lambda k: abs(elapsed[k] - float(s))) for s in seconds})
        else:
            have = sorted(boxes)
            indices = sorted({have[round(j * (len(have) - 1) / 5)] for j in range(6)})
        frames = _pose_frames(video, set(indices))
        state = flow.load()
        tiles, mapping = [], []
        for i in indices:
            img = frames.get(i)
            if img is None:
                continue
            img = img.copy()
            masks = P.masks_at(root, video, i, prompt)
            linked = _labels_at(state, elapsed[i])
            for tid, b in sorted(boxes.get(i, {}).items()):
                colour = P.colour(tid)
                m = masks.get(tid)
                if m is not None:
                    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(img, contours, -1, colour, 1)
                else:
                    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), colour, 1)
            scale = TRACK_SHEET_WIDTH / img.shape[1]
            img = cv2.resize(img, (TRACK_SHEET_WIDTH, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_CUBIC)
            for tid, b in sorted(boxes.get(i, {}).items()):
                text = P.label(tid) + (f'={linked[tid]}' if tid in linked else '')
                _track_label(cv2, img, text, (b[0] + b[2]) / 2 * scale, b[1] * scale - 2, P.colour(tid))
            canvas = np.full((img.shape[0] + 20, img.shape[1], 3), 20, np.uint8)
            canvas[20:] = img
            cv2.putText(canvas, f'f{i} {elapsed[i]:.2f}s', (4, 15), 0, 0.5, (255, 255, 255), 1)
            tiles.append(canvas)
            mapping.append(dict(frame_index=i, seconds=elapsed[i]))
        if not tiles:
            raise ValueError('Could not read those frames')
        columns = 2 if len(tiles) > 1 else 1
        blank = np.zeros_like(tiles[0])
        grid = [np.hstack(tiles[r:r + columns] + [blank] * (columns - len(tiles[r:r + columns])))
                for r in range(0, len(tiles), columns)]
        jpeg = cv2.imencode('.jpg', np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        metadata = evidence.register(video_path, 'workflow_player_tracks', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        return [json.dumps(dict(inspection_id=metadata['inspection_id'], results_path=str(root), prompt=prompt,
                                frames_shown=[dict(frame_index=m['frame_index'], seconds=round(m['seconds'], 3))
                                              for m in mapping],
                                tracks=summary, players_cleared=cleared,
                                note='Label N = track_id "' + prompt + ':N" (N=id once linked to a registered player). '
                                     'A track can end and restart under a new number, or switch to another person '
                                     'when people cross: link each stretch separately in workflow_players. Seconds '
                                     'ranges are where the track has a mask.')),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_players(video_path: str, players: list[dict], revision_reason: str = '') -> dict:
        """contact_ledger step (after workflow_player_tracks): register EVERY player of each team on court, from
        views that show them: [{"id": "a short id, e.g. the shirt number with a team prefix", "team": "a team label
        used consistently (e.g. the shirt colour)", "description": "features that tell this player apart: shirt
        number, position on court, appearance (shirt, shorts, a libero's different shirt, hair, build)",
        "inspection_id": a MAGNIFIED view showing the player (workflow_contact_frames with roi, or video_frames with
        a tight roi), "tracks": [{"track_id": the person track on this player ("person:N"), "start_seconds",
        "end_seconds": the stretch where that track follows this player, "inspection_id": a workflow_player_tracks,
        workflow_contact_frames or workflow_touch_view view in that stretch with the track's label on this
        player}]}]. A track that switches to another person, or ends and restarts under a new number, is linked
        stretch by stretch; one track cannot be linked to two players at the same time. Only a player no track
        follows may give "no_track_reason" instead of tracks; such a player is credited with a touch only as
        track_id "untracked" with an identity_view (workflow_contacts). A team's
        on-court count comes from this registry, so a player who never touches the ball must be registered too;
        count each team's players in a wide frame before registering. Registering again needs revision_reason."""
        return flow.set_players(video_path, players, revision_reason)

    @server.tool(structured_output=False)
    def workflow_ball_track(video_path: str) -> list:
        """contact_ledger step: MEASURE the ball path with a ball tracker trained on volleyball (WASB-SBDT; under a
        minute on CPU the first time, then cached) and list contact candidates C1.. with their time spans: every
        change of the ball's direction larger than the track's measured noise allows (camera pan is compensated
        from the background, so a pan does not look like a turn), and every stretch where the ball is not detected
        (it is often lost exactly when a player meets it, so a contact can hide there). The ball is detected on
        only part of the frames and the tracker can also fire on other small bright things. Candidates
        over-include; several contacts can lie in one candidate, and contacts can also lie outside every candidate.
        Each candidate gives its strongest_junction (the pair of detections inside it where the ball's velocity
        changes most, with over_bound = that change / the noise bound) and measured_turn: true when that change
        exceeds the bound - the tracker measured the ball changing direction or speed there, as a touch does. A
        candidate with measured_turn true holds a recorded contact, or is dismissed only with unchanged_evidence
        (what its frames show at that junction instead of a player's touch).
        Returns the candidates and a plot: the compensated x and y of the ball against time (dots = detections,
        grey lines = undetected stretches), the velocity-change statistic per junction against its bound, candidates
        shaded. Show every candidate with workflow_contact_frames."""
        import cv2
        import contacts as K
        track = K.tracks(inspector, video_path)
        result = K.analyse(track)
        flow.set_ball_track(dict(candidates=result['candidates'], noise=result['noise'], bound=result['bound'],
                                 pan=result['pan'], detected_frames=result['detected_frames'], frames=result['frames']),
                            K.ball_path(track, range(track['frames'])), K.reference_points(track),
                            K.frame_transforms(track))
        jpeg = cv2.imencode('.jpg', K.plot(track, result), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        return [json.dumps(dict(frames=result['frames'], detected_frames=result['detected_frames'],
                                noise=result['noise'], bound=result['bound'], camera=result['pan'],
                                candidates=result['candidates'], models=track['models'],
                                measured_turns=[c['candidate'] for c in result['candidates'] if c.get('measured_turn')],
                                note='Show every candidate with workflow_contact_frames (every page), then record '
                                     'every contact with workflow_contacts. A candidate is a place to look, not a '
                                     'contact; a candidate in measured_turns holds a measured change of the ball\'s '
                                     'velocity: record its contact or dismiss it with unchanged_evidence.')),
                Image(data=jpeg, format='jpeg')]

    NET_SHEET = 4               # frames of the shot drawn on the net sheet

    @server.tool(structured_output=False)
    def workflow_net(video_path: str, seconds: float, floor_points: list[list[float]] | None = None,
                     team_points: dict | None = None, inspection_id: str = '', not_visible_reason: str = '',
                     more_marks: list[dict] | None = None, revision_reason: str = '') -> list:
        """contact_ledger step (after workflow_players and workflow_ball_track): WHERE THE NET IS, so the ball's side
        of the net is measured at every hit. At one frame (seconds) that a view of yours shows (inspection_id:
        workflow_contact_frames, workflow_player_tracks, workflow_touch_view or video_frames), give floor_points:
        two source-pixel points on the FLOOR directly below the net (where the net posts or the centre line meet the
        floor, far apart), and team_points: {team: a source-pixel point on the floor of that team's half, e.g. at the
        feet of one of its players} for every registered team. The line is carried through the shot with the
        camera-pan compensation. Returns a sheet of frames of that shot with the line drawn back and the detected
        balls coloured by measured side, so check that the line stays on the net. A ball high in the air can look
        as if it were beyond the line, so the tool only calls a side measured when the ball's height cannot explain
        it; the rest is reported as unsure and never blocks. After a scene cut the line no longer holds: add a mark
        for each later shot with more_marks [{"seconds", "floor_points", "team_points", "inspection_id"}]. If no
        frame shows where the net meets the floor, give not_visible_reason instead (the side is then unknown)."""
        import cv2
        import numpy as np
        import contacts as K
        import people as P
        state = flow.load()
        if not state.get('ball_track'):
            raise ValueError('Call workflow_ball_track first')
        video = inspector._load(video_path)
        elapsed = video['elapsed']
        track = K.tracks(inspector, video_path)
        analysis = state['ball_track']
        sigma = float((analysis.get('noise') or {}).get('sigma_px') or 0.0)
        players = state.get('players') or {}
        teams = sorted({p['team'] for p in players.values()})
        requests = [] if floor_points is None else [dict(seconds=seconds, floor_points=floor_points,
                                                           team_points=team_points, inspection_id=inspection_id)]
        requests += list(more_marks or [])
        boxes = flow._people()
        fps = flow._fps(state) if state.get('family') else 25.0
        marks = []
        for k, r in enumerate(requests):
            where = f'mark {k + 1}'
            pts = r.get('floor_points')
            if not (isinstance(pts, list) and len(pts) == 2 and all(isinstance(q, list) and len(q) == 2 for q in pts)):
                raise ValueError(f'{where}: floor_points [[x, y], [x, y]] - two floor points directly below the net')
            if float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])) < 2:
                raise ValueError(f'{where}: the two floor points must be apart')
            tp = r.get('team_points') or {}
            if sorted(tp) != teams:
                raise ValueError(f'{where}: team_points must give a floor point for every registered team ({teams})')
            f = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - float(r.get('seconds'))))
            view = flow._inspection(r.get('inspection_id'), flow.NET_TOOLS)
            if f not in {fr['frame_index'] for fr in view['frames']}:
                raise ValueError(f'{where}: inspection_id must show frame {f} ({elapsed[f]:.2f}s)')
            if f >= track['frames']:
                raise ValueError(f'{where}: frame {f} is outside the ball track')
            a, shot = K.to_reference_xy(track, f, pts[0])
            b, _ = K.to_reference_xy(track, f, pts[1])
            sizes = [P.size(boxes, t, f, fps) for t in boxes.get(f, {})]
            ball_px = P.BALL_SIZE * float(np.median(sizes)) if sizes else 0.0
            margin = round(3 * sigma + ball_px, 2)
            sign = {}
            n = np.array([-(b[1] - a[1]), b[0] - a[0]])
            n = n / np.hypot(*n)
            for team, q in tp.items():
                qr, _ = K.to_reference_xy(track, f, q)
                d = float(n @ (np.asarray(qr) - np.asarray(a)))
                if abs(d) <= margin:
                    raise ValueError(f'{where}: the point of team {team} lies on the net line (within {margin} px); '
                                     'give a floor point well inside that team\'s half')
                sign[team] = 1 if d > 0 else -1
            marks.append(dict(seconds=round(elapsed[f], 3), frame=f, shot=shot, a=[round(v, 2) for v in a],
                              b=[round(v, 2) for v in b], sign=sign, margin=margin, height_px=video['height'],
                              inspection_id=r['inspection_id'], points=pts, team_points=tp))
        net = flow.set_net(video_path, marks, not_visible_reason, revision_reason)
        if not marks:
            return [json.dumps(dict(net='not marked', reason=net['not_visible'],
                                    note='The ball\'s side is unknown everywhere; nothing is checked.'))]
        state = flow.load()
        tiles, mapping = [], []
        ref = K.to_reference(track)
        for m in marks:
            first, last = next((a_, b_) for a_, b_ in K.shots(track) if a_ <= m['frame'] <= b_)
            picks = sorted({first + round(j * (last - first) / (NET_SHEET - 1)) for j in range(NET_SHEET)} | {m['frame']})
            images = _pose_frames(video, set(picks))
            for i in picks:
                img = images.get(i)
                if img is None:
                    continue
                img = img.copy()
                inv = np.linalg.inv(ref[i])
                ends = [K._apply(inv, m['a']), K._apply(inv, m['b'])]
                d = ends[1] - ends[0]
                p0, p1 = ends[0] - 3 * d, ends[1] + 3 * d
                cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (255, 255, 0), 1, cv2.LINE_AA)
                for g, dist, tms, app in flow.ball_sides(state, max(first, i - 12), min(last, i + 12)):
                    xy = K._apply(inv, flow._ball_ref()[g][:2])
                    colour = (0, 220, 0) if len(tms) == 1 and tms[0] == teams[0] else \
                        (0, 0, 255) if len(tms) == 1 else (0, 220, 255)
                    cv2.circle(img, (int(xy[0]), int(xy[1])), 3, colour, -1)
                canvas = np.full((img.shape[0] + 20, img.shape[1], 3), 20, np.uint8)
                canvas[20:] = img
                cv2.putText(canvas, f'f{i} {elapsed[i]:.2f}s' + (' (marked)' if i == m['frame'] else ''), (4, 15), 0,
                            0.5, (255, 255, 255), 1)
                tiles.append(canvas)
                mapping.append(dict(frame_index=i, seconds=elapsed[i]))
        columns = 2 if len(tiles) > 1 else 1
        blank = np.zeros_like(tiles[0])
        grid = [np.hstack(tiles[r:r + columns] + [blank] * (columns - len(tiles[r:r + columns])))
                for r in range(0, len(tiles), columns)]
        jpeg = cv2.imencode('.jpg', np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        metadata = evidence.register(video_path, 'workflow_net', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        rows = flow.ball_sides(state, 0, track['frames'] - 1)
        segments = []
        for g, dist, tms, app in rows:
            label = tms[0] if len(tms) == 1 else 'net or unsure'
            if segments and segments[-1]['side'] == label and g - segments[-1]['to_frame'] <= K.GAP_FRAMES:
                segments[-1]['to_frame'] = g
            else:
                segments.append(dict(side=label, from_frame=g, to_frame=g))
        for seg in segments:
            seg['seconds'] = [round(elapsed[seg.pop('from_frame')], 2), round(elapsed[seg.pop('to_frame')], 2)]
        return [json.dumps(dict(inspection_id=metadata['inspection_id'],
                                marks=[dict(seconds=m['seconds'], shot_first_frame=m['shot'], margin_px=m['margin'],
                                            sides={t: ('positive' if v > 0 else 'negative') for t, v in m['sign'].items()})
                                       for m in marks],
                                measured_side_by_detection=segments,
                                note=f'Cyan line = the marked floor line under the net, carried through the shot. '
                                     f'Dots = detected balls: green = measured on {teams[0]}\'s side, red = on the '
                                     f'other side, yellow = at the net or unsure (its height could put it on either '
                                     f'side). Check that the line stays under the net in every frame; if it drifts, '
                                     f'mark again at a frame where it does (revision_reason). Detections only: '
                                     f'where the ball is not detected its side is unknown.')),
                Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def workflow_contact_frames(video_path: str, candidate: str | None = None, start_seconds: float | None = None,
                                end_seconds: float | None = None, page: int = 0, zoom: float = 2.0,
                                roi: list[int] | None = None) -> list:
        """contact_ledger step: EVERY native frame of one candidate (plus 3 frames either side), or of any interval
        (start_seconds/end_seconds), 20 frames per page - view every page. Each tile is magnified (zoom, default 2)
        on the ball: the crop follows the detected ball, or its position interpolated between detections (camera
        pan compensated), so the players near the ball stay in view. The detected ball is circled red; an
        interpolated or held position is marked with a yellow cross (an estimate, not a detection). Once
        workflow_player_tracks has run, each person's track label is drawn small above their head (N = track
        "person:N", N=id once linked to a registered player) and each frame lists the tracks with the ball within
        reach. roi (source pixels [left, top, right, bottom]) shows a fixed region instead, e.g. to register
        players or read shirt numbers. A contact is the frame where the ball meets a hand, arm or other body part
        (or the floor, the net, an antenna): the ball's direction or speed changes there. Returns an inspection_id
        to cite in workflow_contacts (also as block_evidence or unchanged_evidence) and workflow_players."""
        import cv2
        import numpy as np
        import contacts as K
        import people as P
        state = flow.load()
        analysis = state.get('ball_track')
        if not analysis:
            raise ValueError('Call workflow_ball_track first')
        video = inspector._load(video_path)
        elapsed = video['elapsed']
        if candidate:
            cands = {c['candidate']: c for c in analysis['candidates']}
            if candidate not in cands:
                raise ValueError(f'{candidate!r}: not a candidate from workflow_ball_track ({", ".join(cands)})')
            c = cands[candidate]
            first = max(0, c['start_frame'] - CONTACT_MARGIN)
            last = min(len(elapsed) - 1, c['end_frame'] + CONTACT_MARGIN)
            indices = list(range(first, last + 1))
        else:
            if start_seconds is None or end_seconds is None:
                raise ValueError('Give a candidate or start_seconds and end_seconds')
            indices = [i for i, t in enumerate(elapsed) if float(start_seconds) <= t <= float(end_seconds)]
        if not indices:
            raise ValueError('No frames in that interval')
        pages = -(-len(indices) // CONTACT_PER_PAGE)
        if not 0 <= page < pages:
            raise ValueError(f'page 0..{pages - 1}')
        indices = indices[page * CONTACT_PER_PAGE:(page + 1) * CONTACT_PER_PAGE]
        zoom = min(6.0, max(1.0, float(zoom)))
        tw, th = CONTACT_TILE
        cw, ch = min(video['width'], int(round(tw / zoom))), min(video['height'], int(round(th / zoom)))
        if roi is not None:
            if len(roi) != 4 or not 0 <= roi[0] < roi[2] <= video['width'] or not 0 <= roi[1] < roi[3] <= video['height']:
                raise ValueError('roi: [left, top, right, bottom] inside the frame (source pixels)')
        track = K.tracks(inspector, video_path)
        path = K.ball_path(track, indices)
        boxes = flow._people() if state.get('player_tracks') else {}
        fps = flow._fps(state)
        sides = {g: (teams, app) for g, d, teams, app in flow.ball_sides(state, indices[0], indices[-1])} \
            if (state.get('net') or {}).get('marks') else {}
        cap = cv2.VideoCapture(video['decode_path'])
        cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
        tiles, mapping, rows = [], [], []
        for i in indices:
            ok, frame = cap.read()
            if not ok:
                break
            p = path.get(i)
            if roi is not None:
                x0, y0, x1, y1 = [int(v) for v in roi]
            else:
                cx, cy = (p[0], p[1]) if p else (video['width'] / 2, video['height'] / 2)
                x0 = int(min(max(0, round(cx - cw / 2)), video['width'] - cw))
                y0 = int(min(max(0, round(cy - ch / 2)), video['height'] - ch))
                x1, y1 = x0 + cw, y0 + ch
            scale = min(tw / (x1 - x0), th / (y1 - y0))
            tile = cv2.resize(frame[y0:y1, x0:x1], (int(round((x1 - x0) * scale)), int(round((y1 - y0) * scale))),
                              interpolation=cv2.INTER_CUBIC)
            if p:
                bx, by = int(round((p[0] - x0) * scale)), int(round((p[1] - y0) * scale))
                if p[2] == 'detected':
                    cv2.circle(tile, (bx, by), int(5 * scale), (0, 0, 255), 1)
                else:
                    r = int(3 * scale)
                    cv2.line(tile, (bx - r, by - r), (bx + r, by + r), (0, 220, 255), 1)
                    cv2.line(tile, (bx - r, by + r), (bx + r, by - r), (0, 220, 255), 1)
            reach_here = []
            if boxes.get(i):
                linked = _labels_at(state, elapsed[i])
                for tid, b in sorted(boxes[i].items()):
                    if p:
                        e = P.envelope(b, P.size(boxes, tid, i, fps))
                        if e[0] <= p[0] <= e[2] and e[1] <= p[1] <= e[3]:
                            reach_here.append(tid)
                    hx, hy = (b[0] + b[2]) / 2, b[1]
                    if x0 <= hx <= x1 and y0 - 10 <= hy <= y1:
                        text = P.label(tid) + (f'={linked[tid]}' if tid in linked else '')
                        _track_label(cv2, tile, text, (hx - x0) * scale, max(10, (hy - y0) * scale - 2),
                                     P.colour(tid), 0.35)
            inside = [c['candidate'] for c in analysis['candidates'] if c['start_frame'] <= i <= c['end_frame']]
            canvas = np.full((th + 18, tw, 3), 20, np.uint8)
            canvas[18:18 + tile.shape[0], :tile.shape[1]] = tile
            label = f'f{i} {elapsed[i]:.2f}s ' + (p[2][:6] if p else 'no ball') + (' ' + ','.join(inside) if inside else '')
            cv2.putText(canvas, label, (3, 13), 0, 0.42, (255, 255, 255), 1)
            tiles.append(canvas)
            mapping.append(dict(frame_index=i, seconds=elapsed[i], roi=[x0, y0, x1, y1], scale=round(scale, 3)))
            rows.append(dict(frame_index=i, seconds=round(elapsed[i], 3), roi=[x0, y0, x1, y1],
                             ball=None if not p else dict(xy=[round(p[0], 1), round(p[1], 1)], how=p[2]),
                             **({'tracks_in_reach': reach_here} if boxes else {}),
                             **({'ball_side': (sides[i][0][0] if len(sides[i][0]) == 1 else 'net or unsure')
                                 if i in sides else 'unknown'} if state.get('net') else {})))
        cap.release()
        if not tiles:
            raise ValueError('Could not read those frames')
        columns = 5
        blank = np.zeros_like(tiles[0])
        grid = [np.hstack(tiles[r:r + columns] + [blank] * (columns - len(tiles[r:r + columns])))
                for r in range(0, len(tiles), columns)]
        jpeg = cv2.imencode('.jpg', np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        metadata = evidence.register(video_path, 'workflow_contact_frames', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        span = [mapping[0]['seconds'], mapping[-1]['seconds']]
        flow.record_contact_view(metadata['inspection_id'], span)
        shown = [c['candidate'] for c in analysis['candidates']
                 if c['start_seconds'] <= span[1] and c['end_seconds'] >= span[0]]
        return [json.dumps(dict(inspection_id=metadata['inspection_id'], page=page, pages=pages,
                                interval=[round(s, 3) for s in span], candidates_shown=shown, frames=rows,
                                to_source='source x = roi left + tile x / scale; source y = roi top + (tile y - 18) / scale',
                                note='Consecutive native frames, left to right then down.' +
                                     ('' if boxes else ' Run workflow_player_tracks to see person track labels.') +
                                     (f' View the other pages too (page 0..{pages - 1}).' if pages > 1 else ''))),
                Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def workflow_touch_view(video_path: str, seconds: float, track_ids: list[str] | None = None,
                            ball_xy: list[float] | None = None, start_seconds: float | None = None) -> list:
        """contact_ledger step: WHO touched the ball at a contact. For the contact frame (seconds) and 3 native
        frames either side, side-by-side magnified crops (one column per person, one row per frame, the contact
        frame marked), with the ball marked (red circle = detected, yellow cross = estimated). The columns are
        every person who can have touched the ball - the same set workflow_contacts checks: each person track with
        the ball within reach at that frame; each track ABSENT at the contact (broken or ending there) whose own
        boxes just before or after put the ball within its reach (its predicted box drawn dashed); each person a
        detector finds near the ball that no track covers ("untracked:N"); and always a last column "untracked
        region": the area where any body that could meet the ball must stand, with every track's outline drawn -
        a body there without an outline has no track. track_ids adds other tracks to compare. ball_xy: the
        source-pixel ball point at the contact if the tracker's is wrong (as in workflow_contacts). Look at each
        person in turn: whose hands, arms or body does the ball meet, and does the ball change direction there? A
        person whose hands stay away from the ball, or past whom the ball flies above, beside or behind unchanged,
        did not touch it - even if they jumped. start_seconds: begin the rows earlier, at an earlier touch (at most
        16 rows), so that two touches close together are seen in one view - add the earlier player's track with
        track_ids. Cite the returned inspection_id as touch_inspection_id (and, for a player without a track at the
        contact, as identity_view.inspection_id; for a block whose ball path is not measured, as
        block_evidence.inspection_id) in workflow_contacts."""
        import cv2
        import numpy as np
        import people as P
        state = flow.load()
        if not state.get('player_tracks') or not state.get('ball_track'):
            raise ValueError('Run workflow_player_tracks and workflow_ball_track first')
        video = inspector._load(video_path)
        elapsed = video['elapsed']
        f, used, reach, ball = flow.touch_candidates(video_path, float(seconds), ball_xy)
        absent, untracked = flow.people_near(video_path, f, ball, used)
        boxes = flow._people()
        fps = flow._fps(state)
        first = max(0, f - TOUCH_HALF)
        if start_seconds is not None:
            first = min(first, flow._frame_of(video, float(start_seconds)))
        frames = list(range(first, min(len(elapsed) - 1, f + TOUCH_HALF) + 1))
        if len(frames) > TOUCH_MAX_ROWS:
            raise ValueError(f'start_seconds {start_seconds} gives {len(frames)} rows; at most {TOUCH_MAX_ROWS} '
                             f'(start no earlier than {elapsed[max(0, f + TOUCH_HALF - TOUCH_MAX_ROWS + 1)]:.3f}s)')
        tracks = sorted(reach) + sorted(absent) + sorted(untracked)
        for t in track_ids or []:
            if t not in tracks:
                if not P.present(boxes, t, frames):
                    raise ValueError(f'{t}: no mask of this track in the rows ({elapsed[frames[0]]:.3f}-'
                                     f'{elapsed[frames[-1]]:.3f}s)')
                tracks.append(t)
        if len(tracks) > TOUCH_MAX_TRACKS:
            raise ValueError(f'{len(tracks)} people to compare ({", ".join(tracks)}); at most {TOUCH_MAX_TRACKS} per '
                             'view - leave out the extra track_ids')
        path = flow._ball_path()
        point = (lambda g: (float(ball_xy[0]), float(ball_xy[1]), 'given')) if ball_xy is not None else path.get
        at = point(f)
        regions, kinds = {}, {}

        def square(x0, y0, x1, y1):
            side = max(x1 - x0, y1 - y0)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            x0, x1 = max(0, cx - side / 2), min(video['width'], cx + side / 2)
            y0, y1 = max(0, cy - side / 2), min(video['height'], cy + side / 2)
            return [int(x0), int(y0), int(max(x1, x0 + 2)), int(max(y1, y0 + 2))]
        for tid in tracks:
            if tid in untracked:
                b = untracked[tid]['box']
                e = P.envelope(b, untracked[tid]['size_px'])
                regions[tid], kinds[tid] = square(e[0], e[1], e[2], b[1] + UPPER_BODY * (b[3] - b[1])), 'untracked'
                continue
            if tid in absent:
                b, e = absent[tid]['box'], absent[tid]['envelope']
                regions[tid], kinds[tid] = square(e[0], e[1], e[2], b[1] + UPPER_BODY * (b[3] - b[1])), 'absent'
                continue
            xs0, ys0, xs1, ys1 = [], [], [], []
            for g in frames:
                b = boxes.get(g, {}).get(tid)
                if not b:
                    continue
                e = P.envelope(b, P.size(boxes, tid, g, fps))
                xs0.append(e[0]); ys0.append(e[1]); xs1.append(e[2]); ys1.append(b[1] + UPPER_BODY * (b[3] - b[1]))
            regions[tid], kinds[tid] = square(min(xs0), min(ys0), max(xs1), max(ys1)), 'track'
        zone, _ = (P.reach_region(boxes, f, at, fps, (video['width'], video['height'])) if at else (None, None))
        if zone:
            regions[flow.UNTRACKED] = square(*zone)
            kinds[flow.UNTRACKED] = 'region'
            tracks.append(flow.UNTRACKED)
        if not tracks:
            raise ValueError(f'No ball position at {elapsed[f]:.3f}s and no person near it; give ball_xy')
        images = _pose_frames(video, set(frames))
        linked = _labels_at(state, elapsed[f])
        T = TOUCH_TILE
        header = np.full((34, T * len(tracks) + 70, 3), 20, np.uint8)
        for k, tid in enumerate(tracks):
            if kinds[tid] == 'region':
                text, colour = 'untracked region', (200, 200, 200)
            elif kinds[tid] == 'untracked':
                text, colour = tid, (200, 200, 200)
            else:
                text = f'track {P.label(tid)}' + (f' = {linked[tid]}' if tid in linked else ' (unlinked)') + \
                    (' ABSENT' if kinds[tid] == 'absent' else '')
                colour = P.colour(tid)
            cv2.putText(header, text, (70 + k * T + 4, 22), 0, 0.42, colour, 1, cv2.LINE_AA)
        rows_img, mapping = [header], []
        for g in frames:
            row = np.full((T, T * len(tracks) + 70, 3), 20, np.uint8)
            cv2.putText(row, f'f{g}', (4, T // 2 - 8), 0, 0.45, (255, 255, 255), 1)
            cv2.putText(row, f'{elapsed[g]:.2f}s', (4, T // 2 + 10), 0, 0.4, (255, 255, 255), 1)
            if g == f:
                cv2.putText(row, 'CONTACT', (2, T // 2 + 30), 0, 0.4, (0, 200, 255), 1)
            image = images.get(g)
            for k, tid in enumerate(tracks):
                x0, y0, x1, y1 = regions[tid]
                if image is None:
                    continue
                scale = min(T / (x1 - x0), T / (y1 - y0))
                tile = cv2.resize(image[y0:y1, x0:x1], (int(round((x1 - x0) * scale)), int(round((y1 - y0) * scale))),
                                  interpolation=cv2.INTER_CUBIC)
                to_tile = lambda x, y: (int(round((x - x0) * scale)), int(round((y - y0) * scale)))
                if kinds[tid] == 'region':
                    for other, b in sorted(boxes.get(g, {}).items()):   # every track's box: untracked bodies have none
                        cv2.rectangle(tile, to_tile(b[0], b[1]), to_tile(b[2], b[3]), P.colour(other), 1)
                    if g == f:
                        for uid, u in untracked.items():
                            ub = u['box']
                            cv2.rectangle(tile, to_tile(ub[0], ub[1]), to_tile(ub[2], ub[3]), (255, 255, 255), 1)
                            cv2.putText(tile, uid.split(':')[-1], to_tile(ub[0], ub[1] - 2), 0, 0.35, (255, 255, 255), 1)
                elif kinds[tid] == 'untracked' and g == f:
                    ub = untracked[tid]['box']
                    cv2.rectangle(tile, to_tile(ub[0], ub[1]), to_tile(ub[2], ub[3]), (255, 255, 255), 1)
                p = point(g)
                if p:
                    bx, by = (p[0] - x0) * scale, (p[1] - y0) * scale
                    if 0 <= bx < tile.shape[1] and 0 <= by < tile.shape[0]:
                        bx, by = int(round(bx)), int(round(by))
                        if p[2] == 'detected':
                            cv2.circle(tile, (bx, by), max(4, int(4 * scale)), (0, 0, 255), 1)
                        else:
                            r = max(4, int(3 * scale))
                            cv2.line(tile, (bx - r, by - r), (bx + r, by + r), (0, 220, 255), 1)
                            cv2.line(tile, (bx - r, by + r), (bx + r, by - r), (0, 220, 255), 1)
                    else:
                        cv2.putText(tile, 'ball off crop', (3, tile.shape[0] - 5), 0, 0.35, (0, 220, 255), 1)
                if kinds[tid] in ('track', 'absent'):
                    b = boxes.get(g, {}).get(tid)
                    if b:   # a small mark above this player's head tells which body in the crop is the track
                        hx, hy = to_tile((b[0] + b[2]) / 2, b[1])
                        cv2.drawMarker(tile, (hx, max(4, hy - 4)), P.colour(tid), cv2.MARKER_TRIANGLE_DOWN, 8, 1)
                    else:
                        cv2.putText(tile, 'no mask', (3, 12), 0, 0.35, (200, 200, 200), 1)
                        if kinds[tid] == 'absent':
                            pb = absent[tid]['box']
                            (ax, ay), (bx2, by2) = to_tile(pb[0], pb[1]), to_tile(pb[2], pb[3])
                            for xx in range(ax, bx2, 6):   # the predicted box, dashed
                                cv2.line(tile, (xx, ay), (min(xx + 3, bx2), ay), P.colour(tid), 1)
                                cv2.line(tile, (xx, by2), (min(xx + 3, bx2), by2), P.colour(tid), 1)
                            for yy in range(ay, by2, 6):
                                cv2.line(tile, (ax, yy), (ax, min(yy + 3, by2)), P.colour(tid), 1)
                                cv2.line(tile, (bx2, yy), (bx2, min(yy + 3, by2)), P.colour(tid), 1)
                row[:tile.shape[0], 70 + k * T:70 + k * T + tile.shape[1]] = tile
                cv2.rectangle(row, (70 + k * T, 0), (70 + (k + 1) * T - 1, T - 1), (60, 60, 60), 1)
                mapping.append(dict(frame_index=g, seconds=elapsed[g], roi=regions[tid], track_id=tid,
                                    scale=round(scale, 3)))
            rows_img.append(row)
        if not mapping:
            raise ValueError('Could not read those frames')
        jpeg = cv2.imencode('.jpg', np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        metadata = evidence.register(video_path, 'workflow_touch_view', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping,
            track_ids=tracks), jpeg)
        flow.record_touch_view(metadata['inspection_id'], f, frames, tracks)
        return [json.dumps(dict(inspection_id=metadata['inspection_id'], contact_frame=f,
                                contact_seconds=round(elapsed[f], 3), ball=used,
                                in_reach={k: dict(player=linked.get(k), outside_by_sizes=v['best']['outside_by_sizes'])
                                          for k, v in reach.items()},
                                absent_at_contact={k: dict(player=linked.get(k), how=v['how'])
                                                   for k, v in absent.items()},
                                untracked={k: dict(box=v['box'], track_box_cover=v['covered']) for k, v in untracked.items()},
                                columns=[dict(track_id=t, kind=kinds[t], player=linked.get(t), roi=regions[t])
                                         for t in tracks],
                                note='Rows: consecutive native frames (contact frame marked); columns: one person '
                                     'each (a triangle marks a track\'s head; ABSENT = the track has no mask at the '
                                     'contact, its predicted box dashed), untracked:N = a person no track covers, and '
                                     'the untracked region with every track\'s box drawn: a body there without a box '
                                     'has no track. For each person say whether the ball meets them; everyone listed '
                                     'here other than the player you credit needs that evidence in '
                                     'others_not_touching.')),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_contacts(video_path: str, contacts: list[dict], dismissed: list[dict] | None = None,
                          rallies: int = 1, revision_reason: str = '') -> dict:
        """contact_ledger step: EVERY contact of the ball in time order: {"seconds": the frame where it happens,
        "kind", "inspection_id": a workflow_contact_frames view covering it, "seen": what the frames show - the body
        part meeting the ball, the ball's direction before and after}. Kinds: hit (a player plays the ball) | block
        (a player at the net touches the ball the other team has just hit; it does not count toward that team's
        three hits) | toss (released from the player's own hands before striking it, e.g. before a serve; the
        strike that follows is the hit) | fake (a jump, block attempt or swing the ball does not change direction
        at) | net (the ball touches the net and play goes on) | other; and the END of a rally, when the ball is dead:
        floor (it lands on the floor) | out (it lands or touches anything outside the court, an antenna included) |
        net_fault (play stops at the net) | other_end (play stopped otherwise, or the video leaves the rally before
        the ball is dead). rallies: how many rallies the question covers (usually 1); exactly one end per rally,
        and nothing is recorded after the last end (dismiss those candidates: the ball is out of play).
        A hit or block also needs "player_id" (a registered player), "track_id" (the person track on that player at
        the contact; its link to the player must hold then), "direction_changed": true, and "identity_check": which
        of the player's registered features you see in a magnified view ("identity_inspection_id", default the
        contact's own view, within 1 s). The tool checks that the ball is within that body's reach (measured from
        the player's own size in the image); when the ball position there is only estimated, "seen" must say where
        it meets the body, and "ball_xy" (source pixels) can give the point the frames show. The tool also lists
        everyone who can have touched the ball: the tracks within reach, tracks absent at the contact whose boxes
        just before or after put the ball within reach, and people near the ball no track covers (untracked:N).
        When anyone besides the credited player is listed, give "touch_inspection_id" (workflow_touch_view of that
        moment; its columns are that list) and "others_not_touching": {track_id or untracked:N: the frame evidence
        that the ball did not meet that person} for every other one. When the player's own track is absent at the
        contact, give the absent linked track, or track_id "untracked", plus "identity_view": {"inspection_id": a
        magnified view showing the contact frame, "features": the registered features you see on that player,
        "position": where the player is relative to team-mates, naming at least one by registered id}; the
        identity is then recorded as resting on that view. A touch where the tracker measured no change of
        direction needs "measurement_note". A block also needs "direction_frames": {"before_seconds",
        "after_seconds", "inspection_id"} - frames (within 1 s) showing the ball coming toward the blocker and
        leaving in a new direction or speed; when the measured path shows no change beyond its noise there while
        the ball is detected on both sides, the block is rejected unless "measurement_note" says why the
        measurement misses the touch. When the ball path is NOT measured around the block (too few detections on a
        side), the block also needs "block_evidence": {"inspection_id": a magnified workflow_contact_frames or
        workflow_touch_view showing the block frame and the frame either side, "contact": where the ball meets the
        blocker's hands or arms there, "ball_before": {"seconds": a frame of that view before the block,
        "direction": where the ball is going}, "ball_after": {"seconds", "direction"} likewise after it}; the
        ledger records block_measured false. Two successive touches (hit or block) by DIFFERENT players must be at
        least as far apart in time as the ball needs to fly from one body to the other (the distance between the
        two bodies, or between the two measured ball points, over the ball's measured speed then plus its noise,
        each touch allowed one frame off); a closer pair needs, on the later touch, "touch_inspection_id": a
        workflow_touch_view at the later touch with start_seconds at the earlier one and both players' tracks
        (track_ids), and "both_touches_evidence": how the ball's direction changes at each of the two players,
        naming both. Rally rules: a team hits at most 3 times in a row, no player hits twice in a
        row, a block follows the other team's hit, and a team plays the ball only on its own side of the net (the
        tool measures the ball's side at each hit from workflow_net: a hit while the ball is measured on the other
        team's side, or after it was followed on the other side up to the hit without ever coming over, is
        rejected; an unknown side never blocks and is reported). A ledger breaking one needs "rule_exception":
        {"evidence", "inspection_id"} on that contact.
        dismissed: [{"candidate", "inspection_id": a workflow_contact_frames view of it, "reason"}] for candidates
        that hold no contact. A candidate with measured_turn true (workflow_ball_track: the tracker measured the
        ball's velocity changing at its strongest_junction) is dismissed only with "unchanged_evidence":
        {"inspection_id": a workflow_contact_frames view (or a list of consecutive pages) covering that junction,
        "seen": what the frames show there instead of a player's touch, and that the ball passes without meeting
        anyone}. Every candidate must hold a recorded contact or be dismissed. Recording again needs
        revision_reason."""
        return flow.set_contacts(video_path, contacts, dismissed, rallies, revision_reason)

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
        tilt_ledger: final_corner | option (value: the letter of the option naming the computed corner; derivation
        quoting the corner, the question's number for it, and the option).
        contact_ledger: hits (recorded hits; once a block is recorded, labels ["include_blocks"] or
        ["exclude_blocks"] - whether the question's counting unit counts a block touch as a hit) | team_touchers
        (labels [team]: different registered players of that team with a hit or block) | team_non_touchers (labels
        [team]: registered players of that team minus its touchers) | contact_sequence (the team of each hit in
        order; block labels as for hits) | option (labels [one of those, its labels...]; value: the option letter;
        derivation quoting the computed value).
        bounce_ledger: bounce_zone (labels [point, k, from_end|from_start]) | most_frequent (labels [point]) |
        option (labels [bounce_zone or most_frequent, ...]; value: the option letter naming the computed zone;
        derivation quoting it).
        distinct_entities: groups. other: free (value + derivation). In a labelling pass: labels.
        End your reply with the returned final_line."""
        return flow.answer(video_path, operation, labels, value, derivation)

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    create_server(args.workspace).run(transport='stdio')
