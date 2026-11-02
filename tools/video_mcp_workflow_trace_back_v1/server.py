"""Workflow harness, trace_back_v1: eating_contest_v2 plus the trace_back family (an object followed BACKWARD
from a later moment to the source it leaves; workflow_target, workflow_origin_view, workflow_origin).

Workflow harness, eating_contest_v2: eating_contest_v1 with person_events covering one or more people (items one
person eats, not only several people), and each event recorded at the moment it is complete.

Workflow harness, eating_contest_v1: bouldering_v3 plus the person_events family (each person's events over
time, read from that person's magnified timeline over the whole video; people.py).

Workflow harness, bouldering_v3: bouldering_v2 with the touch frames' inset pairing the object at a clear moment
(an anchor with no limb near it, warped into the current frame) with the current view.

Workflow harness, bouldering_v2: bouldering_v1 with a wider reach and one row per limb across short breaks
(holds.py), touch frames that mark every limb end and inset a magnified view of the object, and more_touches
(another touch recorded inside one row).

Workflow harness, bouldering_v1: tennis_v6 plus the contact_ledger family (touches of hands and feet on
fixed objects such as climbing holds, followed through camera motion; holds.py).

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
        (rank/position/state of one particular subject at a later moment), contact_ledger (touches of a
        person's hands or feet on fixed objects such as climbing holds: the total, or the most on one
        object), person_events (events of one or more particular people over time that take a person seconds or
        longer each, e.g. items a person eats or finishes: how many for a person, or the order across people;
        quick_events is for brief actions), trace_back (which source - person, player, cup - an object seen at
        a later moment came from, e.g. who kicked the ball that ends in the bin), distinct_entities (how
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
        has none), contact_motion (the ball's largest step at the contact; static true = the ball did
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
                                   items=[{k: h[k] for k in ('hit_id', 'contact_seconds', 'points', 'hitter', 'incoming', 'start_of_play', 'contact_motion', 'side')}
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
        ball. Returns tallies; changing a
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
    def workflow_target(video_path: str, identifier: str, features: str, seed_seconds: float,
                        seed_xy: list[float], inspection_id: str) -> dict:
        """trace_back step: the object at the moment the question is about (e.g. the ball in the bin): a name
        for it, its distinguishing features (colours, pattern, markings - what separates it from look-alikes),
        the time and its point (seed_xy, source pixels), citing a magnified view that shows it. Then follow
        it BACKWARD: video_follow_sheet with point_xy/point_seconds = this seed and start_seconds earlier."""
        return flow.subject(video_path, identifier, features, seed_seconds, seed_xy, inspection_id)

    @server.tool(structured_output=False)
    def workflow_origin_view(video_path: str, follow_inspection_id: str, center_seconds: float) -> list:
        """trace_back step: the WHOLE frame (not a crop) at up to 8 tiles of a follow run around center_seconds,
        each with the followed position circled, so the source the object leaves (which person, cup...) can be
        named from the full scene: labels, places in a row, clothing. Cite it in workflow_origin."""
        import io
        import cv2
        import numpy as np
        from PIL import Image as PILImage
        sheet_id, chosen = flow.origin_frames(follow_inspection_id, center_seconds)
        video = inspector._load(video_path)
        cap = cv2.VideoCapture(video['decode_path'])
        scale = 2.0 if max(video['width'], video['height']) < 720 else 1.0
        tiles, mapping = [], []
        for index, seconds, (cx, cy) in chosen:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                continue
            img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            cv2.circle(img, (int(cx * scale), int(cy * scale)), int(18 * scale), (0, 255, 255), 2)
            cv2.putText(img, f'f{index} {seconds:.2f}s', (6, 22), 0, 0.7, (0, 0, 0), 4)
            cv2.putText(img, f'f{index} {seconds:.2f}s', (6, 22), 0, 0.7, (255, 255, 255), 2)
            tiles.append(img)
            mapping.append(dict(frame_index=index, seconds=seconds, followed_xy=[round(cx, 1), round(cy, 1)]))
        cap.release()
        if not tiles:
            raise ValueError('No frames could be read for that follow run')
        columns = min(4, len(tiles))
        rows = [np.hstack(tiles[r:r + columns] + [np.zeros_like(tiles[0])] * (columns - len(tiles[r:r + columns])))
                for r in range(0, len(tiles), columns)]
        buffer = io.BytesIO()
        PILImage.fromarray(cv2.cvtColor(np.vstack(rows), cv2.COLOR_BGR2RGB)).save(buffer, format='JPEG', quality=88)
        jpeg = buffer.getvalue()
        metadata = evidence.register(video_path, 'workflow_origin_view', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        flow.record_origin_view(metadata['inspection_id'], sheet_id)
        return [json.dumps(dict(inspection_id=metadata['inspection_id'], follow_sheet=sheet_id, frames=mapping)),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_origin(video_path: str, origin_seconds: float, source: str, identification: str,
                        origin_view_id: str, follow_inspection_ids: list[str]) -> dict:
        """trace_back step: the moment the followed object leaves its source (a frame of the cited
        workflow_origin_view) and the source as you would answer it (e.g. "the cup on the far right"),
        with identification: what in the full-frame view shows it. follow_inspection_ids: the follow runs that
        carry the object back from the target to this moment (every page viewed). Every crossing, fork and
        low-confidence tile between this moment and the target needs a workflow_identity_check first; a run
        whose check says the object was lost there must be re-seeded and followed again."""
        return flow.origin(video_path, origin_seconds, source, identification, origin_view_id, follow_inspection_ids)

    @server.tool()
    def workflow_identity_check(video_path: str, follow_inspection_id: str, at_seconds: float, verdict: str,
                                features_seen: str, inspection_id: str) -> dict:
        """subject_at_end / trace_back step: at a crossing, fork or (trace_back) low-confidence tile of a
        video_follow_sheet run (any page's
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
    def workflow_people(video_path: str, people: list[dict]) -> dict:
        """person_events step: every person the question is about, each {"person_id": "left", "appearance":
        clothing, hair and where they are, "anchors": [{"seconds", "xy": [x, y] source pixels on the person,
        "inspection_id": a view showing that frame}]}. The tool follows each person from their nearest anchor in
        time; add an anchor (call again with the full list) where a timeline crop shows someone else. Replaces
        the previous list."""
        return flow.set_people(video_path, people)

    @server.tool(structured_output=False)
    def workflow_person_timeline(video_path: str, person: str, page: int = 0) -> list:
        """person_events step: one page of a person's timeline - magnified crops of that person, 6 per second over
        the whole video, 24 per page, each labelled with its frame and seconds. View every page for every
        person. Wherever something may have happened between or around samples, look at every native frame
        there with workflow_person_frames. The first call measures the people (about a minute)."""
        import people as P
        crops = flow.person_crops(video_path)
        if person not in crops:
            raise ValueError(f'person one of {sorted(crops)}')
        video = inspector._load(video_path)
        indices = P.timeline_indices(video)
        pages = max(1, -(-len(indices) // P.PAGE))
        if type(page) is not int or not 0 <= page < pages:
            raise ValueError(f'page must be 0..{pages - 1}')
        jpeg, mapping = P.draw(video, indices[page * P.PAGE:(page + 1) * P.PAGE], crops[person], tile_height=240)
        metadata = evidence.register(video_path, 'workflow_person_timeline', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        flow.record_timeline_page(person, page, pages, metadata['inspection_id'])
        return [json.dumps(dict(person=person, page=page, pages=pages, inspection_id=metadata['inspection_id'],
                                frames=[dict(frame_index=m['frame_index'], seconds=round(m['seconds'], 3)) for m in mapping])),
                Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def workflow_person_frames(video_path: str, person: str, center_seconds: float, step: int = 1) -> list:
        """person_events: every native frame of one person around center_seconds (18 frames; step 2 spans twice
        as long, every second frame), magnified. Cite it for each event you record."""
        import people as P
        crops = flow.person_crops(video_path)
        if person not in crops:
            raise ValueError(f'person one of {sorted(crops)}')
        if step not in (1, 2, 3):
            raise ValueError('step: 1, 2 or 3')
        video = inspector._load(video_path)
        elapsed = video['elapsed']
        centre = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - float(center_seconds)))
        lo = max(0, min(centre - 9 * step, len(elapsed) - 18 * step))
        indices = list(range(lo, min(len(elapsed), lo + 18 * step), step))
        jpeg, mapping = P.draw(video, indices, crops[person], tile_height=360)
        metadata = evidence.register(video_path, 'workflow_person_frames', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        flow.record_person_view(metadata['inspection_id'], person)
        return [json.dumps(dict(person=person, inspection_id=metadata['inspection_id'],
                                frames=[dict(frame_index=m['frame_index'], seconds=round(m['seconds'], 3)) for m in mapping])),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_person_events(video_path: str, events: list[dict], revision_reason: str = '') -> dict:
        """person_events step: the whole record of events, every person: [{"person", "seconds": a frame of the
        cited view that shows the event complete, "inspection_id": a workflow_person_frames view of that person, "cue":
        what in that frame shows the event, "note": what happens around it}] ([] if there are none). Calling
        again replaces the record and needs revision_reason. Returns the events per person and their order.
        Record each event at the moment it is complete, citing a frame that shows it complete: for something eaten or used up, when it is gone (an empty mouth or hand, the next one taken), not when it is picked up, started or bitten."""
        return flow.person_events(video_path, events, revision_reason)

    @server.tool()
    def workflow_holds(video_path: str, holds: list[dict]) -> dict:
        """contact_ledger step: every object of the kind the question asks about (e.g. every LIT hold, not
        the unlit ones), each {"hold_id": "H1", "appearance": colour, shape and where it sits among its
        neighbours, "anchors": [{"seconds", "xy": [x, y] source pixels on the object, "inspection_id": a
        view showing that frame}]}. The camera moves: workflow_hold_follow carries each object from its
        nearest anchor in time to every frame. Add an anchor (call again with the full list) where a
        circle has drifted off its object. Replaces the previous list."""
        return flow.set_holds(video_path, holds)

    @server.tool(structured_output=False)
    def workflow_hold_follow(video_path: str, page: int = 0) -> list:
        """contact_ledger step: frames about every second, each object circled and labelled where the
        camera now shows it (followed through the camera's motion from its anchors), 12 frames per page.
        Check every page that each circle stays on its object; where one drifts, add an anchor there with
        workflow_holds and look again."""
        import holds as H
        positions = flow.hold_positions(video_path)
        video = inspector._load(video_path)
        n = len(video['elapsed'])
        step = max(1, int(round(n / max(video['duration_seconds'], 1e-6))))
        indices = list(range(0, n, step))
        pages = max(1, -(-len(indices) // 12))
        if type(page) is not int or not 0 <= page < pages:
            raise ValueError(f'page must be 0..{pages - 1}')
        chosen = indices[page * 12:(page + 1) * 12]
        jpeg, mapping = H.draw(video, chosen, positions)
        metadata = evidence.register(video_path, 'workflow_hold_follow', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        flow.record_hold_follow(page, pages, metadata["inspection_id"])
        return [json.dumps(dict(page=page, pages=pages, inspection_id=metadata['inspection_id'],
                                frames=[dict(frame_index=m['frame_index'], seconds=round(m['seconds'], 3)) for m in mapping],
                                visible={h: sum(1 for k in chosen if p[k] is not None) for h, p in positions.items()})),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_touch_candidates(video_path: str, extra: list[dict] | None = None) -> dict:
        """contact_ledger step: MEASURE the person's hands and feet (pose model; a foot's point is its toe,
        extrapolated from the ankle along the shin) in every frame and list each interval where one comes
        within reach of a followed object, as rows T01.. {hold, limb, start/end_seconds, closest_seconds}.
        It over-proposes on purpose (a limb passing by, resting beside). extra: [{hold, limb,
        start_seconds, end_seconds, why}] for touches you saw that it missed (a hidden limb). About a
        minute the first time."""
        return flow.touch_candidates(video_path, extra)

    @server.tool(structured_output=False)
    def workflow_touch_frames(video_path: str, event: str, center_seconds: float | None = None) -> list:
        """contact_ledger step: 12 frames of one candidate row, magnified, with its object circled in magenta
        (the other objects in yellow), the row's measured limb point marked with a red cross, the other limb
        ends as small orange points (LH, RH, LF, RF), and a magnified, unmarked inset of the area around the
        object, centred on it and outlined in magenta: on the left ('clear') the same area at one of your
        anchors where no limb was near, warped into the current frame; on the right ('now') the current
        view. A hand or shoe covering part of the object's body as it looks in the clear view is on it,
        even when its light still shows. Every native
        frame around the closest approach, or frames spread over a long row (center_seconds re-centres on
        every native frame there). Decide from them whether the limb is placed on the circled object."""
        import holds as H
        row, indices = flow.touch_window(video_path, event, center_seconds)
        video = inspector._load(video_path)
        positions, limb_rows = flow.hold_positions(video_path), H.limbs(Path(workspace), video)
        centre = min(range(len(video['elapsed'])), key=lambda i: abs(video['elapsed'][i] - row['closest_seconds']))
        reference = H.clear_reference(flow.hold_anchor_frames(row['hold']), positions[row['hold']], limb_rows, centre)
        jpeg, mapping = H.draw(video, indices, positions, limb_rows, focus=(row['hold'], row['limb']), scale=3,
                               reference=(reference, H.homographies(Path(workspace), video)))
        for m in mapping:
            m['event'] = event
        metadata = evidence.register(video_path, 'workflow_touch_frames', dict(
            video_path=video['path'], coordinate_system=video['coordinate_system'], frames=mapping), jpeg)
        flow.record_touch_view(metadata['inspection_id'], event)
        return [json.dumps(dict(event=event, row=row, inspection_id=metadata['inspection_id'],
                                frames=[dict(frame_index=m['frame_index'], seconds=round(m['seconds'], 3)) for m in mapping])),
                Image(data=jpeg, format='jpeg')]

    @server.tool()
    def workflow_touch_review(video_path: str, verdicts: list[dict], revision_reason: str = '') -> dict:
        """contact_ledger step: one verdict per row, from its workflow_touch_frames view:
        {"event": "T03", "inspection_id": that view, "decision": "new touch" | "continues touch" | "no touch",
         "note": what the limb does at the circled object}. "new touch" (the hand or foot is placed on the
        object, coming from elsewhere) also needs "limb_seen" (which hand or foot, as seen) and
        "touch_seconds" (a frame of the view where it is on the object). "continues touch" (the same
        limb stays on the object from an earlier row) needs "continues_event". A limb that only passes or
        rests beside the object is "no touch". A light still showing beside a shoe or fingers does not
        mean no contact: compare the inset's clear and now views - a limb covering part of the object's
        body is on it. When another limb is
        also placed on the object in the row (or the same limb leaves and is placed again), add
        "more_touches": [{"limb_seen", "touch_seconds", "note"}] to the new touch, one per further
        touch. The answer counts the new touches (and their more_touches) per object.
        Changing a verdict needs revision_reason."""
        return flow.touch_review(video_path, verdicts, revision_reason)

    @server.tool()
    def workflow_answer(video_path: str, operation: str, labels: list[str] | None = None,
                        value: str | None = None, derivation: str = '') -> dict:
        """Compute the answer from the recorded steps; lists missing steps instead while any remain.
        quick_events: count (included events) | sum (sum of label values) | count_labels (included
        events with one of labels) | percent (100 * count_labels / included, rounded).
        subject_at_end: rank (1 + subjects ahead) | free (value + derivation).
        contact_ledger: max_touches (most new touches on one object) | touch_count (all new touches).
        trace_back: source (the recorded source) | option (value: the letter of the option naming the recorded
        source; derivation quoting the source).
        person_events: person_count (labels [person id]) | total | order_option (labels: the person id of each
        entry of the chosen option in turn, which must equal the recorded order; value: that option's letter).
        distinct_entities: groups. other: free (value + derivation). In a labelling pass: labels.
        End your reply with the returned final_line."""
        return flow.answer(video_path, operation, labels, value, derivation)

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    create_server(args.workspace).run(transport='stdio')
