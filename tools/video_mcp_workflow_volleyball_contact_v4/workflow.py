"""Required workflow per question family; the answer is computed from recorded per-event verdicts.

volleyball_contact_v4 (volleyball_contact_v3 plus) closes three more gaps of the contact ledger:
  unmeasured blocks where the ball path around a recorded block cannot be measured (too few detections on either
                    side: contacts.turn_at untested, or no compensated detections stored), the block needs
                    block_evidence: a MAGNIFIED view (workflow_contact_frames or workflow_touch_view) showing the
                    block frame and the frames either side of it, what shows the ball meeting the blocker's hands,
                    and ball_before / ball_after: the ball's direction on a frame of that view before and one after
                    the block. The ledger records block_measured (true where the path was measured there).
  close touches     two successive touches (hit or block) by DIFFERENT players must be at least as far apart in time
                    as the ball needs to fly from one body to the other: the gap between the two players' boxes (or
                    the two measured ball points, whichever is larger), camera pan compensated, divided by the
                    ball's measured speed then (the fastest of its median speeds just before, between and just after
                    the two touches, else the clip's median speed) plus 3 x the speed noise from the track's
                    measured scatter; the touch frames may each be off by one frame. A closer pair needs, on the
                    later touch, touch_inspection_id = a workflow_touch_view whose rows include both contact frames
                    and whose columns include both players, and both_touches_evidence: how the ball's direction
                    changes at each of the two players (naming both).
  measured turns    every candidate reports its strongest junction (workflow_ball_track); a candidate whose
                    strongest junction exceeds the noise bound (a measured change of the ball's velocity) holds a
                    recorded contact or is dismissed with unchanged_evidence: a workflow_contact_frames view
                    covering that junction and what the frames show there instead of a player's touch.

volleyball_contact_v3 (volleyball_contact_v2 plus) closes three gaps of the contact ledger:
  untracked people  at every hit or block, besides the tracks with the ball in reach, the tool lists tracks ABSENT
                    at the contact whose own boxes within 0.5 s put the ball within their (predicted) reach, and
                    person detections with the ball in reach that no track's box covers (untracked:N; people.py).
                    The touch view shows all of them plus the reach region around the ball; each one other than
                    the credited player needs others_not_touching. A player whose track is absent at the contact
                    is credited through that track or as "untracked", and the identity then rests on
                    identity_view: a magnified view of the contact frame, the features seen and the player's
                    position relative to named team-mates (recorded as identity_rests_on_view).
  blocks            a block cites direction_frames (a frame before and one after, from a contact view); where the
                    measured ball path (detections on both sides, pan compensated) shows no change beyond its noise
                    around the block, it is rejected unless a measurement_note says why (contacts.turn_at).
  ball side         workflow_net marks two floor points directly below the net and a floor point of each team's
                    half at one frame; the line is carried into the shot's pan-compensated coordinates. A detected
                    ball's image point lies its height above its ground point along the image's up direction, so on
                    the side of the line the up direction points away from it is certainly on that side, and on
                    the other side only when even a ball as high as the frame could not have been lifted there
                    (in a camera looking across the net both sides are measurable; looking along the court only the
                    near side is). Margin: 3 x the track's measured noise plus the ball's size (from the players'
                    measured stature at the mark). A hit by a team while the ball is measured on the other side, and
                    a team's hit after the ball was measured on the other side and followed without a gap up to the
                    hit without ever appearing on the hitter's side, need rule_exception; where the side is unknown
                    (no mark, no detections, a gap where the ball could cross unseen) nothing is blocked and the
                    ledger reports it.

volleyball_contact_v2 (the first contact_ledger version plus) ties every touch to a measured body and to the
rally's structure. Players are linked to SAM3 person tracks (people.py; workflow_player_tracks), each link with the
times it holds. A hit or block names the registered player AND the person track on them at the contact; the tool
checks that the track is linked to that player then, and that the ball (detected, or estimated - then the agent's
seen text must say where it meets the body) lies within that body's reach envelope, sized from the player's own
stature in the image. Every other track within reach at that moment must be ruled out (others_not_touching) after a
workflow_touch_view of all of them. Each covered rally has exactly one end contact (floor | out | net_fault |
other_end), nothing is recorded after the last one, a team makes at most three hits in a row (a block, its own kind,
is not counted among them and must answer the other team's hit) and no player hits twice in a row; breaking a rule
needs a rule_exception with frame evidence. A hit or block where the tracker saw no change of direction needs a
measurement_note. The answer op hits counts blocks only with labels ["include_blocks"] (["exclude_blocks"] otherwise;
one of them is required once a block is recorded); team_touchers counts a block as a touch.

The first contact_ledger version (tilt_box_v1 plus) added the family: ball contacts in a volleyball rally (how
many times the ball is hit, how many players of a team touch it or do not). The agent registers every player of
each team on court with distinguishing features and a magnified view; a ball tracker (contacts.py: WASB-SBDT
volleyball checkpoint, camera pan compensated) lists contact candidates - changes of the ball's direction beyond
the track's measured noise, and every stretch where the ball is not detected; the agent views every native frame
of every candidate and records each contact, each candidate either holding a recorded contact or dismissed with a
reason. The answer (hits, a team's touchers or non-touchers, the team order of hits) is computed from the ledger.

tilt_box_v1 (tennis_bounce_v1 plus) adds the tilt_ledger family: where a loose object (a ball) ends up inside a
container that is tilted again and again. The agent records where the object starts, measures the box's pose in
every frame from its SAM3 mask (box.py: roll from the outline's bottom edge, pitch from how much of it is the top
face, each against the box at rest), and records every tilt with its lower edge(s) in camera terms, citing frames of
it; every stretch where the measured pose leaves its rest range is either a recorded tilt or dismissed with a
reason. The object rolls to the lower side on each axis; the final corner is computed from the ledger.

tennis_bounce_v1 (tennis_v7 plus) adds the bounce_ledger family: where the ball lands in a rally. The agent marks
the court's four outer corners (court.py fits a homography and draws the court back to check), lists each point's
shots in order, and records the bounce of every flight between shots: its frame and image point when visible (the
tool maps it to a zone), otherwise the zone inferred from what is visible with the reason. The answer (the k-th
bounce from the start or end of a point, or the most frequent zone) is computed from the ledger.

tennis_v7 (tennis_v6 plus): a response must show the ball coming off the racket (ball_after_contact on a key
frame after contact: back toward the opponent, into the net, or out - a ball the player does not reach is not a
return); a measured hit whose ball does not move (static) cannot be a response; and a row holding an implied hit
(the rally continued, so the player hit the ball although the tracker missed it) is excluded only with a reason
naming which bracketing hit is not a real hit.

tennis_v6 (tennis_v5 plus): every included response shows the actor swinging - the racket drawn back and
then through the ball on two frames of its key-frames view, with the contact between them. A measured hit
whose ball does not move at "contact" (contact_motion.static) is named in that message as a likely tracker
lock on a still player.

tennis_v5 (tennis_v4 plus): a measured start of play - a hit with no hit by anyone measured since the
last scene cut (or the start) and no incoming ball - is neither counted as a response nor excluded from a
count of actions that start play, unless the opponent's earlier hit is shown in key frames.

tennis_v4 (tennis_v3 plus, for counts of brief ball-game actions): candidate rows holding several
measured hits are split between the hits; a row holding a measured hit is excluded only with key frames
at that hit; and when the counted actions are not responses (e.g. serves), excluding a hit with no
incoming ball (a start of play) needs a reason from those key frames.

The agent declares a family (workflow_start), then each family has steps that must be recorded
before workflow_answer returns an answer:

quick_events      counts, signed sums or ratios of brief actions (turns, strokes, hits, moves, passes)
  1 overview      dense scan/contact sheet frames over the whole video, no gap above max_gap
  2 reference     who acts, viewpoint (mirrored or not), each label with its value and the rule deciding it
  3 candidates    video_change_events over most of the video; every burst becomes an event row
  4 strips        workflow_strips shows every event row densely
  5 review        one verdict per event: where the moving part starts, the key moment, where it ends,
                  include/exclude, label; each cites a strip that showed that event
  -> answer       count, signed sum, count of labels or percentage, computed from the verdicts

subject_at_end    rank, position or state of one particular subject at a later moment
  1 overview; 2 subject (identifier + features, cited); 3 follow sheets from the seed to the moment;
  4 a re-identification verdict at every crossing or fork those sheets report;
  5 end state: the subject identified at the moment, each subject ahead of it cited -> rank

distinct_entities number of different people or objects meeting a condition
  1 overview; 2 occurrences (each cited with a magnified view); 3 groups of occurrences -> group count

other             1 overview -> answer with a derivation

Nothing here knows any answer: it checks that the steps were recorded and does the arithmetic.
"""
import json
import math
import os
from pathlib import Path

FAMILIES = {
    'quick_events': 'counts, signed sums or ratios of brief actions or events (page turns, strokes, hits, '
                    'throws, moves, steps, passes, goals)',
    'subject_at_end': 'rank, position or state of ONE particular subject at a later moment',
    'distinct_entities': 'how many DIFFERENT people or objects do something or meet a condition',
    'tilt_ledger': 'where a loose object (e.g. a ball) ends up inside a container (a box, a tray, a maze) that is '
                   'tilted or turned, possibly hidden under a lid: the corner or side it rests at in the end',
    'bounce_ledger': 'where the ball lands in a rally of a court game: the court zone of a given bounce of a point '
                     '(e.g. the fourth-to-last), or the zone where it lands most often',
    'contact_ledger': 'ball contacts in a volleyball rally (or a similar team net game): how many times the ball is '
                      'hit in total, how many different players of a team touch it, how many do not, the order of '
                      'team touches',
    'other': 'anything else',
}
ZONES = ('left service box', 'right service box', 'backcourt', 'out')
OVERVIEW_TOOLS = {'video_dense_scan', 'video_contact_sheet'}
STRIP_TOOL = 'video_event_strips'
MIN_CANDIDATE_COVERAGE = 0.85
EVENTS_PER_PAGE = 6  # rows per workflow_strips page (event_strips' page size)
KEY_FRAMES = 12      # consecutive native frames shown by workflow_key_frames
KEY_HALF = 2         # the key moment and this many native frames either side must be in the cited view
KEY_SLACK = 0.5      # seconds a key moment may lie outside its event window
PEAK_SLACK = 0.25    # a key moment farther than this from the event's measured motion peak needs a reason
PAIR_SECONDS = 1.0   # included events with key moments closer than this must be confirmed as separate actions
HIT_SLACK = 0.3     # an exclusion's key moment lies within this many seconds of a measured hit in its row
UNIFORM_LABEL_MIN = 5
UNIFORM_RECHECKS = 3


def _round_half_up(x):
    return int(math.floor(x + 0.5))


class Workflow:
    def __init__(self, workspace, inspector):
        self.workspace = Path(workspace)
        self.inspector = inspector
        self.dir = self.workspace / 'workflow'
        self.path = self.dir / 'state.json'

    # -- state -----------------------------------------------------------------------------
    def load(self):
        return json.loads(self.path.read_text()) if self.path.is_file() else {}

    def save(self, state):
        self.dir.mkdir(exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(self.path)

    def phase(self):
        """'label' (question-blind labelling pass), 'answer' (labels locked) or None (single pass)."""
        path = self.dir / 'phase.json'
        return json.loads(path.read_text()).get('phase') if path.is_file() else None

    def set_phase(self, phase):
        if phase not in PHASES:
            raise ValueError(f'phase must be one of {PHASES}')
        self.dir.mkdir(exist_ok=True)
        (self.dir / 'phase.json').write_text(json.dumps(dict(phase=phase)))

    def _locked(self):
        if self.phase() == 'answer':
            raise ValueError('The events were already labelled by a separate pass and are locked; read them with '
                             'workflow_status and call workflow_answer with the operation this question needs.')

    def _state(self, family=None):
        state = self.load()
        if not state.get('family'):
            raise ValueError('Call workflow_start first.')
        if family and state['family'] != family:
            raise ValueError(f'This step belongs to the {family} workflow; this question was started as '
                             f'{state["family"]}. Restart with workflow_start if the family was wrong.')
        return state

    def _inspections(self):
        path = self.workspace / 'video_evidence.json'
        return json.loads(path.read_text())['inspections'] if path.is_file() else {}

    def _inspection(self, inspection_id, tools=None):
        inspection = self._inspections().get(inspection_id)
        if not inspection:
            raise ValueError(f'{inspection_id!r} is not an inspection_id returned by a viewing tool')
        if tools and inspection['tool'] not in tools:
            raise ValueError(f'{inspection_id} comes from {inspection["tool"]}; this needs {" or ".join(sorted(tools))}')
        return inspection

    def _video(self, video_path):
        return self.inspector._load(video_path)

    # -- start -----------------------------------------------------------------------------
    def start(self, video_path, family, counting_unit, excluded_types=None, why_other='', counts_responses=None):
        self._locked()
        if family not in FAMILIES:
            raise ValueError('family must be one of: ' + ', '.join(f'{k} ({v})' for k, v in FAMILIES.items()))
        if len(str(counting_unit).strip()) < 15:
            raise ValueError('counting_unit: one sentence saying what counts as one occurrence/entity and what is excluded')
        if family == 'quick_events':
            if not isinstance(counts_responses, bool):
                raise ValueError('counts_responses: true when the counted actions answer an incoming ball or object '
                                 '(returns, replies, rebounds, saves), false otherwise; when true every included event '
                                 'must show where the ball came from')
            if not isinstance(excluded_types, list) or not all(isinstance(t, str) and t.strip() for t in excluded_types):
                raise ValueError('excluded_types: the kinds of action the counting unit does NOT count, as a list '
                                 '(e.g. a question about returns does not count serves; [] only if nothing similar '
                                 'is excluded). Every included event states its event_type, checked against this list.')
        previous = self.load()
        tried = list(previous.get('families_tried', []))
        if family == 'other':
            if any(f != 'other' for f in tried):
                raise ValueError(f'This question was started as {[f for f in tried if f != "other"][-1]}; it cannot be '
                                 'switched to "other" (which skips the event steps). Restart that family or another '
                                 'specific one and complete its steps.')
            if len(str(why_other).strip()) < 30:
                raise ValueError('why_other: say why none of quick_events, subject_at_end or distinct_entities fits '
                                 'this question')
        video = self._video(video_path)
        state = dict(family=family, families_tried=tried + [family],
                     **({'why_other': str(why_other).strip()} if family == 'other' else {}), video_path=video['path'], counting_unit=counting_unit.strip(),
                     excluded_types=[t.strip() for t in (excluded_types or [])],
                     counts_responses=bool(counts_responses),
                     duration=video['duration_seconds'], restarts=previous.get('restarts', 0) + bool(previous),
                     frame_seconds=(video['elapsed'][-1] - video['elapsed'][0]) / max(1, len(video['elapsed']) - 1))
        self.save(state)
        return dict(family=family, steps=self.steps(state), note=self.NOTES[family])

    NOTES = {
        'quick_events': ('Brief events last a fraction of a second; a single frame of one can look like the opposite '
                         'action (a page mid-turn, a racket at follow-through) and the scene after one can look '
                         'unchanged. So every motion burst becomes an event row, and each row is decided from its '
                         'own dense strip by where the moving part STARTS, the key moment (contact, release, the '
                         'page turning over) and where it ENDS. The answer is computed from those verdicts.'),
        'subject_at_end': ('Look-alikes cross and swap. Write down the subject\'s features, follow it, re-identify it '
                           'at every crossing the follow sheet reports, and identify it again at the final moment.'),
        'distinct_entities': ('List every occurrence with a magnified view and description, then group occurrences '
                              'into entities by comparing them; the answer is the number of groups.'),
        'bounce_ledger': ('The ball is small and the far court is compressed, so a bounce is placed by mapping its '
                          'image point through the court, not by eye. Mark the court corners once and check that the '
                          'drawn lines fit the real ones; list each point\'s shots in order; for every flight between '
                          'shots record its bounce - the frame and point where the ball meets the ground when that is '
                          'visible, otherwise the zone inferred from what is visible (the receiver\'s position when '
                          'they play the ball is measured: a ball played from near or behind the baseline bounced '
                          'deep) with the reason. Only bounces while the point is live count. The answer is computed '
                          'from the ordered bounces.'),
        'tilt_ledger': ('A hidden ball cannot be watched, so its position is computed from the tilts: it rolls '
                        'toward whichever edge is lower. Read the lower edge from the box itself, in camera terms '
                        '(near = toward the camera, far = away from it, left/right as the image shows), never from '
                        'the person\'s point of view: the person may stand behind the box, facing the camera. With the '
                        'far edge lower the lid turns away from the camera and shrinks or disappears; with the near '
                        'edge lower the lid turns toward the camera and grows while the front face shrinks; with a '
                        'side lower the outline is rotated. A box turned or lifted without a lower edge does not move '
                        'the ball. Every stretch where the measured pose leaves its rest range must be a recorded tilt '
                        'or dismissed with a reason.'),
        'contact_ledger': ('The ball is a few pixels wide and is often lost exactly when a player meets it; a jump, '
                           'a block or a swing near the ball can look like a touch; two players of one team can '
                           'go for the ball at the same moment (one strikes it, the other jumps as a decoy); and a '
                           'person track can be missing exactly at a contact. So every '
                           'player on court is registered first, with features that tell them apart AND the SAM3 '
                           'person track(s) that follow them; a tracker lists every change of the ball\'s direction '
                           'beyond its measured noise and every stretch where the ball is not detected; every native '
                           'frame of each candidate is viewed magnified on the ball; and every contact is recorded '
                           'with what touched the ball and how its direction changed. A hit or block names the '
                           'registered player and the person track on them at that frame; the tool checks that the '
                           'ball is within that body\'s reach (measured relative to the player\'s own size in the '
                           'image), and when other players are within reach too, each must be ruled out from a '
                           'workflow_touch_view of the moment - including people near the ball whose track is missing there. A block '
                           'must show the ball changing direction at the blocker; where the tracker cannot measure '
                           'the ball around a block, a magnified view must show the ball meeting the hands and its '
                           'direction before and after. Two different players touching the ball closer in time than '
                           'it can fly from one to the other need a touch view of both touches and evidence of the '
                           'direction change at each. A candidate where the tracker measured a change of the ball\'s '
                           'velocity holds a recorded contact or is dismissed with what its frames show there '
                           'instead. The net is marked once, so the '
                           'ball\'s side is measured at every hit: a team plays the ball only on its own side. '
                           'Each rally ends with exactly one end contact (the ball '
                           'dead: floor, out, net_fault, other_end); nothing is recorded after it. A team hits at most '
                           'three times before the ball crosses the net (a block is not one of them) and no player '
                           'hits twice in a row: a ledger breaking these needs frame evidence. A jump or swing without '
                           'the ball changing direction at that player is not a hit (fake); a ball released from the '
                           'player\'s own hands before striking it (a toss before a serve) is not a hit. The answer is '
                           'computed from the recorded hits and blocks.'),
        'other': 'Look at the whole video, then answer with a derivation from what you saw.',
    }

    # -- checks ----------------------------------------------------------------------------
    def max_gap(self, state):
        return max(1.0, state['duration'] / 40)

    def overview_gap(self, state):
        seconds = sorted({f['seconds'] for i in self._inspections().values() if i['tool'] in OVERVIEW_TOOLS
                          for f in i['frames']})
        if not seconds:
            return None
        edges = [seconds[0]] + [b - a for a, b in zip(seconds, seconds[1:])] + [state['duration'] - seconds[-1]]
        return max(edges)

    def steps(self, state):
        """Each required step with done/missing and what to do."""
        family = state['family']
        gap = self.overview_gap(state)
        need = self.max_gap(state)
        steps = [dict(step='overview', done=gap is not None and gap <= need + 1e-6,
                      do=f'video_dense_scan over the WHOLE video (every page) so no two viewed frames are more than '
                         f'{need:.2f}s apart' + ('' if gap is None else f' (largest gap now {gap:.2f}s)'))]
        if family == 'quick_events':
            events = state.get('events', [])
            verdicts = state.get('verdicts', {})
            shown = self._shown_events(state)
            steps += [
                dict(step='reference', done=bool(state.get('reference')),
                     do='workflow_reference: who performs the events, the viewpoint (is the camera facing the person, '
                        'so image-left is their right?), which hand/side they use if it matters (from a clear '
                        'example), and each label with its numeric value and the start/end rule that decides it'),
                dict(step='candidates', done=bool(events),
                     do='video_change_events over the whole relevant interval (sensitivity high, roi around the '
                        'action or a SAM3 result of the acting object), then workflow_candidates with its '
                        'analysis_id(s); add any event you saw that it missed as extra_events'),
                dict(step='strips', done=bool(events) and all(e['event'] in shown for e in events),
                     do='workflow_strips, every page, so each event row is shown densely'
                        + (f' (not yet shown: {", ".join(e["event"] for e in events if e["event"] not in shown)[:300]})'
                           if events and not all(e['event'] in shown for e in events) else '')),
                dict(step='review', done=bool(events) and all(e['event'] in verdicts for e in events),
                     do='workflow_review: one verdict per event from its own strip (start, key_moment, end, '
                        'decision, label); an included event also cites workflow_key_frames around its decisive '
                        'frame (key_moment_seconds)' + (f' (unreviewed: {", ".join(e["event"] for e in events if e["event"] not in verdicts)[:300]})'
                                              if events else '')),
            ]
            check = self.uniform_check(state)
            if check:
                steps.append(dict(step='recheck', done=False, do=check))
            pairs = self.close_pairs(state)
            if pairs:
                steps.append(dict(step='separate', done=False,
                                  do='workflow_confirm_separate for each pair of included events whose decisive moments '
                                     f'are under {PAIR_SECONDS}s apart (one action split into two rows, or two '
                                     'actions?): ' + ', '.join(f'{a}+{b}' for a, b in pairs)))
        elif family == 'subject_at_end':
            steps += [
                dict(step='subject', done=bool(state.get('subject')),
                     do='workflow_subject: its identifier as read, distinguishing features, seed time and point, '
                        'citing a magnified view'),
                dict(step='follow', done=bool(self.follow_summaries()),
                     do='video_follow_sheet from the seed to the asked moment (re-seed after any lost or switched '
                        'stretch), every page'),
                dict(step='crossings', done=not self.unchecked_crossings(state),
                     do='workflow_identity_check at every crossing or fork the follow sheets report: same / '
                        'different / unclear, with the features seen in a magnified view after it'
                        + (f' (unchecked: {self.unchecked_crossings(state)[:6]})' if self.unchecked_crossings(state) else '')),
                dict(step='end_state', done=bool(state.get('end_state')),
                     do='workflow_end_state: the subject identified at the asked moment and every subject ahead of '
                        'it, each cited'),
            ]
        elif family == 'bounce_ledger':
            flights = [f for r in state.get('rallies', []) for f in r['flights']]
            shown = set(state.get('flight_views', {}).values())
            decided = state.get('bounces', {})
            steps += [
                dict(step='court', done=bool(state.get('court')) and bool(state.get('court_view')),
                     do='workflow_court: the four outer court corners on a clear frame; check the drawn lines fit'),
                dict(step='rallies', done=bool(flights),
                     do='workflow_rallies: every point the question needs, with its shots in order and how it ended'),
                dict(step='flight_frames', done=bool(flights) and all(f in shown for f in flights),
                     do='workflow_flight_frames for every flight'
                        + (f' (not yet shown: {", ".join(f for f in flights if f not in shown)[:300]})' if flights else '')),
                dict(step='bounces', done=bool(flights) and all(f in decided for f in flights),
                     do='workflow_bounces: one record per flight (bounce seen, bounce inferred, or no bounce)'),
            ]
        elif family == 'tilt_ledger':
            cands = [c['candidate'] for c in (state.get('pose') or {}).get('candidates', [])]
            shown = set(state.get('tilt_views', {}).values())
            settled = set(state.get('tilts_cover', [])) | set(state.get('dismissed', {}))
            steps += [
                dict(step='start', done=bool(state.get('start')),
                     do='workflow_object_start: where the object is when last seen before it is hidden or the tilting '
                        'begins (a corner in camera terms), citing that frame'),
                dict(step='pose', done=bool(state.get('pose')),
                     do='sam3_submit the container (e.g. prompt "wooden box"), then workflow_box_pose with its results '
                        'and an interval where the closed container rests untouched'),
                dict(step='tilt_frames', done=bool(state.get('pose')) and all(c in shown for c in cands),
                     do='workflow_tilt_frames for every candidate'
                        + (f' (not yet shown: {", ".join(c for c in cands if c not in shown)[:300]})' if cands else '')),
                dict(step='tilts', done=bool(state.get('pose')) and state.get('tilts') is not None
                     and all(c in settled for c in cands),
                     do='workflow_tilts: every tilt in order with its lower edge(s), and every candidate either inside a '
                        'recorded tilt or dismissed with a reason'
                        + (f' (unsettled: {", ".join(c for c in cands if c not in settled)[:300]})' if cands else '')),
            ]
        elif family == 'contact_ledger':
            track = state.get('ball_track')
            cands = [c['candidate'] for c in (track or {}).get('candidates', [])]
            uncovered = self.uncovered_candidates(state) if track else []
            settled = set(state.get('contacts_cover', [])) | set(state.get('contacts_dismissed') or {})
            recorded = state.get('contacts')
            ends = sum(c['kind'] in self.END_KINDS for c in recorded or [])
            rallies = state.get('rallies', 1)
            steps += [
                dict(step='player_tracks', done=bool(state.get('player_tracks')),
                     do='sam3_submit with prompts ["person"], wait with sam3_status, then workflow_player_tracks with '
                        'its results_path: every person track with its label drawn on the players'),
                dict(step='players', done=bool(state.get('players')),
                     do='workflow_players: every player of each team on court, each with distinguishing features '
                        '(shirt number, position, appearance), a magnified view showing them, and the person '
                        'track(s) that follow them with the times each link holds'),
                dict(step='ball_track', done=bool(track),
                     do='workflow_ball_track: the measured ball path and the contact candidates C1..'),
                dict(step='net', done=bool(state.get('net')),
                     do='workflow_net: two points on the floor directly below the net and a floor point of each '
                        'team\'s half, at one frame (the ball\'s side of the net is then measured at every hit)'),
                dict(step='contact_frames', done=bool(track) and not uncovered,
                     do='workflow_contact_frames for every candidate, every page'
                        + (f' (not yet fully shown: {", ".join(uncovered)[:300]})' if uncovered else '')),
                dict(step='contacts', done=bool(track) and recorded is not None
                     and all(c in settled for c in cands),
                     do='workflow_contacts: every contact in time order (each hit or block with its player and '
                        'person track), and every candidate either holding a recorded contact or dismissed with a '
                        'reason (a candidate with measured_turn true: with unchanged_evidence)' + (f' (unsettled: {", ".join(c for c in cands if c not in settled)[:300]})' if cands else '')),
                dict(step='rally_end', done=recorded is not None and ends == rallies,
                     do=f'workflow_contacts must hold exactly one end contact (floor | out | net_fault | other_end: the '
                        f'moment the ball is dead) for each rally the question covers ({rallies} declared'
                        + (f', {ends} recorded' if recorded is not None else '') + ')'),
            ]
        elif family == 'distinct_entities':
            steps += [
                dict(step='occurrences', done=bool(state.get('occurrences')),
                     do='workflow_occurrences: one row per occurrence over the whole video (time, appearance, a '
                        'magnified inspection showing it)'),
                dict(step='groups', done=bool(state.get('groups')),
                     do='workflow_groups: every occurrence in exactly one group, each group with the features '
                        'that separate it from the others'),
            ]
        return steps

    def missing(self, state=None):
        state = state if state is not None else self.load()
        if not state.get('family'):
            return ['workflow_start has not been called']
        return [f'{s["step"]}: {s["do"]}' for s in self.steps(state) if not s['done']]

    # -- quick events ----------------------------------------------------------------------
    def reference(self, video_path, actor, viewpoint, labels, label_rule, inspection_id, side_labels=None,
                  subject_appearance=''):
        self._locked()
        state = self._state('quick_events')
        self._inspection(inspection_id)
        if not isinstance(labels, dict) or not labels or not all(isinstance(k, str) and k.strip() and len(k) <= 30
                                                                and isinstance(v, (int, float)) for k, v in labels.items()):
            raise ValueError('labels: {"label": value, ...}, e.g. {"turned forward": 1, "turned backward": -1} or '
                             '{"kind A": 1, "kind B": 1}; values are used by sum operations')
        for name, text in (('actor', actor), ('viewpoint', viewpoint), ('label_rule', label_rule)):
            if len(str(text).strip()) < 10:
                raise ValueError(f'{name}: describe it in a sentence')
        if side_labels is not None:
            if (not isinstance(side_labels, dict) or set(side_labels) != {'own-left', 'own-right'}
                    or not all(v in labels for v in side_labels.values())):
                raise ValueError('side_labels: {"own-left": <label>, "own-right": <label>} using labels from labels, '
                                 'in the ACTOR\'S OWN left and right (e.g. for a right-handed tennis player, '
                                 'own-right = forehand); give it when a label is decided by which side of the '
                                 'actor\'s body the action is on. Each event then records which way the actor '
                                 'faces and the image side, and the tool works out their own side.')
        if len(str(subject_appearance).strip()) < 5:
            raise ValueError('subject_appearance: how to recognise the person (or object) whose events are counted, '
                             'e.g. clothing colours; every included event must be checked against it')
        state['reference'] = dict(actor=actor, viewpoint=viewpoint, labels=labels, label_rule=label_rule,
                                  subject_appearance=str(subject_appearance).strip(),
                                  inspection_id=inspection_id, **({'side_labels': side_labels} if side_labels else {}))
        self.save(state)
        return dict(recorded=True, steps=self.steps(state))

    def candidates(self, video_path, analysis_ids, extra_events=None):
        self._locked()
        state = self._state('quick_events')
        if not isinstance(analysis_ids, list) or not analysis_ids:
            raise ValueError('analysis_ids: the analysis_id(s) returned by video_change_events')
        windows, covered, subject_coverage = [], [], []
        for analysis_id in analysis_ids:
            path = self.workspace / 'change_event_reports' / f'{analysis_id}.candidates.json'
            if not str(analysis_id).isalnum() or not path.is_file():
                raise ValueError(f'{analysis_id!r}: unknown analysis_id; run video_change_events first')
            report = json.loads(path.read_text())
            spans = report.get('segments') or [report['interval_seconds']]
            covered.extend(spans)
            if report.get('region') == 'subject_track':
                subject_coverage.extend(spans)
            for e in report['events']:
                start, end = float(e['before_seconds']), float(e['after_seconds'])
                if report.get('region') == 'subject_track':  # its calm-to-calm windows can span neighbours
                    peak = float(e['peak_seconds'])
                    start, end = max(start, peak - 0.5), min(end, peak + 0.5)
                if end - start < 0.3:
                    mid = float(e['peak_seconds'])
                    start, end = mid - 0.3, mid + 0.3
                windows.append(dict(start=max(0.0, start), end=min(state['duration'], end), source=f'{analysis_id}:{e["event_id"]}',
                                    peaks=[round(float(e['peak_seconds']), 3)], hits=[e['hit']] if 'hit' in e else []))
        subject_total = sum(max(0.0, b - a) for a, b in _union(subject_coverage))
        # Required only with VR_WORKFLOW_SUBJECT_CANDIDATES=1 (the template tracker is not yet reliable on large,
        # fast-moving subjects; a person-detector version is being built).
        if (os.environ.get('VR_WORKFLOW_SUBJECT_CANDIDATES') == '1'
                and subject_total < MIN_CANDIDATE_COVERAGE * state['duration']):
            raise ValueError(f'Subject-tracked candidates cover {subject_total:.1f}s of {state["duration"]:.1f}s: run '
                             'workflow_subject_candidates (following the subject, one segment per stretch between '
                             'scene cuts) over the whole video and pass its analysis_id; whole-frame '
                             'video_change_events misses a small or distant subject\'s actions')
        total = sum(max(0.0, b - a) for a, b in _union(covered))
        if total < MIN_CANDIDATE_COVERAGE * state['duration']:
            raise ValueError(f'The change_events analyses cover {total:.1f}s of {state["duration"]:.1f}s; run '
                             'video_change_events over the whole relevant interval (titles or cuts may be included)')
        for k, extra in enumerate(extra_events or []):
            start, end = float(extra['start_seconds']), float(extra['end_seconds'])
            if not 0 <= start < end <= state['duration']:
                raise ValueError(f'extra_events[{k}]: need 0 <= start_seconds < end_seconds <= duration')
            windows.append(dict(start=start, end=end, source='extra: ' + str(extra.get('why', ''))[:120], peaks=[], hits=[]))
        merged = []
        for w in sorted(windows, key=lambda w: w['start']):
            if merged and w['start'] < merged[-1]['end'] - 0.5 * min(w['end'] - w['start'], merged[-1]['end'] - merged[-1]['start']):
                merged[-1]['end'] = max(merged[-1]['end'], w['end'])
                merged[-1]['source'] += '; ' + w['source']
                merged[-1]['peaks'] = sorted(merged[-1]['peaks'] + w['peaks'])
                merged[-1]['hits'] = merged[-1]['hits'] + w['hits']
            else:
                merged.append(dict(w))
        # A row holding several measured hits is split halfway between them, so each hit gets its own row.
        split = []
        for w in merged:
            hits = sorted(w['hits'], key=lambda h: h['contact_seconds'])
            if len(hits) < 2:
                split.append(w)
                continue
            cuts = [w['start']] + [(a['contact_seconds'] + b['contact_seconds']) / 2 for a, b in zip(hits, hits[1:])] + [w['end']]
            for k, h in enumerate(hits):
                lo, hi = cuts[k], cuts[k + 1]
                split.append(dict(w, start=lo, end=hi, hits=[h],
                                  peaks=sorted({round(h['contact_seconds'], 3)} | {t for t in w['peaks'] if lo <= t < hi})))
        merged = split
        for w in merged:
            if w['end'] - w['start'] > 10:
                w['end'] = w['start'] + 10
        if state.get('verdicts'):
            raise ValueError('Events were already reviewed; call workflow_start again to restart this workflow')
        state['events'] = [dict(event=f'E{k + 1:02d}', start_seconds=round(w['start'], 3), end_seconds=round(w['end'], 3),
                                motion_peaks_seconds=w['peaks'], **({'ball_hits': w['hits']} if w['hits'] else {}),
                                source=w['source']) for k, w in enumerate(merged)]
        self.save(state)
        return dict(events=state['events'], pages=math.ceil(len(merged) / EVENTS_PER_PAGE),
                    next='workflow_strips page 0..; then workflow_review for every event')

    def strip_events(self, page, event_rois=None, roi=None):
        """The rows of one strips page (six events), as event_strips windows named by event id."""
        state = self._state('quick_events')
        if not state.get('events'):
            raise ValueError('Call workflow_candidates first')
        pages = math.ceil(len(state['events']) / EVENTS_PER_PAGE)
        if type(page) is not int or not 0 <= page < pages:
            raise ValueError(f'page must be 0..{pages - 1}')
        rois = event_rois or {}
        unknown = set(rois) - {e['event'] for e in state['events']}
        if unknown:
            raise ValueError('event_rois keys must be event ids: ' + ', '.join(sorted(unknown)))
        chosen = state['events'][page * EVENTS_PER_PAGE:(page + 1) * EVENTS_PER_PAGE]
        return [dict(start_seconds=e['start_seconds'], end_seconds=e['end_seconds'], name=e['event'],
                     **({'roi': rois[e['event']]} if e['event'] in rois else {})) for e in chosen], roi, pages

    def record_strip(self, inspection_id):
        state = self._state('quick_events')
        state.setdefault('strip_inspections', []).append(inspection_id)
        self.save(state)

    def key_window(self, video_path, event, center_seconds):
        """Every native frame of a KEY_FRAMES-frame run centred on center_seconds, as one strips row."""
        state = self._state('quick_events')
        row = next((e for e in state.get('events', []) if e['event'] == event), None)
        if row is None:
            raise ValueError(f'{event!r}: not an event id from workflow_candidates')
        if center_seconds is None:  # default: the burst's measured motion peak, else the window middle
            peaks = row.get('motion_peaks_seconds') or [(row['start_seconds'] + row['end_seconds']) / 2]
            center_seconds = peaks[0]
        center = float(center_seconds)
        if not row['start_seconds'] - KEY_SLACK <= center <= row['end_seconds'] + KEY_SLACK:
            raise ValueError(f'{event}: center_seconds must lie within its window '
                             f'{row["start_seconds"]}-{row["end_seconds"]}s (+-{KEY_SLACK}s)')
        elapsed = self._video(video_path)['elapsed']
        index = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - center))
        lo = max(0, min(index - KEY_FRAMES // 2, len(elapsed) - KEY_FRAMES))
        hi = min(len(elapsed) - 1, lo + KEY_FRAMES - 1)
        return dict(start_seconds=elapsed[lo], end_seconds=elapsed[hi], name=event)

    def record_side(self, event, result, inspection_id):
        state = self._state('quick_events')
        if event not in {e['event'] for e in state.get('events', [])}:
            raise ValueError(f'{event!r}: not an event id from workflow_candidates')
        state.setdefault('sides', {}).setdefault(event, []).append(dict(result, inspection_id=inspection_id))
        self.save(state)

    def record_key(self, inspection_id, event):
        state = self._state('quick_events')
        state.setdefault('key_inspections', {})[inspection_id] = event
        state.setdefault('strip_inspections', []).append(inspection_id)
        self.save(state)

    def _key_covers(self, state, inspection_id, event, seconds):
        """Whether a key-frames view of this event shows the key moment and KEY_HALF frames either side."""
        if state.get('key_inspections', {}).get(inspection_id) != event:
            return False
        inspection = self._inspections().get(inspection_id)
        if not inspection:
            return False
        shown = {f['frame_index']: f['seconds'] for f in inspection['frames'] if f.get('event') == event}
        if not shown:
            return False
        nearest = min(shown, key=lambda i: abs(shown[i] - seconds))
        if abs(shown[nearest] - seconds) > 0.1:
            return False
        # At the very start of the video fewer frames precede the moment.
        return all(i in shown for i in range(max(0, nearest - KEY_HALF), nearest + KEY_HALF + 1))

    def _shown_events(self, state):
        names = {e['event'] for e in state.get('events', [])}
        shown = {}
        inspections = self._inspections()
        for iid in state.get('strip_inspections', []):
            inspection = inspections.get(iid)
            if not inspection:
                continue
            for frame in inspection['frames']:
                if frame.get('event') in names:
                    shown.setdefault(frame['event'], set()).add(iid)
        return shown

    def _swing(self, state, v, event, seconds, kid):
        """A response shows the actor swinging: the racket drawn back, then through the ball, on the cited key
        frames, with the decisive moment between the two."""
        row = next(e for e in state['events'] if e['event'] == event)
        hit = min((h for h in row.get('ball_hits', []) if abs(h['contact_seconds'] - seconds) <= 0.6),
                  key=lambda h: abs(h['contact_seconds'] - seconds), default=None)
        static = hit is not None and (hit.get('contact_motion') or {}).get('static')
        shown = [f['seconds'] for f in self._inspections()[kid]['frames'] if f.get('event') == event]
        try:
            back, through = float(v.get('swing_back_seconds')), float(v.get('swing_through_seconds'))
        except (TypeError, ValueError):
            back = through = None
        on = lambda t: t is not None and any(abs(t - x) <= 0.02 for x in shown)
        seen = str(v.get('swing_seen') or '').strip()
        if not (on(back) and on(through) and back < through and back - 0.02 <= seconds <= through + 0.02
                and len(seen) >= 15):
            raise ValueError(
                f'{event}: a return shows the player actually swinging. Give swing_back_seconds (a frame where the '
                'racket is drawn back), swing_through_seconds (a later frame where it has come through the ball), '
                f'both frames of key_frames_inspection_id {kid}, with key_moment_seconds between them, and swing_seen '
                '(what the arm and racket do across those frames). '
                + (f'The ball track saw the ball NOT moving at hit {hit["hit_id"]} (largest step '
                   f'{hit["contact_motion"]["max_step_px"]} px): this is often the tracker locked onto a still '
                   'player, not a contact. ' if static else '')
                + 'If the player does not swing at the ball, the row is not a return: record it with decision exclude.')
        return dict(swing_back_seconds=back, swing_through_seconds=through, swing_seen=seen)

    def _ball_after(self, state, v, event, seconds, kid):
        """A return sends the ball somewhere: the frames just after contact show where (a ball the player does not
        reach is no return). A measured static ball at "contact" (not a start of play) is never a response."""
        row = next(e for e in state['events'] if e['event'] == event)
        hit = min((h for h in row.get('ball_hits', []) if abs(h['contact_seconds'] - seconds) <= 0.6),
                  key=lambda h: abs(h['contact_seconds'] - seconds), default=None)
        if hit is not None and (hit.get('contact_motion') or {}).get('static') \
                and not (hit.get('start_of_play') or {}).get('first_hit_since_cut'):
            raise ValueError(f'{event}: the ball track saw the ball NOT moving at hit {hit["hit_id"]} (largest step '
                             f'{hit["contact_motion"]["max_step_px"]} px): the tracker was on a still player, not on a '
                             'contact. It cannot be counted as a return; record it with decision exclude.')
        after = v.get('ball_after_contact')
        if after not in BALL_AFTER:
            raise ValueError(f'{event}: ball_after_contact is required: where the ball goes in the frames just after '
                             f'contact, one of {list(BALL_AFTER)}')
        if after == 'not reached':
            raise ValueError(f'{event}: a ball the player does not reach (he arrives too late, it passes him) is not a '
                             'return; record it with decision exclude')
        shown = [f['seconds'] for f in self._inspections()[kid]['frames'] if f.get('event') == event]
        try:
            when = float(v.get('ball_after_seconds'))
        except (TypeError, ValueError):
            when = None
        if when is None or when <= seconds or not any(abs(when - x) <= 0.02 for x in shown):
            raise ValueError(f'{event}: ball_after_seconds - a frame of key_frames_inspection_id {kid} AFTER the contact '
                             f'({seconds}s) showing the ball leaving the racket (re-centre workflow_key_frames later if '
                             'the view ends at contact)')
        entry = dict(ball_after_contact=after, ball_after_seconds=when)
        if after == 'not visible':
            reason = str(v.get('ball_after_reason') or '').strip()
            if len(reason) < 20:
                raise ValueError(f'{event}: the ball is not visible after contact; ball_after_reason - what shows the '
                                 'racket met the ball (e.g. the opponent plays it next)')
            entry['ball_after_reason'] = reason
        return entry

    @staticmethod
    def _measured_start(hit):
        start = hit.get('start_of_play') or {}
        return bool(start.get('first_hit_since_cut')) and not hit['incoming']['from_opponent']

    def _opponent_hit(self, state, v, event, hit):
        """A measured start of play may be treated as an answer to the opponent only when the agent shows the
        opponent's hit before it (after the last cut) in key frames."""
        start = hit['start_of_play']
        toss = start.get('toss') or {}
        facts = (f'the ball track measured no hit by anyone since {"the cut at " + str(start["since_seconds"]) + "s" if start["since_seconds"] else "the start of the video"} '
                 f'and no ball at the other player before hit {hit["hit_id"]} ({hit["contact_seconds"]}s)'
                 + (f', and the ball is held nearly still above the hitter before contact ({toss["above_head"]} of '
                    f'{toss["points"]} detections above the head), as in a toss' if toss.get('detected') else ''))
        try:
            seconds = float(v.get('opponent_hit_seconds'))
        except (TypeError, ValueError):
            seconds = None
        iid = v.get('opponent_hit_inspection_id')
        inspection = self._inspections().get(iid) if iid else None
        shown = (inspection is not None and iid in state.get('key_inspections', {}) and seconds is not None
                 and any(abs(f['seconds'] - seconds) <= 0.1 for f in inspection['frames']))
        if not (shown and start['since_seconds'] < seconds < hit['contact_seconds'] - 0.1):
            raise ValueError(f'{event}: {facts}. A return answers the opponent\'s hit, so nothing could have been '
                             'returned: this is a start of play (e.g. a serve). Record it as one, or give '
                             'opponent_hit_seconds (the opponent\'s contact after that cut and before this hit) with '
                             'opponent_hit_inspection_id, a workflow_key_frames view showing that contact')
        return dict(opponent_hit_seconds=seconds, opponent_hit_inspection_id=iid)

    def review(self, video_path, verdicts, revision_reason=''):
        self._locked()
        state = self._state('quick_events')
        if not state.get('reference'):
            raise ValueError('Record workflow_reference first: labels must be defined before verdicts')
        labels = state['reference']['labels']
        shown = self._shown_events(state)
        recorded = state.setdefault('verdicts', {})
        if not isinstance(verdicts, list) or not verdicts:
            raise ValueError('verdicts: [{event, start, key_moment, end, decision, label, note, inspection_id}]')
        for v in verdicts:
            event = v.get('event')
            if event not in {e['event'] for e in state.get('events', [])}:
                raise ValueError(f'{event!r}: not an event id from workflow_candidates')
            if v.get('inspection_id') not in shown.get(event, ()):
                raise ValueError(f'{event}: cite the inspection_id of a workflow_strips page that showed {event}')
            fields = {k: str(v.get(k) or '').strip() for k in ('start', 'key_moment', 'end', 'note')}
            if any(len(fields[k]) < 3 for k in ('start', 'end', 'note')):
                raise ValueError(f'{event}: give start (where/how the moving part starts, with time), end (where it '
                                 'ends, with time) and note (what the strip shows), also for exclusions')
            decision, label = v.get('decision'), str(v.get('label') or '').strip()
            if decision not in ('include', 'exclude'):
                raise ValueError(f'{event}: decision include or exclude')
            if decision == 'include' and label not in labels:
                raise ValueError(f'{event}: label must be one of {sorted(labels)} (from workflow_reference)')
            key = {}
            actor_seen = str(v.get('actor_seen') or '').strip()
            if actor_seen:
                key['actor_seen'] = actor_seen
            if decision == 'include':
                if len(actor_seen) < 5 or v.get('actor_is_subject') is not True:
                    raise ValueError(f'{event}: say who performs this action in its key frames (actor_seen: their '
                                     'clothing/appearance as seen magnified) and set actor_is_subject true only if '
                                     f'that is the subject ({state["reference"]["subject_appearance"]}). An action '
                                     'by anyone else is recorded with decision exclude.')
                key['actor_is_subject'] = True
                event_type = str(v.get('event_type') or '').strip()
                if len(event_type) < 3:
                    raise ValueError(f'{event}: event_type is required: what kind of action this is, judged from its '
                                     'key frames (e.g. does it answer an incoming ball, or start play as the first '
                                     'action after a cut or a dead ball?)')
                clash = [t for t in state.get('excluded_types', [])
                         if t.lower() in event_type.lower() or event_type.lower() in t.lower()]
                if clash:
                    raise ValueError(f'{event}: event_type "{event_type}" is excluded by the counting unit ({clash}); '
                                     'record it with decision exclude')
                key['event_type'] = event_type
                if state.get('counts_responses'):
                    before = v.get('ball_before')
                    if before not in BALL_BEFORE:
                        raise ValueError(f'{event}: ball_before is required: where the ball is in the key frames just '
                                         f'before the decisive moment, one of {list(BALL_BEFORE)}')
                    if before == 'tossed or held by the actor':
                        raise ValueError(f'{event}: a ball tossed or held by the actor starts play (e.g. a serve); it '
                                         'does not answer an incoming ball, so record this event with decision exclude')
                    if before == 'not visible' and len(str(v.get('ball_reason') or '').strip()) < 20:
                        raise ValueError(f'{event}: the ball is not visible before the decisive moment; give '
                                         'ball_reason: what shows this action answers an incoming ball (e.g. the '
                                         'opponent hit just before, the actor runs to an incoming ball)')
                    key['ball_before'] = before
                    if v.get('ball_reason'):
                        key['ball_reason'] = str(v['ball_reason']).strip()
                if len(fields['key_moment']) < 3:
                    raise ValueError(f'{event}: key_moment (where the decisive moment happens: contact, release, '
                                     'the part turning over) is required')
                try:
                    seconds = float(v.get('key_moment_seconds'))
                except (TypeError, ValueError):
                    raise ValueError(f'{event}: key_moment_seconds (the time of the decisive frame) is required')
                kid = v.get('key_frames_inspection_id')
                if not self._key_covers(state, kid, event, seconds):
                    raise ValueError(f'{event}: cite key_frames_inspection_id from workflow_key_frames for {event} '
                                     f'centred near {seconds:.2f}s, so the decisive frame and {KEY_HALF} native '
                                     'frames either side were seen; decide the label from those frames')
                key = dict(key_moment_seconds=seconds, key_frames_inspection_id=kid)
                if state.get('counts_responses'):
                    key.update(self._swing(state, v, event, seconds, kid))
                    key.update(self._ball_after(state, v, event, seconds, kid))
                side_labels = state['reference'].get('side_labels')
                if side_labels:
                    facing, image_side = v.get('actor_facing'), v.get('contact_side_image')
                    if facing not in FACINGS or image_side not in ('image-left', 'image-right'):
                        raise ValueError(f'{event}: give actor_facing ("toward camera" or "away from camera": which way '
                                         'the actor faces at the decisive moment; in net and court sports each player '
                                         'faces the net, so a player beyond the net faces the camera) and '
                                         'contact_side_image ("image-left" or "image-right": where the action happens '
                                         'relative to the actor in the image). The tool works out their own side.')
                    own = own_side(image_side, facing)
                    expected = side_labels[own]
                    key.update(actor_facing=facing, contact_side_image=image_side, own_side=own)
                    if label != expected:
                        raise ValueError(f'{event}: {image_side} for an actor facing {facing} '
                                         f'is their {own}, which your reference labels "{expected}", not "{label}". Fix '
                                         'the label, or re-check which way they face and where the contact is.')
                    measured = state.get('sides', {}).get(event)
                    last = measured[-1] if measured else None
                    if last:
                        key['side_measurement'] = dict(status=last.get('status'), start_side=last.get('start_side'),
                                                       inspection_id=last['inspection_id'])
                    measured_own = own_side(last['start_side'], facing) if last and last.get('start_side') else None
                    if last and last.get('status') == 'stable' and measured_own and measured_own != own:
                        reason = str(v.get('measurement_override_reason') or '').strip()
                        if len(reason) < 20:
                            raise ValueError(f'{event}: the side measurement is stable ({last["start_side"]} at the '
                                             f'start of the swing, their {measured_own}) but you recorded '
                                             f'{image_side}. Re-check the frames; keep yours only with '
                                             'measurement_override_reason saying what the frames show')
                        key['measurement_override_reason'] = reason
                row = next(e for e in state['events'] if e['event'] == event)
                hit = min((h for h in row.get('ball_hits', []) if abs(h['contact_seconds'] - seconds) <= 0.6),
                          key=lambda h: abs(h['contact_seconds'] - seconds), default=None)
                if hit:
                    key['ball_hit'] = dict(hit_id=hit['hit_id'], contact_seconds=hit['contact_seconds'],
                                           side=hit['side'], incoming=hit['incoming'])
                    measured = hit['side']
                    if (side_labels and measured['image_side'] in ('image-left', 'image-right')
                            and measured['share_same_side'] >= 0.5 and key.get('contact_side_image')
                            and key['contact_side_image'] != measured['image_side']):
                        reason = str(v.get('measurement_override_reason') or '').strip()
                        if len(reason) < 20:
                            raise ValueError(f'{event}: the ball track puts contact on {measured["image_side"]} of the '
                                             f'hitter ({measured["offset_px"]:+.0f} px from the torso, hit '
                                             f'{hit["hit_id"]} at {hit["contact_seconds"]}s) but you recorded '
                                             f'{key["contact_side_image"]}. Re-check the key frames; keep yours only '
                                             'with measurement_override_reason saying what the frames show')
                        key['measurement_override_reason'] = reason
                    if state.get('counts_responses') and self._measured_start(hit):
                        key.update(self._opponent_hit(state, v, event, hit))
                    if (state.get('counts_responses') and not hit['incoming']['from_opponent']
                            and v.get('ball_before') == 'arriving from another player'
                            and len(str(v.get('ball_reason') or '').strip()) < 20):
                        raise ValueError(f'{event}: the ball track saw no ball at a player on the other end in the '
                                         f'{2.0:.0f} s before hit {hit["hit_id"]} (a first stroke of a point, such '
                                         'as a serve, has none). Re-check the key frames; keep "arriving from '
                                         'another player" only with ball_reason saying where the ball came from')
                peaks = row.get('motion_peaks_seconds') or []
                offset = min((abs(seconds - t) for t in peaks), default=0.0)
                if offset > PEAK_SLACK:
                    reason = str(v.get('key_offset_reason') or '').strip()
                    if len(reason) < 15:
                        raise ValueError(f'{event}: key_moment_seconds {seconds:.2f} is {offset:.2f}s from the measured '
                                         f'motion peak(s) {peaks}. The decisive frame (contact, release) is usually at '
                                         'the peak; a later frame is often the follow-through. Check key frames at the '
                                         'peak, or give key_offset_reason saying what the peak frames show instead')
                    key['key_offset_reason'] = reason
            if decision == 'exclude':
                row = next(e for e in state['events'] if e['event'] == event)
                hits = row.get('ball_hits', [])
                implied = [h for h in hits if h.get('implied')]
                if implied:
                    reason = str(v.get('implied_reason') or '').strip()
                    if len(reason) < 30:
                        raise ValueError(f'{event} holds implied hit {implied[0]["hit_id"]}: {implied[0]["implied"]["note"]} '
                                         'Excluding it needs implied_reason: which of the hits '
                                         f'{implied[0]["implied"]["between"]} is not a real hit, from its key frames')
                    key['implied_reason'] = reason
                starts = [h for h in hits if not h['incoming']['from_opponent']]
                if hits:
                    # A measured hit is excluded only from native frames at that hit, never from a strip alone.
                    target = starts[0] if starts and not state.get('counts_responses') else None
                    try:
                        seconds = float(v.get('key_moment_seconds'))
                    except (TypeError, ValueError):
                        seconds = None
                    near = (target if target is not None else
                            min(hits, key=lambda h: abs(h['contact_seconds'] - seconds)) if seconds is not None else hits[0])
                    kid = v.get('key_frames_inspection_id')
                    if (seconds is None or abs(near['contact_seconds'] - seconds) > HIT_SLACK
                            or not self._key_covers(state, kid, event, seconds)):
                        raise ValueError(f'{event} holds measured hit {near["hit_id"]} at {near["contact_seconds"]}s'
                                         + (' with NO incoming ball (as at the start of a point)' if target else '')
                                         + f'. To exclude it, run workflow_key_frames for {event} centred on that hit '
                                         'and cite key_frames_inspection_id with key_moment_seconds at the contact; '
                                         'decide from those native frames, not from a strip')
                    key.update(key_moment_seconds=seconds, key_frames_inspection_id=kid,
                               ball_hit=dict(hit_id=near['hit_id'], contact_seconds=near['contact_seconds'],
                                             incoming=near['incoming']))
                    other_actor = v.get('actor_is_subject') is False and len(actor_seen) >= 5
                    if target is not None and self._measured_start(target) and not other_actor:
                        # Excluded only as someone else's start of play (actor_is_subject false), or by showing
                        # the opponent's earlier hit.
                        key.update(self._opponent_hit(state, v, event, target))
                    elif target is not None and other_actor:
                        key['actor_is_subject'] = False
                    elif target is not None:
                        reason = str(v.get('start_of_play_reason') or '').strip()
                        if len(reason) < 20:
                            raise ValueError(f'{event}: the ball track saw no ball at the other player before hit '
                                             f'{target["hit_id"]} ({target["contact_seconds"]}s), as for an action that '
                                             'starts play. Excluding it needs start_of_play_reason: what its key frames '
                                             'show instead (e.g. where the ball came from)')
                        key['start_of_play_reason'] = reason
            if event in recorded and not revision_reason.strip():
                raise ValueError(f'{event} was already reviewed; give revision_reason to record a new verdict')
            history = recorded.get(event, {}).get('history', [])
            history.append(dict(decision=decision, label=label if decision == 'include' else '',
                                inspection_id=v['inspection_id'], **fields, **key,
                                **({'revision_reason': revision_reason} if event in recorded else {})))
            recorded[event] = dict(history[-1], history=history)
        self.save(state)
        included = [x for x in recorded.values() if x['decision'] == 'include']
        tallies = {}
        for x in included:
            tallies[x['label']] = tallies.get(x['label'], 0) + 1
        result = dict(reviewed=len(recorded), events=len(state['events']),
                      unreviewed=[e['event'] for e in state['events'] if e['event'] not in recorded],
                      included=len(included), excluded=len(recorded) - len(included), tallies_by_label=tallies)
        check = self.uniform_check(state)
        if check:
            result['recheck'] = check
        pairs = self.close_pairs(state)
        if pairs:
            result['close_pairs'] = dict(pairs=pairs, do='workflow_confirm_separate, or exclude one row of a pair '
                                                         'that is the same action (revision_reason)')
        return result

    def close_pairs(self, state):
        """Pairs of included events with decisive moments under PAIR_SECONDS apart, not yet confirmed separate."""
        included = sorted(((v['key_moment_seconds'], k) for k, v in state.get('verdicts', {}).items()
                           if v['decision'] == 'include' and 'key_moment_seconds' in v))
        confirmed = {tuple(sorted(c['events'])) for c in state.get('separate', [])}
        pairs = []
        for (ta, a), (tb, b) in zip(included, included[1:]):
            if tb - ta < PAIR_SECONDS and tuple(sorted((a, b))) not in confirmed:
                pairs.append(tuple(sorted((a, b))))
        return pairs

    def confirm_separate(self, video_path, events, inspection_ids, note):
        self._locked()
        state = self._state('quick_events')
        pair = tuple(sorted(events or []))
        if pair not in self.close_pairs(state):
            raise ValueError(f'{list(pair)} is not an unconfirmed close pair; pending: {self.close_pairs(state)}')
        shown = self._shown_events(state)
        if not isinstance(inspection_ids, list) or not all(any(i in shown.get(e, ()) for i in inspection_ids) for e in pair):
            raise ValueError('inspection_ids: strips/key-frames views (workflow_strips or workflow_key_frames) that show '
                             'each of the two events')
        if len(str(note).strip()) < 20:
            raise ValueError('note: what the frames show between the two decisive moments (e.g. the first action '
                             'completes and a second one starts)')
        state.setdefault('separate', []).append(dict(events=list(pair), inspection_ids=inspection_ids, note=note))
        self.save(state)
        return dict(confirmed=list(pair), pending=self.close_pairs(state))

    def uniform_check(self, state):
        labels = (state.get('reference') or {}).get('labels', {})
        verdicts = state.get('verdicts', {})
        included = {k: v for k, v in verdicts.items() if v['decision'] == 'include'}
        tallies = {v['label'] for v in included.values()}
        excluded = [k for k, v in verdicts.items() if v['decision'] == 'exclude']
        if len(labels) < 2 or len(included) < UNIFORM_LABEL_MIN or len(tallies) != 1:
            return None
        rechecked = [k for k, v in verdicts.items()
                     if len({h['inspection_id'] for h in v['history']}) >= 2]
        if len(rechecked) >= UNIFORM_RECHECKS:
            return None
        return (f'All {len(included)} included events carry the label "{next(iter(tallies))}" and {len(excluded)} '
                'were excluded. Re-open at least ' + str(UNIFORM_RECHECKS) + ' events (excluded ones too) on a new '
                'workflow_strips page with a tighter roi (event_rois) or more frames, and record each again with '
                'workflow_review (revision_reason) citing the new page: check where the moving part STARTS, not '
                'only where it ends. Keep or change each verdict as the frames show.')

    # -- subject at end --------------------------------------------------------------------
    def subject(self, video_path, identifier, features, seed_seconds, seed_xy, inspection_id):
        state = self._state('subject_at_end')
        self._inspection(inspection_id)
        if len(str(features).strip()) < 15 or not str(identifier).strip():
            raise ValueError('identifier (as read) and features (colours, cap, number, markings) are required')
        if not (isinstance(seed_xy, list) and len(seed_xy) == 2):
            raise ValueError('seed_xy: [x, y] source pixels on the subject at seed_seconds')
        state['subject'] = dict(identifier=identifier, features=features, seed_seconds=float(seed_seconds),
                                seed_xy=seed_xy, inspection_id=inspection_id)
        self.save(state)
        return dict(recorded=True, steps=self.steps(state))

    def follow_summaries(self):
        """sheet_id -> {summary of the whole follow run, pages: {page: inspection_id}}."""
        folder = self.dir / 'follow'
        return {p.stem: json.loads(p.read_text()) for p in folder.glob('*.json')} if folder.is_dir() else {}

    def record_follow(self, inspection_id, summary):
        folder = self.dir / 'follow'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{summary["sheet_id"]}.json'
        stored = json.loads(path.read_text()) if path.is_file() else dict(summary, pages_viewed={})
        stored['pages_viewed'][str(summary['page'])] = inspection_id
        path.write_text(json.dumps(stored))

    def _sheet_of(self, inspection_id):
        for sheet_id, stored in self.follow_summaries().items():
            if inspection_id in stored['pages_viewed'].values():
                return sheet_id
        raise ValueError(f'{inspection_id}: not a video_follow_sheet page shown in this workflow')

    def unchecked_crossings(self, state):
        if state.get('family') != 'subject_at_end':
            return []
        summaries = self.follow_summaries()
        checks = state.get('identity_checks', [])
        missing = []
        for sheet_id in state.get('follow_used') or list(summaries):
            summary = summaries.get(sheet_id, {})
            for item in list(summary.get('crossings', [])) + list(summary.get('forks', [])):
                t = float(item['seconds'])
                if not any(c['sheet_id'] == sheet_id and abs(c['at_seconds'] - t) <= 1.0 for c in checks):
                    missing.append(f'sheet {sheet_id} at {t:.2f}s')
        return missing

    def identity_check(self, video_path, follow_inspection_id, at_seconds, verdict, features_seen, inspection_id):
        state = self._state('subject_at_end')
        sheet_id = self._sheet_of(follow_inspection_id)
        self._inspection(inspection_id)
        if verdict not in ('same', 'different', 'unclear'):
            raise ValueError('verdict: same, different or unclear')
        if len(str(features_seen).strip()) < 10:
            raise ValueError('features_seen: the features visible after the crossing that decide the verdict')
        state.setdefault('identity_checks', []).append(dict(
            sheet_id=sheet_id, at_seconds=float(at_seconds), verdict=verdict,
            features_seen=features_seen, inspection_id=inspection_id))
        used = state.setdefault('follow_used', [])
        if sheet_id not in used:
            used.append(sheet_id)
        self.save(state)
        note = ('' if verdict == 'same' else 'After a different/unclear verdict the sheet no longer shows the subject: '
                're-identify it from its features near that moment and follow it again from there.')
        return dict(recorded=True, unchecked=self.unchecked_crossings(state), note=note)

    def end_state(self, video_path, moment_seconds, follow_inspection_ids, subject_inspection_id,
                  identification, ahead):
        state = self._state('subject_at_end')
        subject = state.get('subject')
        if not subject:
            raise ValueError('Record workflow_subject first')
        self._inspection(subject_inspection_id)
        if len(str(identification).strip()) < 10:
            raise ValueError('identification: which features identify the subject at that moment')
        summaries = self.follow_summaries()
        checks = state.get('identity_checks', [])
        spans, sheets = [], []
        for iid in follow_inspection_ids:
            sheet_id = self._sheet_of(iid)
            if sheet_id in sheets:
                continue
            sheets.append(sheet_id)
            stored = summaries[sheet_id]
            unseen = [p for p in range(stored['pages']) if str(p) not in stored['pages_viewed']]
            if unseen:
                raise ValueError(f'Follow sheet {sheet_id}: view every page (missing pages {unseen})')
            start, end = stored['interval_seconds']
            stop = min([c['at_seconds'] for c in checks if c['sheet_id'] == sheet_id and c['verdict'] != 'same']
                       or [end])
            spans.append((start, stop))
        used = state.setdefault('follow_used', [])
        used.extend(i for i in sheets if i not in used)
        if self.unchecked_crossings(state):
            raise ValueError('Check every crossing/fork first with workflow_identity_check: '
                             + ', '.join(self.unchecked_crossings(state)[:8]))
        reach = subject['seed_seconds']
        for start, stop in sorted(spans):
            if start <= reach + 1.0:
                reach = max(reach, stop)
        if reach < float(moment_seconds) - 1.0:
            raise ValueError(f'The cited follow sheets keep the subject confirmed only up to {reach:.2f}s; follow it '
                             f'(re-seeded where needed) up to {float(moment_seconds):.2f}s')
        if not isinstance(ahead, list):
            raise ValueError('ahead: [{description, inspection_id}] for every subject ahead of it at that moment')
        for k, item in enumerate(ahead):
            self._inspection(item.get('inspection_id'))
            if len(str(item.get('description', '')).strip()) < 3:
                raise ValueError(f'ahead[{k}]: describe it')
        state['end_state'] = dict(moment_seconds=float(moment_seconds), follow_inspection_ids=follow_inspection_ids,
                                  subject_inspection_id=subject_inspection_id, identification=identification,
                                  ahead=ahead)
        self.save(state)
        return dict(recorded=True, rank=len(ahead) + 1, steps=self.steps(state))

    # -- distinct entities -----------------------------------------------------------------
    # -- bounce ledger -----------------------------------------------------------------------
    def set_court(self, video_path, corners, seconds, inspection_id):
        import court as C
        self._locked()
        state = self._state('bounce_ledger')
        inspection = self._inspection(inspection_id)
        if not any(abs(f['seconds'] - float(seconds)) <= 0.1 for f in inspection['frames']):
            raise ValueError('inspection_id must show the frame at seconds')
        if state.get('bounces'):
            raise ValueError('Bounces were already recorded; call workflow_start again to change the court')
        state['court'] = dict(corners=[[float(v) for v in c] for c in corners], seconds=float(seconds),
                              homography=C.fit(corners).tolist(), inspection_id=inspection_id, fit_px=None)
        state.pop('court_view', None)
        self.save(state)
        return state['court']

    def record_court_view(self, inspection_id, fit_px=None):
        state = self._state('bounce_ledger')
        state['court_view'] = inspection_id
        state['court']['fit_px'] = fit_px
        self.save(state)

    def set_rallies(self, video_path, rallies, revision_reason=''):
        self._locked()
        state = self._state('bounce_ledger')
        duration = self._video(video_path)['duration_seconds']
        if state.get('bounces') and len(str(revision_reason).strip()) < 10:
            raise ValueError('Bounces were already recorded; give revision_reason to change the rallies')
        if not isinstance(rallies, list) or not rallies:
            raise ValueError('rallies: [{point, start_seconds, end_seconds, shots: [contact seconds in order], ending}]')
        saved = []
        for r in rallies:
            point = int(r.get('point'))
            start, end = float(r.get('start_seconds')), float(r.get('end_seconds'))
            shots = [float(t) for t in r.get('shots') or []]
            if not (0 <= start < end <= duration + 0.05) or not shots or shots != sorted(shots) \
                    or not all(start <= t <= end for t in shots):
                raise ValueError(f'point {point}: start < end within the video, and shots (contact times, the serve '
                                 'first) in order inside it')
            if len(str(r.get('ending') or '').strip()) < 10:
                raise ValueError(f'point {point}: ending - how the point ended (e.g. a missed return, the ball out)')
            bounds = shots + [end]
            flights = [f'P{point}F{j + 1}' for j in range(len(shots))]
            saved.append(dict(point=point, start_seconds=start, end_seconds=end, shots=shots,
                              ending=str(r['ending']).strip(), flights=flights,
                              windows={f: [bounds[j], bounds[j + 1]] for j, f in enumerate(flights)}))
        if len({r['point'] for r in saved}) != len(saved):
            raise ValueError('each point once')
        state['rallies'] = sorted(saved, key=lambda r: r['point'])
        if revision_reason:
            state.setdefault('revisions', []).append(str(revision_reason).strip())
            state['bounces'] = {k: v for k, v in state.get('bounces', {}).items()
                                if any(k in r['flights'] for r in saved)}
        self.save(state)
        return state['rallies']

    def flight(self, state, flight_id):
        for r in state.get('rallies', []):
            if flight_id in r['windows']:
                return r, r['windows'][flight_id]
        raise ValueError(f'{flight_id!r}: not a flight from workflow_rallies')

    def record_flight_view(self, inspection_id, flight_id):
        state = self._state('bounce_ledger')
        state.setdefault('flight_views', {})[inspection_id] = flight_id
        self.save(state)

    def set_bounces(self, video_path, bounces, revision_reason=''):
        import court as C
        self._locked()
        state = self._state('bounce_ledger')
        if not state.get('court'):
            raise ValueError('Call workflow_court first')
        video = self._video(video_path)
        recorded = state.setdefault('bounces', {})
        views = state.get('flight_views', {})
        if not isinstance(bounces, list) or not bounces:
            raise ValueError('bounces: [{flight, decision, inspection_id, ...}]')
        for b in bounces:
            fid = b.get('flight')
            _, (start, end) = self.flight(state, fid)
            iid = b.get('inspection_id')
            if views.get(iid) != fid:
                raise ValueError(f'{fid}: cite a workflow_flight_frames view of {fid}')
            decision = b.get('decision')
            if decision not in ('bounce seen', 'bounce inferred', 'no bounce'):
                raise ValueError(f'{fid}: decision one of bounce seen | bounce inferred | no bounce')
            note = str(b.get('note') or '').strip()
            if len(note) < 10:
                raise ValueError(f'{fid}: note - what the frames show')
            entry = dict(decision=decision, inspection_id=iid, note=note)
            if decision == 'bounce seen':
                try:
                    seconds = float(b.get('seconds')); x, y = (float(v) for v in b.get('xy'))
                except (TypeError, ValueError):
                    raise ValueError(f'{fid}: a seen bounce needs seconds (a frame of the cited view) and xy, the image '
                                     'point where the ball meets the ground')
                frames = self._inspections()[iid]['frames']
                if not any(abs(f['seconds'] - seconds) <= 0.05 for f in frames) or not (start - 0.05 <= seconds <= end + 0.05):
                    raise ValueError(f'{fid}: seconds must be a frame of the cited view, within the flight')
                if not (0 <= x < video['width'] and 0 <= y < video['height']):
                    raise ValueError(f'{fid}: xy inside the frame')
                H = state['court']['homography']
                speed = self._observed_speed(b)
                sigma = C.bounce_uncertainty(H, [x, y], state['court'].get('fit_px'), speed)
                measured = C.zone(H, [x, y], sigma)
                entry.update(seconds=seconds, xy=[x, y], uncertainty_px=round(sigma, 2), timing_included=speed is not None,
                             **measured)
                if measured['uncertain']:
                    chosen, continued = b.get('zone'), b.get('play_continued')
                    reason = str(b.get('resolution') or '').strip()
                    if chosen not in measured['candidates'] or not isinstance(continued, bool) or len(reason) < 20:
                        raise ValueError(f'{fid}: the point is {measured["margin_metres"]} m from a boundary, within its '
                                         f'measured uncertainty ({measured["uncertainty_metres"]} m), so it could be any of '
                                         f'{measured["candidates"]}: give play_continued (did the rally go on after this '
                                         'bounce - the opponent played the ball and play was not stopped), zone (one of the '
                                         'candidates) and resolution (the evidence that decides it)')
                    if continued and chosen == 'out':
                        raise ValueError(f'{fid}: play continued after this bounce, so it was not out')
                    entry.update(zone=chosen, play_continued=continued, resolution=reason, measured_zone=measured['zone'])
            elif decision == 'bounce inferred':
                side, zone = b.get('side'), b.get('zone')
                reason = str(b.get('reason') or '').strip()
                if side not in ('far', 'near') or zone not in ZONES or len(reason) < 20:
                    raise ValueError(f'{fid}: an inferred bounce needs side (far | near), zone (one of {list(ZONES)}) '
                                     'and reason - what visible evidence places it there')
                entry.update(side=side, zone=zone, reason=reason)
            if fid in recorded and not str(revision_reason).strip():
                raise ValueError(f'{fid} was already recorded; give revision_reason to record it again')
            recorded[fid] = entry
        self.save(state)
        ledger = self.bounce_list(state)
        return dict(recorded=len(recorded), bounces={p: [f"{b['flight']}: {b['side']} {b['zone']}" for b in bs]
                                                     for p, bs in ledger.items()})

    @staticmethod
    def _observed_speed(b):
        """The ball's speed (pixels per frame) from the positions the observer read in the frames just before and
        after the bounce (ball_before_xy, ball_after_xy, each with its frames_apart from the bounce frame)."""
        import numpy as np
        try:
            before, after = np.array(b['ball_before_xy'], float), np.array(b['ball_after_xy'], float)
            frames = float(b['frames_apart'])
        except (KeyError, TypeError, ValueError):
            return None
        return float(np.linalg.norm(after - before) / frames) if frames > 0 else None

    def bounce_list(self, state):
        """{point: [bounce dicts in time order]}; flights without a bounce are skipped."""
        out = {}
        for r in state.get('rallies', []):
            bounces = []
            for f in r['flights']:
                b = state.get('bounces', {}).get(f)
                if b and b['decision'] != 'no bounce':
                    bounces.append(dict(b, flight=f))
            out[r['point']] = bounces
        return out

    def bounce_answer(self, state, operation, labels, value, derivation):
        ledger = self.bounce_list(state)
        def computed(op, args):
            point = int(args[0])
            if point not in ledger:
                raise ValueError(f'point {point} is not in workflow_rallies')
            bounces = ledger[point]
            if op == 'bounce_zone':
                k, origin = int(args[1]), (args[2] if len(args) > 2 else 'from_end')
                if not 1 <= k <= len(bounces):
                    raise ValueError(f'point {point} has {len(bounces)} bounces recorded; k must be 1..{len(bounces)}')
                return bounces[-k if origin == 'from_end' else k - 1]['zone']
            if op == 'most_frequent':
                counts = {}
                for b in bounces:
                    counts[b['zone']] = counts.get(b['zone'], 0) + 1
                best = max(counts.values())
                top = [z for z, c in counts.items() if c == best]
                if len(top) > 1:
                    raise ValueError(f'tie between {top} ({counts}); the question has one answer: check the bounces')
                return top[0]
            raise ValueError('bounce_ledger operation: bounce_zone (labels [point, k, from_end|from_start]) | '
                             'most_frequent (labels [point]) | option (labels [bounce_zone or most_frequent, ...], '
                             'value: the option letter naming the computed zone, derivation quoting it)')
        if operation == 'option':
            if not labels or not str(value or '').strip():
                raise ValueError('option: labels [bounce_zone, point, k, from_end|from_start] or [most_frequent, point] '
                                 'and value, the letter of the option that names the computed zone')
            zone = computed(labels[0], labels[1:])
            if zone.split()[0] not in str(derivation).lower():
                raise ValueError(f'derivation: quote the computed zone ("{zone}") and say which option names it')
            return str(value).strip()
        return computed(operation, labels or [])

    # -- tilt ledger -------------------------------------------------------------------------
    CORNERS = ('far-left', 'far-right', 'near-right', 'near-left')
    EDGES = ('far', 'near', 'left', 'right')

    def object_start(self, video_path, corner, seconds, xy, inspection_id, note):
        self._locked()
        state = self._state('tilt_ledger')
        if corner not in self.CORNERS:
            raise ValueError('corner: one of ' + ', '.join(self.CORNERS) + ' (camera terms: near = toward the camera)')
        inspection = self._inspection(inspection_id)
        if not any(abs(f['seconds'] - float(seconds)) <= 0.25 for f in inspection['frames']):
            raise ValueError('inspection_id must show the frame at seconds')
        if len(str(note).strip()) < 15:
            raise ValueError('note: what the frame shows (the object, the open container, where it sits)')
        state['start'] = dict(corner=corner, seconds=float(seconds), xy=[float(v) for v in xy],
                              inspection_id=inspection_id, note=str(note).strip())
        self.save(state)
        return state['start']

    def set_pose(self, pose):
        state = self._state('tilt_ledger')
        if state.get('tilts'):
            state.setdefault('revisions', []).append('pose measured again; tilts must be recorded again')
            state['tilts'], state['tilts_cover'], state['dismissed'] = None, [], {}
        state['pose'] = pose
        state['tilt_views'] = {}
        self.save(state)

    def record_tilt_view(self, inspection_id, candidates, interval):
        state = self._state('tilt_ledger')
        for c in candidates:
            state.setdefault('tilt_views', {})[f'{inspection_id}:{c}'] = c
        state.setdefault('tilt_view_spans', {})[inspection_id] = interval
        self.save(state)

    def set_tilts(self, video_path, tilts, dismissed=None, revision_reason=''):
        import box as B
        self._locked()
        state = self._state('tilt_ledger')
        if not state.get('start') or not state.get('pose'):
            raise ValueError('Record workflow_object_start and workflow_box_pose first')
        if state.get('tilts') is not None and len(str(revision_reason).strip()) < 10:
            raise ValueError('Tilts were already recorded; give revision_reason to record them again')
        cands = {c['candidate']: c for c in state['pose']['candidates']}
        spans = state.get('tilt_view_spans', {})
        saved, cover = [], set()
        last_end = -1.0
        for n, t in enumerate(tilts or []):
            start, end = float(t.get('start_seconds')), float(t.get('end_seconds'))
            if not start < end or start < last_end - 1e-6:
                raise ValueError(f'tilt {n + 1}: start < end, tilts in time order and not overlapping')
            last_end = end
            lower = t.get('lower')
            if not isinstance(lower, list) or not 1 <= len(lower) <= 2 or any(e not in self.EDGES for e in lower) \
                    or {'far', 'near'} <= set(lower) or {'left', 'right'} <= set(lower):
                raise ValueError(f'tilt {n + 1}: lower - the lower edge(s) in camera terms, one or two of '
                                 f'{self.EDGES}, never both ends of one axis (a corner down = e.g. ["far", "right"])')
            iid = t.get('inspection_id')
            span = spans.get(iid)
            if not span or span[1] < start or span[0] > end:
                raise ValueError(f'tilt {n + 1}: inspection_id must be a workflow_tilt_frames view covering this tilt')
            if len(str(t.get('seen') or '').strip()) < 15:
                raise ValueError(f'tilt {n + 1}: seen - what the frames show (which face shrinks or grows, which way '
                                 'the outline turns) that makes those edges lower')
            inside = [c for c in cands.values() if c['peak_seconds'] >= start - 1e-6 and c['peak_seconds'] <= end + 1e-6]
            disagree = []
            for c in inside:
                said = ' '.join(c['measured_reading'])
                for e in lower:
                    opposite = {'far': 'near lower', 'near': 'far lower', 'left': 'right lower', 'right': 'left lower'}[e]
                    if opposite in said:
                        disagree.append(f'{c["candidate"]} measured "{said}"')
            if disagree and len(str(t.get('measurement_note') or '').strip()) < 20:
                raise ValueError(f'tilt {n + 1}: the measurement disagrees with lower={lower} ({"; ".join(disagree)}). '
                                 'Look again; if the frames clearly show your reading, give measurement_note saying '
                                 'what the measurement got wrong (a hand over the edge, the box turned)')
            cover.update(c['candidate'] for c in inside)
            saved.append(dict(start_seconds=start, end_seconds=end, lower=list(lower), inspection_id=iid,
                              seen=str(t['seen']).strip(), candidates=[c['candidate'] for c in inside],
                              **({'measurement_note': str(t['measurement_note']).strip()} if t.get('measurement_note') else {})))
        dis = {}
        for d in dismissed or []:
            c = d.get('candidate')
            if c not in cands:
                raise ValueError(f'dismissed: {c!r} is not a candidate from workflow_box_pose')
            if c in cover:
                raise ValueError(f'dismissed: {c} lies inside a recorded tilt')
            iid = d.get('inspection_id')
            span = spans.get(iid)
            if not span or span[1] < cands[c]['start_seconds'] or span[0] > cands[c]['end_seconds']:
                raise ValueError(f'dismissed {c}: inspection_id must be a workflow_tilt_frames view of it')
            if len(str(d.get('reason') or '').strip()) < 20:
                raise ValueError(f'dismissed {c}: reason - why no edge is lower there (lifted level, turned flat, the '
                                 'mask lost the box, a hand over the edge)')
            dis[c] = dict(reason=str(d['reason']).strip(), inspection_id=iid)
        state['tilts'], state['tilts_cover'], state['dismissed'] = saved, sorted(cover), dis
        if revision_reason:
            state.setdefault('revisions', []).append(str(revision_reason).strip())
        self.save(state)
        unsettled = [c for c in cands if c not in cover and c not in dis]
        corner = B.final_corner(state['start']['corner'], [t['lower'] for t in saved])
        return dict(tilts=len(saved), unsettled_candidates=unsettled, object_corner_now=corner,
                    image_terms=B.image_terms(corner))

    def tilt_answer(self, state, operation, labels, value, derivation):
        import box as B
        corner = B.final_corner(state['start']['corner'], [t['lower'] for t in state['tilts']])
        image = B.image_terms(corner)
        if operation == 'final_corner':
            return f'{corner} ({image} in the image)'
        if operation == 'option':
            if not str(value or '').strip():
                raise ValueError('option: value is the letter of the option that names the computed corner')
            d = str(derivation).lower()
            if image not in d and corner not in d:
                raise ValueError(f'derivation: quote the computed corner ("{image}" in the image, "{corner}" in camera '
                                 'terms), the question\'s number for it, and the option that names it')
            return str(value).strip()
        raise ValueError('tilt_ledger operation: final_corner | option (value: the letter of the option naming the '
                         'computed corner; derivation quoting it and the question\'s mapping)')

    # -- contact ledger ----------------------------------------------------------------------
    TOUCH_KINDS = ('hit', 'block')                       # a player meets the ball (verified against person tracks)
    END_KINDS = ('floor', 'out', 'net_fault', 'other_end')   # the ball is dead: the rally ends here
    CONTACT_KINDS = TOUCH_KINDS + ('toss', 'fake', 'net', 'other') + END_KINDS
    MAGNIFYING_TOOLS = {'workflow_contact_frames', 'workflow_touch_view', 'video_follow_sheet',
                        'external_model_identity_view'}
    LINK_TOOLS = {'workflow_player_tracks', 'workflow_contact_frames', 'workflow_touch_view'}
    IDENTITY_SLACK = 1.0   # seconds between a hit and the magnified view its identity check cites
    TEAM_HITS = 3          # hits a team may make before the ball crosses the net (a block not counted)
    BODY_PARTS = (r'\b(?:hand|finger|palm|fist|wrist|forearm|arm|elbow|platform|head|shoulder|chest|body|torso|'
                  r'leg|knee|thigh|foot|feet|shin)s?\b')
    BLOCK_LABELS = ('include_blocks', 'exclude_blocks')
    UNTRACKED = 'untracked'   # track_id of a player credited without a person track at the contact
    NET_TOOLS = {'workflow_contact_frames', 'workflow_player_tracks', 'video_frames', 'workflow_touch_view'}

    def _magnified(self, inspection, video):
        """A view that enlarges part of the frame: a magnifying tool, or frames cropped to a region of interest."""
        if inspection['tool'] in self.MAGNIFYING_TOOLS:
            return True
        full = video['width'] * video['height']
        for f in inspection['frames']:
            roi = f.get('roi') or f.get('crop_source_box')
            if isinstance(roi, list) and len(roi) == 4 and (roi[2] - roi[0]) * (roi[3] - roi[1]) < full:
                return True
        return False

    # person tracks and the ball path are kept beside state.json (they can be long)
    def _side_file(self, name):
        return self.dir / name

    def _people(self):
        path = self._side_file('people.json')
        if not path.is_file():
            return {}
        stamp = path.stat().st_mtime_ns
        if getattr(self, '_people_cache', (None, None))[0] != stamp:
            self._people_cache = (stamp, {int(f): v for f, v in json.loads(path.read_text()).items()})
        return self._people_cache[1]

    def _ball_path(self):
        path = self._side_file('ball_path.json')
        if not path.is_file():
            return {}
        stamp = path.stat().st_mtime_ns
        if getattr(self, '_ball_cache', (None, None))[0] != stamp:
            self._ball_cache = (stamp, {int(f): tuple(v) for f, v in json.loads(path.read_text()).items()})
        return self._ball_cache[1]

    def _fps(self, state):
        return 1.0 / max(self._frame_seconds(state), 1e-6)

    def _frame_of(self, video, t):
        elapsed = video['elapsed']
        return min(range(len(elapsed)), key=lambda k: abs(elapsed[k] - t))

    def set_player_tracks(self, results_path, boxes, info, summary):
        """Store the person boxes of a SAM3 result (people.py). A different result clears the track links."""
        state = self._state('contact_ledger')
        previous = (state.get('player_tracks') or {}).get('results_path')
        self.dir.mkdir(exist_ok=True)
        tmp = self._side_file('people.tmp')
        tmp.write_text(json.dumps({str(f): v for f, v in boxes.items()}))
        tmp.replace(self._side_file('people.json'))
        state['player_tracks'] = dict(results_path=str(results_path), prompt=info.get('prompt'),
                                      tracks=[t['track_id'] for t in summary])
        cleared = False
        if previous and previous != str(results_path) and state.get('players'):
            state['players'], state['contacts'], state['contacts_cover'], state['contacts_dismissed'] = {}, None, [], {}
            state.setdefault('revisions', []).append('person tracks changed (track ids belong to one SAM3 run); '
                                                     'players and contacts must be recorded again')
            cleared = True
        self.save(state)
        return cleared

    def _linked(self, players, track_id, t, frame):
        """Registered players whose link to track_id holds at time t."""
        return [pid for pid, p in players.items() for link in p.get('tracks', [])
                if link['track_id'] == track_id and link['start_seconds'] - frame <= t <= link['end_seconds'] + frame]

    def set_players(self, video_path, players, revision_reason=''):
        self._locked()
        state = self._state('contact_ledger')
        if not state.get('player_tracks'):
            raise ValueError('Run workflow_player_tracks first (a SAM3 "person" result): every registered player is '
                             'linked to the person track(s) that follow them')
        if state.get('players') and len(str(revision_reason).strip()) < 10:
            raise ValueError('Players were already registered; give revision_reason to register them again')
        video = self._video(video_path)
        people = self._people()
        elapsed = video['elapsed']
        frame = self._frame_seconds(state)
        present_at = {}
        for f, row in people.items():
            for tid in row:
                present_at.setdefault(tid, []).append(f)
        saved = {}
        for k, p in enumerate(players or []):
            pid, team = str(p.get('id') or '').strip(), str(p.get('team') or '').strip()
            if not pid or not team:
                raise ValueError(f'players[{k}]: id and team are required')
            if pid in saved:
                raise ValueError(f'players[{k}]: id {pid!r} is used twice')
            if len(str(p.get('description') or '').strip()) < 10:
                raise ValueError(f'{pid}: description - the features that tell this player apart (shirt number, '
                                 'position on court, appearance)')
            inspection = self._inspection(p.get('inspection_id'))
            if not self._magnified(inspection, video):
                raise ValueError(f'{pid}: inspection_id must be a MAGNIFIED view showing the player (e.g. '
                                 'workflow_contact_frames with roi, or video_frames with a tight roi)')
            links = []
            for j, link in enumerate(p.get('tracks') or []):
                tid = str(link.get('track_id') or '').strip()
                where = f'{pid} tracks[{j}]'
                if tid not in present_at:
                    raise ValueError(f'{where}: {tid!r} is not a person track of the workflow_player_tracks result')
                try:
                    a, b = float(link.get('start_seconds')), float(link.get('end_seconds'))
                except (TypeError, ValueError):
                    raise ValueError(f'{where}: start_seconds and end_seconds - the stretch where this track follows '
                                     f'{pid}')
                if not a <= b:
                    raise ValueError(f'{where}: start_seconds <= end_seconds')
                frames_in = [f for f in present_at[tid] if a - frame / 2 <= elapsed[f] <= b + frame / 2]
                if not frames_in:
                    raise ValueError(f'{where}: track {tid} is not present between {a} and {b} s')
                view = self._inspection(link.get('inspection_id'), self.LINK_TOOLS)
                shown = {fr['frame_index'] for fr in view['frames']}
                if not shown & set(frames_in):
                    raise ValueError(f'{where}: inspection_id must show a frame between {a} and {b} s where track '
                                     f'{tid} is present (its label drawn on {pid})')
                links.append(dict(track_id=tid, start_seconds=a, end_seconds=b, inspection_id=link['inspection_id']))
            entry = dict(id=pid, team=team, description=str(p['description']).strip(),
                         inspection_id=p['inspection_id'], tracks=links)
            if not links:
                reason = str(p.get('no_track_reason') or '').strip()
                if len(reason) < 20:
                    raise ValueError(f'{pid}: tracks - link the player to the person track(s) that follow them '
                                     '([{"track_id", "start_seconds", "end_seconds", "inspection_id"}]); only a '
                                     'player no track follows may give no_track_reason instead (such a player is '
                                     'credited with a touch only as track_id "untracked", with an identity_view)')
                entry['no_track_reason'] = reason
            saved[pid] = entry
        teams = sorted({p['team'] for p in saved.values()})
        if len(teams) < 2:
            raise ValueError('Register the players of BOTH teams on court (each player with its team label)')
        claims = [(pid, link) for pid, p in saved.items() for link in p['tracks']]
        for n, (pa, la) in enumerate(claims):
            for pb, lb in claims[n + 1:]:
                if (pa != pb and la['track_id'] == lb['track_id'] and
                        min(la['end_seconds'], lb['end_seconds']) - max(la['start_seconds'], lb['start_seconds']) > frame):
                    raise ValueError(f'Track {la["track_id"]} is linked to both {pa} and {pb} over the same time; a '
                                     'track follows one body at a time - split the link where the track switches')
        state['players'] = saved
        if revision_reason:
            state.setdefault('revisions', []).append(str(revision_reason).strip())
        stale = [c for c in (state.get('contacts') or []) if c.get('player_id') and (
            c['player_id'] not in saved or (c['kind'] in self.TOUCH_KINDS and c['player_id'] not in
                                            self._linked(saved, c['track_id'], c['seconds'], frame)))]
        if stale:
            state['contacts'], state['contacts_cover'], state['contacts_dismissed'] = None, [], {}
            state.setdefault('revisions', []).append('players changed; contacts must be recorded again')
        self.save(state)
        return dict(players=len(saved), on_court={t: sum(p['team'] == t for p in saved.values()) for t in teams},
                    linked_tracks={pid: [l['track_id'] for l in p['tracks']] for pid, p in saved.items()},
                    contacts_cleared=bool(stale))

    def _ball_ref(self):
        """{frame: [x_ref, y_ref, shot_first, up_x, up_y, scale]} for detected frames (contacts.reference_points)."""
        path = self._side_file('ball_ref.json')
        if not path.is_file():
            return {}
        stamp = path.stat().st_mtime_ns
        if getattr(self, '_ref_cache', (None, None))[0] != stamp:
            self._ref_cache = (stamp, {int(f): v for f, v in json.loads(path.read_text()).items()})
        return self._ref_cache[1]

    def _frame_ref(self):
        """{frame: [m00, m01, m02, m10, m11, m12, shot_first]} (contacts.frame_transforms); {} when not stored."""
        path = self._side_file('frame_ref.json')
        if not path.is_file():
            return {}
        stamp = path.stat().st_mtime_ns
        if getattr(self, '_frame_ref_cache', (None, None))[0] != stamp:
            self._frame_ref_cache = (stamp, {int(f): v for f, v in json.loads(path.read_text()).items()})
        return self._frame_ref_cache[1]

    def set_ball_track(self, analysis, path=None, ref=None, transforms=None):
        """analysis: candidates etc.; path: {frame: (x, y, how)} for every frame (contacts.ball_path); ref: the
        detections in compensated coordinates (contacts.reference_points), for the block and ball-side checks;
        transforms: every frame's map into its shot's coordinates (contacts.frame_transforms), for the close-touch
        check."""
        state = self._state('contact_ledger')
        old = [(c['candidate'], c['start_frame'], c['end_frame']) for c in (state.get('ball_track') or {}).get('candidates', [])]
        new = [(c['candidate'], c['start_frame'], c['end_frame']) for c in analysis['candidates']]
        if state.get('contacts') is not None and old != new:
            state['contacts'], state['contacts_cover'], state['contacts_dismissed'] = None, [], {}
            state.setdefault('revisions', []).append('ball track changed; contacts must be recorded again')
        if path is not None:
            self.dir.mkdir(exist_ok=True)
            tmp = self._side_file('ball_path.tmp')
            tmp.write_text(json.dumps({str(f): [round(p[0], 2), round(p[1], 2), p[2]] for f, p in path.items() if p}))
            tmp.replace(self._side_file('ball_path.json'))
        if ref is not None:
            self.dir.mkdir(exist_ok=True)
            tmp = self._side_file('ball_ref.tmp')
            tmp.write_text(json.dumps({str(f): v for f, v in ref.items()}))
            tmp.replace(self._side_file('ball_ref.json'))
        if transforms is not None:
            self.dir.mkdir(exist_ok=True)
            tmp = self._side_file('frame_ref.tmp')
            tmp.write_text(json.dumps({str(f): v for f, v in transforms.items()}))
            tmp.replace(self._side_file('frame_ref.json'))
        state['ball_track'] = analysis
        self.save(state)

    def set_net(self, video_path, marks, not_visible_reason='', revision_reason=''):
        """The net's position for the ball-side checks. marks (from workflow_net): [{seconds, frame, shot, a, b (two
        floor points under the net in the shot's compensated coordinates), sign {team: +1 | -1}, margin, height_px,
        inspection_id, points, team_points}], or not_visible_reason (then the ball's side is unknown everywhere)."""
        self._locked()
        state = self._state('contact_ledger')
        players = state.get('players') or {}
        teams = sorted({p['team'] for p in players.values()})
        if not teams:
            raise ValueError('Register the players first (workflow_players): the net mark names each team\'s side')
        if state.get('net') and len(str(revision_reason).strip()) < 10:
            raise ValueError('The net was already marked; give revision_reason to mark it again')
        if not marks:
            reason = str(not_visible_reason or '').strip()
            if len(reason) < 20:
                raise ValueError('Mark the net (floor_points and team_points at one frame), or give not_visible_reason '
                                 '(why no frame shows where the net meets the floor)')
            net = dict(marks=[], not_visible=reason)
        else:
            for k, m in enumerate(marks):
                if sorted(m['sign']) != teams:
                    raise ValueError(f'mark {k + 1}: team_points must name every team ({", ".join(teams)})')
                if sorted(m['sign'].values()) != [-1, 1]:
                    raise ValueError(f'mark {k + 1}: the team points must lie on opposite sides of the net line, each '
                                     f'farther from it than the margin ({m["margin"]} px): a point on the floor of each '
                                     'team\'s half, e.g. at a player\'s feet')
            net = dict(marks=list(marks))
        if state.get('contacts') is not None and state.get('net') != net:
            state['contacts'], state['contacts_cover'], state['contacts_dismissed'] = None, [], {}
            state.setdefault('revisions', []).append('net changed; contacts must be recorded again')
        state['net'] = net
        if revision_reason:
            state.setdefault('revisions', []).append(str(revision_reason).strip())
        self.save(state)
        return net

    def _net_mark(self, state, frame):
        p = self._ball_ref().get(frame)
        marks = [m for m in (state.get('net') or {}).get('marks') or [] if p and m['shot'] == p[2]]
        return min(marks, key=lambda m: abs(m['frame'] - frame)) if marks else None

    def _ball_speed(self, frame):
        """Compensated px per frame of the detected ball over its detections up to `frame` (median of up to four
        steps between detections at most two frames apart, same shot); 0 when none."""
        import numpy as np
        ref = self._ball_ref()
        here = ref.get(frame)
        if not here:
            return 0.0
        prior = [g for g in range(frame - 8, frame + 1) if g in ref and ref[g][2] == here[2]]
        steps = [float(np.hypot(ref[b][0] - ref[a][0], ref[b][1] - ref[a][1])) / (b - a)
                 for a, b in zip(prior, prior[1:]) if b - a <= 2]
        return float(np.median(steps[-4:])) if steps else 0.0

    def ball_sides(self, state, first, last):
        """[(frame, signed distance, teams the ball can be on, apparent team)] for every detection in frames
        first..last of a shot with a net mark (the nearest mark of that shot in time). teams: one team = measured
        on that team's side; both = at the net (within the margin) or lifted by its height; apparent: the team on
        whose side the ball's image point lies beyond the margin (None inside it)."""
        import contacts as K
        marks = (state.get('net') or {}).get('marks') or []
        ref = self._ball_ref()
        out = []
        for g in range(first, last + 1):
            p = ref.get(g)
            if not p:
                continue
            mine = [m for m in marks if m['shot'] == p[2]]
            if not mine:
                continue
            m = min(mine, key=lambda m: abs(m['frame'] - g))
            d, teams = K.side_of(p, m, m['height_px'])
            apparent = next((t for t, sign in m['sign'].items() if sign * d > m['margin']), None)
            out.append((g, round(d, 1), sorted(teams), apparent))
        return out

    def record_contact_view(self, inspection_id, interval):
        state = self._state('contact_ledger')
        state.setdefault('contact_views', {})[inspection_id] = [float(interval[0]), float(interval[1])]
        self.save(state)

    def record_touch_view(self, inspection_id, frame, frames, track_ids):
        state = self._state('contact_ledger')
        state.setdefault('touch_views', {})[inspection_id] = dict(frame=int(frame), frames=[int(f) for f in frames],
                                                                  track_ids=list(track_ids))
        self.save(state)

    def touch_candidates(self, video_path, seconds, ball_xy=None):
        """Who can touch the ball at the contact frame: (frame, ball, in_reach) where ball is the position used
        (dict how/xy) and in_reach is {track_id: reach result} for every person track with the ball in reach."""
        import people as P
        state = self._state('contact_ledger')
        video = self._video(video_path)
        f = self._frame_of(video, float(seconds))
        boxes = self._people()
        if ball_xy is not None:
            point = (float(ball_xy[0]), float(ball_xy[1]), 'given')
            ball = point
            used = dict(xy=[round(point[0], 1), round(point[1], 1)], how='given by you (ball_xy)')
        else:
            path = self._ball_path()
            ball = {g: path[g] for g in range(f - P.FRAME_SLACK, f + P.FRAME_SLACK + 1) if g in path}
            at = path.get(f)
            used = dict(xy=[round(at[0], 1), round(at[1], 1)], how=at[2]) if at else dict(xy=None, how='none')
        return f, used, P.in_reach(boxes, f, ball, self._fps(state)), ball

    def people_near(self, video_path, frame, ball, used):
        """People near the ball with no track at the contact (people.py): (near_absent, untracked) where
        near_absent = {track_id: prediction} for tracks absent at frame-1..frame+1 whose predicted reach holds the
        ball, and untracked = {"untracked:N": detection} for person detections with the ball in reach that no
        track box covers (cached per frame and ball point)."""
        import people as P
        state = self._state('contact_ledger')
        boxes = self._people()
        fps = self._fps(state)
        breaks = (((state.get('ball_track') or {}).get('pan')) or {}).get('breaks_frames') or []
        absent = P.near_absent(boxes, frame, ball, fps, breaks)
        xy = used.get('xy') if used else None
        if not xy:
            return absent, {}
        key = f'{frame}:{xy[0]:.0f},{xy[1]:.0f}'
        path = self._side_file('untracked.json')
        cache = json.loads(path.read_text()) if path.is_file() else {}
        if key not in cache:
            video = self._video(video_path)
            image = None
            try:
                import cv2
                cap = cv2.VideoCapture(video['decode_path'])
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, img = cap.read()
                cap.release()
                image = img if ok else None
            except Exception:   # no frame, no image check
                image = None
            found = P.untracked_people(image, boxes, frame, (float(xy[0]), float(xy[1]), 'point'), fps)
            cache[key] = found
            self.dir.mkdir(exist_ok=True)
            tmp = self._side_file('untracked.tmp')
            tmp.write_text(json.dumps(cache))
            tmp.replace(path)
        return absent, {f'{self.UNTRACKED}:{n + 1}': d for n, d in enumerate(cache[key])}

    def _frame_seconds(self, state):
        if state.get('frame_seconds'):
            return state['frame_seconds']
        elapsed = self._video(state['video_path'])['elapsed']
        return (elapsed[-1] - elapsed[0]) / max(1, len(elapsed) - 1) if len(elapsed) > 1 else 0.04

    def uncovered_candidates(self, state):
        """Candidates whose whole span is not yet inside workflow_contact_frames views."""
        tol = self._frame_seconds(state) / 2 + 1e-6   # consecutive pages are one frame apart
        spans = _union([(a - tol, b + tol) for a, b in (state.get('contact_views') or {}).values()])
        out = []
        for c in (state.get('ball_track') or {}).get('candidates', []):
            if not any(a <= c['start_seconds'] and c['end_seconds'] <= b for a, b in spans):
                out.append(c['candidate'])
        return out

    def _rule_exception(self, name, c, views, t, frame, rule):
        """A recorded exception to a rally rule, or a ValueError explaining the rule."""
        exc = c.get('rule_exception')
        if not isinstance(exc, dict):
            raise ValueError(f'{name}: {rule}. If the frames really show this, give rule_exception {{"evidence": what '
                             'the frames show that makes it legitimate, "inspection_id": a workflow_contact_frames '
                             'view covering it}; otherwise correct the ledger (a contact by the other team, a '
                             'block, or no contact)')
        span = views.get(exc.get('inspection_id'))
        if not span or not span[0] - frame / 2 <= t <= span[1] + frame / 2:
            raise ValueError(f'{name}: rule_exception.inspection_id must be a workflow_contact_frames view covering {t}s')
        if len(str(exc.get('evidence') or '').strip()) < 30:
            raise ValueError(f'{name}: rule_exception.evidence - what the frames show ({rule})')
        return dict(rule=rule, evidence=str(exc['evidence']).strip(), inspection_id=exc['inspection_id'])

    def _verify_touch(self, name, c, entry, state, video_path, frame):
        """Track link, reach and who-touched checks for a hit or block; adds the measurements to entry.
        Who can have touched it: every track with the ball in reach at the contact, every track ABSENT there whose
        predicted reach (from its boxes within people.NEAR_WINDOW_S) holds the ball, and every person detection
        with the ball in reach that no track covers (untracked:N). The credited player is either a track present
        at the contact, or - when the player's track is absent there - that absent track or "untracked", and then
        the identity rests on a magnified view of the contact (identity_view)."""
        import re
        import people as P
        players = state['players']
        pid, t = entry['player_id'], entry['seconds']
        tid = str(c.get('track_id') or '').strip()
        if not tid:
            raise ValueError(f'{name}: track_id - the person track (its label on workflow_contact_frames or '
                             f'workflow_touch_view) of the player meeting the ball at {t}s, or "{self.UNTRACKED}" '
                             '(or an untracked:N the touch view lists) when no track is on that player there')
        given = c.get('ball_xy')
        if given is not None and not (isinstance(given, list) and len(given) == 2):
            raise ValueError(f'{name}: ball_xy [x, y] in source pixels')
        f, used, reach, ball = self.touch_candidates(video_path, t, given)
        boxes = self._people()
        slack = range(f - P.FRAME_SLACK, f + P.FRAME_SLACK + 1)
        untracked_credit = tid == self.UNTRACKED or tid.startswith(self.UNTRACKED + ':')
        if not untracked_credit and not any(tid in boxes.get(g, {}) for g in boxes):
            raise ValueError(f'{name}: {tid!r} is not a person track of the workflow_player_tracks result')
        if given is not None:
            if self._ball_path().get(f, (0, 0, ''))[2] == 'detected':
                if len(str(c.get('ball_xy_reason') or '').strip()) < 20:
                    raise ValueError(f'{name}: the tracker detected the ball at this frame; ball_xy replaces it only '
                                     'with ball_xy_reason (e.g. the detection is on another object)')
                entry['ball_xy_reason'] = str(c['ball_xy_reason']).strip()
        elif used['how'] == 'none':
            raise ValueError(f'{name}: the ball has no detected or interpolated position near {t}s; give ball_xy, the '
                             'source-pixel point where the frames show the ball meeting the body')
        at = self._ball_path().get(f)
        detected = given is None and at is not None and at[2] == 'detected'
        if not detected and not re.search(self.BODY_PARTS, entry['seen'].lower()):
            raise ValueError(f'{name}: the ball position at {t}s is {used["how"]} (not a detection), so seen must '
                             'say where the ball meets the body (hands, forearms, head, ...) as the frames show it')
        absent, untracked = self.people_near(video_path, f, ball, used)
        own_links = [l for l in players[pid]['tracks']
                     if l['start_seconds'] - frame <= t <= l['end_seconds'] + frame]
        own_present = [l['track_id'] for l in own_links if P.present(boxes, l['track_id'], slack)]
        present = bool(not untracked_credit and P.present(boxes, tid, slack))
        if untracked_credit:
            if own_present:
                raise ValueError(f'{name}: {pid}\'s linked track {own_present[0]} is present at {t}s; credit the touch '
                                 'to that track (or correct the link in workflow_players) instead of '
                                 f'"{self.UNTRACKED}"')
            if tid != self.UNTRACKED and tid not in untracked:
                raise ValueError(f'{name}: {tid} is not an untracked person detected at this contact '
                                 f'({", ".join(untracked) or "none detected"}); use "{self.UNTRACKED}"')
        else:
            linked = self._linked(players, tid, t, frame)
            if pid not in linked:
                links = [f'{l["track_id"]} {l["start_seconds"]}-{l["end_seconds"]}s' for l in players[pid]['tracks']]
                raise ValueError(f'{name}: track {tid} at {t}s is not linked to {pid} (its links: {links or "none"}'
                                 + (f'; at that time {tid} is linked to {", ".join(linked)}' if linked else '') +
                                 '). Name the track that is on the player meeting the ball, or, if this track is '
                                 f'{pid} at that time, add the link in workflow_players (revision_reason) with a view'
                                 + (f'; if no track is on {pid} at the contact, give track_id "{self.UNTRACKED}"'
                                    if not own_present else ''))
            if present:
                own = P.reach(boxes, tid, f, ball, self._fps(state))
                if not own['in_reach']:
                    best = own['best'] or {}
                    raise ValueError(
                        f'{name}: the ball ({used["how"]} at {used["xy"]}) is not within reach of track {tid} at {t}s: '
                        f'{best.get("outside_by_sizes", "?")} of the player\'s own size outside the reach envelope '
                        f'{best.get("envelope")} (box {best.get("box")}, size {best.get("size_px")} px). Check the '
                        'contact frame and the track: the player meeting the ball is another track (or has no track '
                        'there), or the contact is at another frame'
                        + ('' if given is not None else ', or give ball_xy when the ball position is wrong'))
                entry['reach'] = dict(outside_by_sizes=own['best']['outside_by_sizes'], size_px=own['best']['size_px'])
            elif tid in absent:
                entry['reach'] = dict(predicted=absent[tid]['how'], spread_px=absent[tid]['spread_px'])
            else:
                raise ValueError(f'{name}: track {tid} has no mask within one frame of {t}s and its boxes within '
                                 f'{P.NEAR_WINDOW_S}s do not put the ball within its reach there. Name the track '
                                 f'present on the player, or "{self.UNTRACKED}" if no track is on them')
        candidates = set(reach) | set(absent) | set(untracked)
        others = sorted(k for k in candidates if k != tid)
        entry.update(track_id=tid, frame=f, ball=used, ball_estimated=not detected, track_at_contact=present,
                     in_reach={k: dict(players=self._linked(players, k, t, frame),
                                       outside_by_sizes=v['best']['outside_by_sizes']) for k, v in reach.items()},
                     near_without_track={k: dict(players=self._linked(players, k, t, frame), how=v['how'])
                                         for k, v in absent.items()},
                     untracked_people={k: v['box'] for k, v in untracked.items()})
        views = state.get('touch_views') or {}
        tv = views.get(c.get('touch_inspection_id'))
        needed = sorted(candidates | ({self.UNTRACKED} if untracked_credit else set()))
        if others or not present:
            def describe(k):
                if k in reach:
                    return f'{k} in reach ({"/".join(self._linked(players, k, t, frame)) or "unlinked"})'
                if k in absent:
                    return f'{k} absent at the contact, {absent[k]["how"]}'
                return f'{k} (a person no track covers, box {untracked[k]["box"]})'
            if not tv or f not in tv['frames'] or not set(needed) <= set(tv['track_ids']):
                listed = '; '.join(describe(k) for k in sorted(candidates)) or 'none with a track'
                raise ValueError(f'{name}: who can have touched the ball at {t}s: {listed}. Inspect them with '
                                 f'workflow_touch_view(seconds={t}' + (f', ball_xy={given}' if given else '') +
                                 ') (its columns include every one of them and the untracked reach region) and cite '
                                 'it as touch_inspection_id; then give others_not_touching for every one other than '
                                 'the player you credit')
            entry['touch_inspection_id'] = c['touch_inspection_id']
        if others:
            raw = c.get('others_not_touching') or {}
            if isinstance(raw, list):
                raw = {str(r.get('track_id')): r.get('evidence') for r in raw if isinstance(r, dict)}
            if not isinstance(raw, dict):
                raise ValueError(f'{name}: others_not_touching {{track_id: evidence}}')
            missing = [k for k in others if len(str(raw.get(k) or '').strip()) < 20]
            if missing:
                raise ValueError(f'{name}: others_not_touching - for each other person who can have touched the ball '
                                 f'({", ".join(missing)}), the frame evidence that the ball did NOT meet them: hands or '
                                 'arms away from the ball, the ball passing above, beside or behind them, its direction '
                                 'unchanged at them')
            if tid in raw:
                raise ValueError(f'{name}: others_not_touching lists the credited track {tid}')
            entry['others_not_touching'] = {k: str(raw[k]).strip() for k in others}
        if not present:
            # The identity cannot rest on a track at the contact: it rests on a magnified view of the contact.
            iv = c.get('identity_view') or {}
            if not isinstance(iv, dict):
                iv = {}
            view = iv.get('inspection_id')
            inspection = self._inspections().get(view) if view else None
            video = self._video(video_path)
            elapsed = video['elapsed']
            shown = {fr['frame_index'] for fr in (inspection or {}).get('frames', [])}
            if not inspection or not self._magnified(inspection, video) or not shown & set(slack):
                raise ValueError(f'{name}: {pid} has no person track at the contact ({tid}), so the identity rests on '
                                 'a view: identity_view {"inspection_id": a MAGNIFIED view showing the contact frame '
                                 f'(frame {f}, {elapsed[f]:.2f}s; e.g. the touch view or workflow_contact_frames), '
                                 '"features": the registered features you see on the player meeting the ball, '
                                 '"position": where that player is relative to named team-mates (registered ids)}')
            features = str(iv.get('features') or '').strip()
            position = str(iv.get('position') or '').strip()
            mates = [q for q, p in players.items() if p['team'] == players[pid]['team'] and q != pid]
            if len(features) < 15:
                raise ValueError(f'{name}: identity_view.features - which of {pid}\'s registered features '
                                 f'({players[pid]["description"][:120]}) you see on the player meeting the ball')
            if len(position) < 20 or not any(re.search(r'(?<![\w])' + re.escape(q) + r'(?![\w])', position)
                                             for q in mates):
                raise ValueError(f'{name}: identity_view.position - where the player meeting the ball is relative to '
                                 f'team-mates, naming at least one of them by registered id ({", ".join(mates)})')
            entry['identity_rests_on_view'] = dict(inspection_id=view, features=features, position=position)

    def set_contacts(self, video_path, contacts, dismissed=None, rallies=1, revision_reason=''):
        self._locked()
        state = self._state('contact_ledger')
        if not state.get('players') or not state.get('ball_track'):
            raise ValueError('Record workflow_players and workflow_ball_track first')
        if not state.get('net'):
            raise ValueError('Mark the net first (workflow_net): the ball\'s side of the net is checked at every hit')
        if state.get('contacts') is not None and len(str(revision_reason).strip()) < 10:
            raise ValueError('Contacts were already recorded; give revision_reason to record them again')
        if not isinstance(rallies, int) or isinstance(rallies, bool) or rallies < 1:
            raise ValueError('rallies: how many rallies the question covers (an integer, usually 1)')
        players = state['players']
        teams = {p['team'] for p in players.values()}
        views = state.get('contact_views') or {}
        video = self._video(video_path)
        frame = self._frame_seconds(state)
        cands = {c['candidate']: c for c in state['ball_track']['candidates']}
        saved, last = [], None
        for n, c in enumerate(contacts or []):
            name = f'contact {n + 1}'
            try:
                t = float(c.get('seconds'))
            except (TypeError, ValueError):
                raise ValueError(f'{name}: seconds - the frame where the ball meets the body, the floor or the net')
            if not 0 <= t <= video['duration_seconds'] + frame:
                raise ValueError(f'{name}: seconds inside the video')
            if last is not None and t < last - 1e-6:
                raise ValueError(f'{name}: contacts in time order')
            kind = c.get('kind')
            if kind not in self.CONTACT_KINDS:
                raise ValueError(f'{name}: kind one of {" | ".join(self.CONTACT_KINDS)}')
            iid = c.get('inspection_id')
            span = views.get(iid)
            if not span or not span[0] - frame / 2 <= t <= span[1] + frame / 2:
                raise ValueError(f'{name}: inspection_id must be a workflow_contact_frames view covering {t}s')
            seen = str(c.get('seen') or '').strip()
            if len(seen) < 20:
                raise ValueError(f'{name}: seen - what the frames show: the body part (or floor, net) meeting the ball '
                                 'and the ball\'s direction before and after')
            entry = dict(seconds=t, kind=kind, inspection_id=iid, seen=seen)
            pid = str(c.get('player_id') or '').strip()
            team = str(c.get('team') or '').strip()
            if pid and pid not in players:
                raise ValueError(f'{name}: player_id {pid!r} is not registered (workflow_players): '
                                 f'{", ".join(sorted(players))}')
            if team and team not in teams:
                raise ValueError(f'{name}: team {team!r} is not a registered team ({", ".join(sorted(teams))})')
            if pid:
                if team and team != players[pid]['team']:
                    raise ValueError(f'{name}: {pid} is registered in team {players[pid]["team"]}, not {team}')
                entry.update(player_id=pid, team=players[pid]['team'])
            elif team:
                entry['team'] = team
            if kind in self.TOUCH_KINDS:
                if not pid:
                    raise ValueError(f'{name}: a {kind} needs player_id, a registered player')
                if c.get('direction_changed') is not True:
                    raise ValueError(f'{name}: a {kind} changes the ball\'s direction or speed at that player in the '
                                     'frames (direction_changed: true). A jump, block attempt or swing the ball does '
                                     'not change direction at is not a touch (kind fake); a ball released from the '
                                     'player\'s own hands before striking it is a toss, not a hit')
                check = str(c.get('identity_check') or '').strip()
                if len(check) < 15:
                    raise ValueError(f'{name}: identity_check - which of {pid}\'s registered features ('
                                     f'{players[pid]["description"][:120]}) you see on the player touching the ball '
                                     'in a magnified view')
                vid = c.get('identity_inspection_id') or iid
                inspection = self._inspection(vid)
                if not self._magnified(inspection, video):
                    raise ValueError(f'{name}: identity_inspection_id must be a magnified view')
                if not any(abs(f['seconds'] - t) <= self.IDENTITY_SLACK for f in inspection['frames']):
                    raise ValueError(f'{name}: identity_inspection_id must show a frame within '
                                     f'{self.IDENTITY_SLACK}s of the contact')
                if any(s['kind'] in self.TOUCH_KINDS and s['player_id'] == pid and abs(s['seconds'] - t) < frame
                       for s in saved):
                    raise ValueError(f'{name}: the same touch by {pid} is recorded twice')
                entry.update(direction_changed=True, identity_check=check, identity_inspection_id=vid)
                in_cand = any(k['start_seconds'] - frame <= t <= k['end_seconds'] + frame for k in cands.values())
                note = str(c.get('measurement_note') or '').strip()
                if not in_cand:
                    if len(note) < 20:
                        raise ValueError(f'{name}: at {t}s the tracker followed the ball with no change of direction '
                                         'beyond its noise (no candidate there). If the frames really show a touch, '
                                         'give measurement_note: why the measurement misses it (e.g. a tracker '
                                         'detection on another object, a touch that barely deflects the ball)')
                    entry['measurement_note'] = note
                if kind == 'block':
                    self._verify_block(name, c, entry, state, video, views, frame, note)
                self._verify_touch(name, c, entry, state, video_path, frame)
            saved.append(entry)
            last = t
        # rally structure
        ends = [k for k, s in enumerate(saved) if s['kind'] in self.END_KINDS]
        if len(ends) >= rallies:
            after = saved[ends[rallies - 1] + 1:]
            if after:
                raise ValueError(f'{len(after)} contact(s) after the end of rally {rallies} at '
                                 f'{saved[ends[rallies - 1]]["seconds"]}s (the ball was dead): first '
                                 f'{after[0]["kind"]} at {after[0]["seconds"]}s. Nothing after the last covered '
                                 'rally\'s end is recorded; dismiss those candidates (the ball out of play), or, if the '
                                 'rally was not over, correct the end')
        rally, run_team, run_hits, last_touch, start = 1, None, 0, None, 0
        for k, s in enumerate(saved):
            name = f'contact {k + 1}'
            if s['kind'] in self.END_KINDS:
                if not any(x['kind'] in self.TOUCH_KINDS for x in saved[start:k]):
                    raise ValueError(f'{name}: rally {rally} ends at {s["seconds"]}s with no hit recorded in it; a '
                                     'rally starts with the serve. Record its hits, or remove a duplicate end')
                s['rally'] = rally
                rally, run_team, run_hits, last_touch, start = rally + 1, None, 0, None, k + 1
                continue
            s['rally'] = rally
            if s['kind'] == 'block':
                if run_team is None or s['team'] == run_team:
                    s['rule_exception'] = self._rule_exception(
                        name, contacts[k], views, s['seconds'], frame,
                        'a block answers the other team\'s attack at the net: it follows a hit by the other team')
                run_team, run_hits, last_touch = s['team'], 0, s
                continue
            if s['kind'] != 'hit':
                continue
            if s['team'] == run_team:
                run_hits += 1
                rules = []
                if run_hits > self.TEAM_HITS:
                    rules.append(f'team {s["team"]} would hit the ball {run_hits} times in a row (at most '
                                 f'{self.TEAM_HITS} before it crosses the net; a block is recorded as kind block)')
                if last_touch is not None and last_touch['kind'] == 'hit' and last_touch['player_id'] == s['player_id']:
                    rules.append(f'{s["player_id"]} would hit the ball twice in a row (no other touch between)')
                if rules:
                    s['rule_exception'] = self._rule_exception(name, contacts[k], views, s['seconds'], frame,
                                                               '; '.join(rules))
            else:
                run_team, run_hits = s['team'], 1
            last_touch = s
        self._side_checks(saved, contacts, views, frame, state)
        close = self._close_touches(saved, contacts, state, video, frame)
        dis = {}
        cover = sorted(k for k, c in cands.items()
                       if any(c['start_seconds'] - frame <= s['seconds'] <= c['end_seconds'] + frame for s in saved))
        for d in dismissed or []:
            k = d.get('candidate')
            if k not in cands:
                raise ValueError(f'dismissed: {k!r} is not a candidate from workflow_ball_track')
            if k in cover:
                raise ValueError(f'dismissed: {k} holds a recorded contact')
            span = views.get(d.get('inspection_id'))
            if not span or span[1] < cands[k]['start_seconds'] or span[0] > cands[k]['end_seconds']:
                raise ValueError(f'dismissed {k}: inspection_id must be a workflow_contact_frames view of it')
            if len(str(d.get('reason') or '').strip()) < 20:
                raise ValueError(f'dismissed {k}: reason - what the frames show instead of a contact (the ball in free '
                                 'flight, the tracker on something else, the ball out of play after the rally ended)')
            dis[k] = dict(reason=str(d['reason']).strip(), inspection_id=d['inspection_id'])
            turn = self._measured_turn(cands[k])
            if turn:
                dis[k]['unchanged_evidence'] = self._unchanged_evidence(k, d, turn, views, frame)
        state['contacts'], state['contacts_cover'], state['contacts_dismissed'] = saved, cover, dis
        state['rallies'] = rallies
        if revision_reason:
            state.setdefault('revisions', []).append(str(revision_reason).strip())
        self.save(state)
        touches = [s for s in saved if s['kind'] in self.TOUCH_KINDS]
        return dict(contacts=len(saved), hits=sum(s['kind'] == 'hit' for s in saved),
                    blocks=sum(s['kind'] == 'block' for s in saved), rallies=rallies, rally_ends=len(ends),
                    unsettled_candidates=[k for k in cands if k not in cover and k not in dis],
                    touch_sequence=[f'{s["seconds"]:.2f}s {s["kind"]} {s["team"]}:{s["player_id"]} ({s["track_id"]})'
                                    + (f' ball side: {s["ball_side"]["at_touch"]}' if s.get('ball_side') else '')
                                    + (' [identity from view]' if s.get('identity_rests_on_view') else '')
                                    + (' [block not measured: evidence from view]' if s['kind'] == 'block'
                                       and s.get('block_measured') is False else '')
                                    + (' [close to the previous touch: evidence given]' if s.get('close_touch') else '')
                                    + (' [rule exception]' if s.get('rule_exception') else '') for s in touches],
                    close_touches=close,
                    measured_turns_unsettled=[k for k in cands if self._measured_turn(cands[k]) and k not in cover
                                              and k not in dis],
                    side_unknown=[f'{s["seconds"]:.2f}s {s["kind"]} {s["team"]}: {s["ball_side"]["crossing"]}'
                                  for s in touches if s.get('ball_side') and
                                  s['ball_side']['crossing'].startswith('unknown')],
                    ends=[f'{saved[k]["seconds"]:.2f}s {saved[k]["kind"]}' for k in ends])

    BLOCK_SPAN = 1.0   # seconds: a block's before/after evidence frames lie within this of the block

    def _verify_block(self, name, c, entry, state, video, views, frame, note):
        """A block shows the ball's direction or speed changing at the blocker: frames before and after it are cited,
        and where the measured path (detections, pan compensated) has no change beyond its noise around the block
        while detections exist on both sides, a measurement_note must say why."""
        import contacts as K
        t = entry['seconds']
        ev = c.get('direction_frames') or {}
        try:
            a, b = float(ev.get('before_seconds')), float(ev.get('after_seconds'))
        except (TypeError, ValueError, AttributeError):
            raise ValueError(f'{name}: a block needs direction_frames {{"before_seconds", "after_seconds", '
                             '"inspection_id"}: a frame showing the ball flying toward the blocker and one showing it '
                             'leaving the blocker in a new direction or at a new speed (a block attempt the ball '
                             'passes unchanged is not a touch: kind fake)')
        if not a < t < b or b - a > 2 * self.BLOCK_SPAN:
            raise ValueError(f'{name}: direction_frames: before_seconds < {t} < after_seconds, each within '
                             f'{self.BLOCK_SPAN}s of the block')
        span = views.get(ev.get('inspection_id') or c.get('inspection_id'))
        if not span or not (span[0] - frame / 2 <= a and b <= span[1] + frame / 2):
            raise ValueError(f'{name}: direction_frames.inspection_id must be a workflow_contact_frames view showing '
                             f'both {a}s and {b}s')
        entry['direction_frames'] = dict(before_seconds=a, after_seconds=b,
                                         inspection_id=ev.get('inspection_id') or c.get('inspection_id'))
        ref = self._ball_ref()
        sigma = ((state.get('ball_track') or {}).get('noise') or {}).get('sigma_px')
        f = self._frame_of(video, t)
        if not ref or not sigma:
            entry['measured_turn'] = 'not measured (no compensated detections stored)'
            turn = dict(tested=False)
        else:
            turn = K.turn_at(ref, f, float(sigma))
            entry['measured_turn'] = turn
        entry['block_measured'] = bool(turn['tested'])
        if not turn['tested']:
            entry['block_evidence'] = self._block_evidence(name, c, video, t, f, frame)
        elif not turn['changed']:
            if len(note) < 20:
                raise ValueError(f'{name}: the measured ball path (detections on both sides, camera pan compensated) '
                                 f'shows no change of direction or speed beyond its noise around {t}s (statistic '
                                 f'{turn["over_bound"]} x the noise bound): the ball passed the blocker\'s hands '
                                 'unchanged, which is a block attempt (kind fake), not a touch. If the frames really '
                                 'show the ball meeting the hands, give measurement_note: why the measurement misses it '
                                 '(e.g. detections missing exactly at the touch, a detection on another object)')
            entry['measurement_note'] = note

    @staticmethod
    def _measured_turn(cand):
        """The candidate's measured change of the ball's velocity: its strongest junction when that exceeds the
        noise bound (contacts.analyse); a direction candidate without junction data counts over its whole span.
        None when the candidate holds no measured turn."""
        j = cand.get('strongest_junction')
        if j and cand.get('measured_turn'):
            return dict(frames=j['frames'], seconds=j['seconds'], over_bound=j.get('over_bound'))
        if 'direction' in (cand.get('kinds') or []) and not j:
            return dict(frames=[cand['start_frame'], cand['end_frame']],
                        seconds=[cand['start_seconds'], cand['end_seconds']], over_bound=cand.get('over_bound'))
        return None

    def _unchanged_evidence(self, k, d, turn, views, frame):
        """A dismissed candidate holding a measured turn: a contact-frames view covering that junction and what the
        frames show there instead of a player's touch."""
        a, b = turn['seconds']
        ev = d.get('unchanged_evidence')
        ask = (f'dismissed {k}: the tracker MEASURED a change of the ball\'s velocity in it (junction frames '
               f'{turn["frames"][0]}-{turn["frames"][1]}, {a:.2f}-{b:.2f}s, {turn.get("over_bound")} x the noise '
               'bound), which is what a touch looks like. Record the contact there, or, if the frames show no one '
               'touching the ball, give unchanged_evidence {"inspection_id": a workflow_contact_frames view covering '
               f'{a:.2f}-{b:.2f}s, "seen": what the frames show at that junction instead of a player\'s touch (e.g. '
               'the ball meeting the floor or the net after the rally ended, a scene cut, the tracker jumping to '
               'another object), and that the ball passes there without meeting anyone}')
        if not isinstance(ev, dict):
            raise ValueError(ask)
        ids = ev.get('inspection_id')
        ids = [ids] if isinstance(ids, str) else list(ids or [])
        tol = frame / 2 + 1e-6    # consecutive pages are one frame apart
        spans = _union([(views[i][0] - tol, views[i][1] + tol) for i in ids if i in views])
        if not any(lo <= a and b <= hi for lo, hi in spans):
            raise ValueError(ask + f' - unchanged_evidence.inspection_id must be a workflow_contact_frames view (or a '
                             f'list of consecutive pages) showing {a:.2f}-{b:.2f}s')
        seen = str(ev.get('seen') or '').strip()
        if len(seen) < 30:
            raise ValueError(ask + ' - unchanged_evidence.seen is missing or too short')
        return dict(inspection_id=ids, seen=seen, junction=turn)

    SPEED_SIGMAS = 3.0   # the ball's speed is taken this many noise standard deviations above its measured value

    def _touch_box(self, s, state):
        """The credited body's box at a touch, in that frame's pixels: its track's box at the contact frame (or the
        nearest within one frame), the predicted box of an absent track, an untracked person's box, or - for a
        player credited as "untracked" - the ball point itself. None when nothing places the body."""
        import people as P
        f, tid = s['frame'], s.get('track_id')
        boxes = self._people()
        for g in (f, f - 1, f + 1):
            b = boxes.get(g, {}).get(tid)
            if b:
                return [float(v) for v in b]
        if tid in (s.get('untracked_people') or {}):
            return [float(v) for v in s['untracked_people'][tid]]
        if tid and tid != self.UNTRACKED:
            breaks = (((state.get('ball_track') or {}).get('pan')) or {}).get('breaks_frames') or []
            pred = P.predicted_box(boxes, tid, f, self._fps(state), breaks)
            if pred:
                return [float(v) for v in pred[0]]
        xy = (s.get('ball') or {}).get('xy')
        return [float(xy[0]), float(xy[1]), float(xy[0]), float(xy[1])] if xy else None

    def _to_shot(self, frame, box):
        """(box mapped into its shot's coordinates (axis-aligned bound of the mapped corners), shot first frame);
        identity and shot None when no frame maps are stored."""
        m = self._frame_ref().get(frame)
        if not m:
            return box, None
        xs, ys = [], []
        for x, y in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])):
            xs.append(m[0] * x + m[1] * y + m[2])
            ys.append(m[3] * x + m[4] * y + m[5])
        return [min(xs), min(ys), max(xs), max(ys)], m[6]

    def _speed_bound(self, f1, f2, shot, sigma):
        """The ball's speed (shot coordinates, px per frame) to use between touches at frames f1 < f2: the fastest of
        the median step speeds just before f1, between f1 and f2 and just after f2 (each within contacts.SIDE_SPAN
        frames; a step joins detections at most 2 frames apart in one shot), else the median step speed of the whole
        clip; plus SPEED_SIGMAS x the noise of one step (sqrt(2) x the position noise sigma). (value, source)."""
        import numpy as np
        import contacts as K
        ref = self._ball_ref()
        frames = sorted(g for g in ref if shot is None or ref[g][2] == shot)

        def steps(lo, hi):
            got = [g for g in frames if lo <= g <= hi]
            return [float(np.hypot(ref[b][0] - ref[a][0], ref[b][1] - ref[a][1])) / (b - a)
                    for a, b in zip(got, got[1:]) if b - a <= 2 and ref[a][2] == ref[b][2]]
        groups = [steps(f1 - K.SIDE_SPAN, f1), steps(f1, f2), steps(f2, f2 + K.SIDE_SPAN)]
        medians = [float(np.median(g)) for g in groups if g]
        margin = self.SPEED_SIGMAS * math.sqrt(2) * float(sigma or 0.0)
        if medians:
            return max(medians) + margin, 'measured around the touches'
        every = sorted(ref)
        clip = [float(np.hypot(ref[b][0] - ref[a][0], ref[b][1] - ref[a][1])) / (b - a)
                for a, b in zip(every, every[1:]) if b - a <= 2 and ref[a][2] == ref[b][2]]
        if clip:
            return float(np.median(clip)) + margin, 'median of the clip (no detections around the touches)'
        return None, 'unknown (no ball detections)'

    def _close_touches(self, saved, contacts, state, video, frame):
        """Successive touches by different players closer in time than the ball can fly between their bodies: the
        later one needs touch_inspection_id (a touch view whose rows include both contact frames and whose columns
        both players) and both_touches_evidence naming both. Returns the measured pairs."""
        import re
        import numpy as np
        import people as P
        sigma = ((state.get('ball_track') or {}).get('noise') or {}).get('sigma_px')
        ref = self._ball_ref()
        views = state.get('touch_views') or {}
        players = state['players']
        out, prev = [], None
        for k, s in enumerate(saved):
            if s['kind'] == 'fake':
                continue
            if s['kind'] not in self.TOUCH_KINDS:
                prev = None    # the ball met something else (net, floor, a toss) or the rally ended
                continue
            if prev is None or prev[1]['player_id'] == s['player_id']:
                prev = (k, s)
                continue
            j, a = prev
            prev = (k, s)
            f1, f2 = a['frame'], s['frame']
            b1, b2 = self._touch_box(a, state), self._touch_box(s, state)
            row = dict(first=f'{a["seconds"]:.2f}s {a["player_id"]}', second=f'{s["seconds"]:.2f}s {s["player_id"]}')
            if b1 is None or b2 is None:
                out.append(dict(row, check='unknown (no body position for one of the touches)'))
                continue
            (m1, shot1), (m2, shot2) = self._to_shot(f1, b1), self._to_shot(f2, b2)
            if shot1 != shot2:
                out.append(dict(row, check='unknown (a scene cut between the touches)'))
                continue
            dx = max(m1[0] - m2[2], 0.0, m2[0] - m1[2])
            dy = max(m1[1] - m2[3], 0.0, m2[1] - m1[3])
            distance, how = float(np.hypot(dx, dy)), 'gap between the two bodies\' boxes'
            if a['ball'].get('how') == 'detected' and s['ball'].get('how') == 'detected' and f1 in ref and f2 in ref:
                ball_gap = float(np.hypot(ref[f2][0] - ref[f1][0], ref[f2][1] - ref[f1][1]))
                if ball_gap > distance:
                    distance, how = ball_gap, 'between the two detected ball points'
            speed, source = self._speed_bound(f1, f2, shot1, sigma)
            if not speed:
                out.append(dict(row, check='unknown (' + source + ')'))
                continue
            needed = distance / speed                      # frames the ball needs at least
            available = (f2 - f1) + 2 * P.FRAME_SLACK      # each touch frame may be one frame off
            row.update(distance_px=round(distance, 1), distance_from=how, speed_px_per_frame=round(speed, 2),
                       speed_from=source, frames_needed=round(needed, 2), frames_available=available)
            if available >= needed:
                out.append(dict(row, check='plausible'))
                continue
            c = contacts[k]
            name = f'contact {k + 1}'
            fps = 1.0 / max(frame, 1e-6)
            problem = (f'{name}: {s["player_id"]}\'s {s["kind"]} at {s["seconds"]:.2f}s follows {a["player_id"]}\'s '
                       f'{a["kind"]} at {a["seconds"]:.2f}s by {f2 - f1} frame(s) ({(f2 - f1) / fps:.2f}s), but the ball '
                       f'needs at least {needed:.1f} frames ({needed / fps:.2f}s) to fly the {distance:.0f} px {how} at '
                       f'its measured speed of at most {speed:.1f} px/frame ({source}), even with each touch one frame '
                       'off. Two different players touching it this close together is unlikely: usually one of them '
                       'only jumped or reached (kind fake), or both entries are one touch. ')
            tv = views.get(c.get('touch_inspection_id'))
            ids = [x['track_id'] for x in (a, s)]
            need_cols = [t if not (t == self.UNTRACKED or str(t).startswith(self.UNTRACKED + ':')) else self.UNTRACKED
                         for t in ids]
            if not tv or not {f1, f2} <= set(tv['frames']) or not set(need_cols) <= set(tv['track_ids']):
                raise ValueError(problem + 'If the frames really show both touches, give on this contact '
                                 f'touch_inspection_id: workflow_touch_view(seconds={s["seconds"]}, '
                                 f'start_seconds={a["seconds"]}, track_ids={sorted(set(need_cols) - {self.UNTRACKED})}) '
                                 '(its rows include both contact frames, its columns both players) and '
                                 'both_touches_evidence: how the ball\'s direction changes at each of the two players, '
                                 'naming both')
            text = str(c.get('both_touches_evidence') or '').strip()
            named = all(re.search(r'(?<![\w])' + re.escape(x['player_id']) + r'(?![\w])', text) for x in (a, s))
            if len(text) < 40 or not named:
                raise ValueError(problem + 'both_touches_evidence: how the ball\'s direction changes at each of the '
                                 f'two players, naming both ({a["player_id"]}, {s["player_id"]})')
            s['close_touch'] = dict(row, touch_inspection_id=c['touch_inspection_id'], evidence=text)
            out.append(dict(row, check='closer than the flight time; evidence given'))
        return out

    def _block_evidence(self, name, c, video, t, f, frame):
        """A block where the ball path is not measured around it (too few detections on a side) rests on a magnified
        view of the block frame and the frames either side: what shows the ball meeting the blocker's hands, and
        the ball's direction on a frame of that view before and on one after the block."""
        import re
        n = len(video['elapsed'])
        around = set(range(max(0, f - 1), min(n - 1, f + 1) + 1))
        ev = c.get('block_evidence')
        ask = (f'{name}: the ball path around this block at {t}s is NOT measured (the tracker has fewer than '
               'three detections on one side of it), so nothing measured shows the ball changing direction at the '
               'blocker - and raised hands the ball passes unchanged are a block attempt (kind fake), not a touch. '
               'If the frames show the ball meeting the hands, give block_evidence {"inspection_id": a MAGNIFIED '
               'view (workflow_contact_frames or workflow_touch_view) showing frames '
               f'{min(around)}..{max(around)} ({video["elapsed"][min(around)]:.2f}-{video["elapsed"][max(around)]:.2f}s), '
               '"contact": where the ball meets the blocker\'s hands or arms in those frames, "ball_before": '
               '{"seconds": a frame of that view before the block, "direction": where the ball is going there}, '
               '"ball_after": {"seconds": a frame of that view after it, "direction": where it is going there}}')
        if not isinstance(ev, dict):
            raise ValueError(ask)
        inspection = self._inspections().get(ev.get('inspection_id')) if ev.get('inspection_id') else None
        if (not inspection or inspection['tool'] not in ('workflow_contact_frames', 'workflow_touch_view')
                or not self._magnified(inspection, video)):
            raise ValueError(ask + ' - block_evidence.inspection_id is not such a view')
        shown = {fr['frame_index']: fr['seconds'] for fr in inspection['frames']}
        if not around <= set(shown):
            raise ValueError(f'{name}: block_evidence.inspection_id must show frames {min(around)}..{max(around)} (the '
                             f'block frame and one either side); it shows {", ".join(map(str, sorted(shown)[:12]))}')
        contact = str(ev.get('contact') or '').strip()
        if len(contact) < 20 or not re.search(self.BODY_PARTS, contact.lower()):
            raise ValueError(f'{name}: block_evidence.contact - where the ball meets the blocker\'s hands or arms in '
                             'those frames (name the body part)')
        out = dict(inspection_id=ev['inspection_id'], contact=contact)
        for key, later in (('ball_before', False), ('ball_after', True)):
            side = ev.get(key)
            try:
                when = float(side.get('seconds'))
            except (TypeError, ValueError, AttributeError):
                raise ValueError(f'{name}: block_evidence.{key} {{"seconds", "direction"}}: a frame of the cited view '
                                 + ('after' if later else 'before') + ' the block and the ball\'s direction there')
            if not any(abs(sec - when) <= frame / 2 for sec in shown.values()):
                raise ValueError(f'{name}: block_evidence.{key}.seconds ({when}) is not a frame of the cited view')
            if (when <= t + frame / 2) if later else (when >= t - frame / 2):
                raise ValueError(f'{name}: block_evidence.{key}.seconds must be ' + ('after' if later else 'before')
                                 + f' the block ({t}s)')
            direction = str(side.get('direction') or '').strip()
            if len(direction) < 15:
                raise ValueError(f'{name}: block_evidence.{key}.direction - where the ball is going on that frame')
            out[key] = dict(seconds=when, direction=direction)
        if out['ball_before']['direction'].lower() == out['ball_after']['direction'].lower():
            raise ValueError(f'{name}: block_evidence: ball_before and ball_after describe the same direction - a ball '
                             'whose direction does not change at the hands was not blocked')
        return out

    def _side_checks(self, saved, contacts, views, frame, state):
        """Ball side of the net at every hit (see the module note): a hit by a team while the ball is measured on the
        other team's side, or a team's hit after the ball was measured on the other side and then followed without
        a gap up to the hit without ever appearing on the hitter's side, needs rule_exception. Unknown (no mark, no
        detections, a gap where the ball could cross unseen) never blocks; it is reported."""
        import contacts as K
        video = self._video(state['video_path'])
        net = state.get('net') or {}
        prev = None
        for k, s in enumerate(saved):
            if s['kind'] in self.END_KINDS:
                prev = None   # a new rally starts with its serve
                continue
            if s['kind'] not in self.TOUCH_KINDS:
                continue
            X = s['team']
            f = self._frame_of(video, s['seconds'])
            if not net.get('marks'):
                s['ball_side'] = dict(at_touch='unknown (net not marked: ' + net.get('not_visible', '') [:80] + ')',
                                      crossing='unknown (net not marked)')
                prev = s
                continue
            near = self.ball_sides(state, f - 1, f + 1)
            definite_other = [g for g, d, teams, app in near if teams and X not in teams]
            if not near:
                at = 'unknown (no detection at the touch)'
            elif definite_other:
                at = 'other team\'s side'
            elif any(teams == [X] for g, d, teams, app in near):
                at = 'own side'
            else:
                at = 'at the net or lifted by its height (either side)'
            rules = []
            if definite_other and s['kind'] == 'hit':
                rules.append(f'team {X} hits the ball at {s["seconds"]:.2f}s while it is measured on the other '
                             f'team\'s side of the net (detection at frame {definite_other[0]})')
            crossing = 'not needed (first touch of the rally)' if prev is None else 'not needed (same side)'
            if prev is not None and s['kind'] == 'hit':
                fp = self._frame_of(video, prev['seconds'])
                # between the two touches, leaving out each touch's own frames (the ball is at the player there)
                rows = self.ball_sides(state, fp + 2, f - 2)
                start_other = prev['team'] != X and prev['kind'] == 'hit'
                last_other = None
                state_ = 'other' if start_other else 'own'
                for g, d, teams, app in rows:
                    if teams and X not in teams:
                        state_, last_other = 'other', g
                    elif app == X:
                        state_ = 'own'
                if state_ == 'own':
                    crossing = ('measured (the ball appears on the hitter\'s side after the other team\'s touch)'
                                if start_other or last_other is not None else 'not needed (same side)')
                elif last_other is None:
                    crossing = ('unknown (no detection on either side between the other team\'s touch and this hit)'
                                if not rows else 'unknown (detections only at the net or lifted by height)')
                else:
                    after = [g for g, *_ in rows if g >= last_other]
                    gaps = [b - a for a, b in zip(after, after[1:])] + [f - after[-1]]
                    # could the ball have reached the net line from its last measured point in the frames left, at
                    # the speed measured just before (compensated px per frame)?
                    m = self._net_mark(state, last_other)
                    d_last = next(d for g, d, *_ in rows if g == last_other)
                    speed = self._ball_speed(last_other)
                    reachable = speed * (f - last_other) >= abs(d_last) - (m['margin'] if m else 0.0)
                    if max(gaps) >= K.GAP_FRAMES + 1:
                        crossing = (f'unknown (last measured on the other side at frame {last_other}; undetected '
                                    'after that, it may have crossed unseen)')
                    elif reachable:
                        crossing = (f'unknown (last measured on the other side at frame {last_other}, close enough to '
                                    'the net to cross before the hit at its measured speed)')
                    else:
                        crossing = 'refuted'
                        rules.append(f'before team {X}\'s hit at {s["seconds"]:.2f}s the ball was measured on the other '
                                     f'team\'s side (frame {last_other}) and followed up to the hit without ever '
                                     'appearing on the hitter\'s side: it never came over the net')
            s['ball_side'] = dict(at_touch=at, crossing=crossing)
            if rules:
                exc = self._rule_exception(f'contact {k + 1}', contacts[k], views, s['seconds'], frame,
                                           '; '.join(rules))
                if s.get('rule_exception'):
                    s['rule_exception']['rule'] += '; ' + exc['rule']
                else:
                    s['rule_exception'] = exc
            prev = s

    def contact_answer(self, state, operation, labels, value, derivation):
        import re
        contacts = state['contacts']
        players = state['players']
        teams = sorted({p['team'] for p in players.values()})
        blocks = [c for c in contacts if c['kind'] == 'block']

        def counted(args):
            chosen = [a for a in args if a in self.BLOCK_LABELS]
            if len(chosen) > 1:
                raise ValueError('labels: include_blocks OR exclude_blocks, not both')
            if blocks and not chosen:
                raise ValueError(f'{len(blocks)} block(s) are recorded: say whether the question\'s counting unit '
                                 'counts a block touch as a hit - labels ["include_blocks"] or ["exclude_blocks"]')
            kinds = ('hit', 'block') if chosen == ['include_blocks'] else ('hit',)
            return [c for c in contacts if c['kind'] in kinds]

        def computed(op, args):
            if op == 'hits':
                return len(counted(args))
            if op in ('team_touchers', 'team_non_touchers'):
                team = [a for a in args if a not in self.BLOCK_LABELS]
                if not team or team[0] not in teams:
                    raise ValueError(f'{op}: labels [team], one of {teams}')
                touchers = {c['player_id'] for c in contacts if c['kind'] in self.TOUCH_KINDS and c['team'] == team[0]}
                if op == 'team_touchers':
                    return len(touchers)
                return sum(p['team'] == team[0] for p in players.values()) - len(touchers)
            if op == 'contact_sequence':
                return ', '.join(c['team'] for c in counted(args))
            raise ValueError('contact_ledger operation: hits (labels ["include_blocks"] or ["exclude_blocks"] when '
                             'blocks are recorded) | team_touchers (labels [team]) | team_non_touchers (labels [team]) | '
                             'contact_sequence (block labels as for hits) | option (labels [one of those, its '
                             'labels...], value: the option letter; derivation quoting the computed value)')
        if operation == 'option':
            if not labels or not str(value or '').strip():
                raise ValueError('option: labels [operation, its labels...] and value, the letter of the option that '
                                 'states the computed value')
            result = str(computed(labels[0], labels[1:]))
            pattern = r'(?<![\w.])' + re.escape(result) + r'(?![\w]|\.\d)'
            if not re.search(pattern, str(derivation)):
                raise ValueError(f'derivation: quote the computed value ("{result}") and say which option states it')
            return str(value).strip()
        return computed(operation, labels or [])

    def occurrences(self, video_path, rows, replace=False):
        state = self._state('distinct_entities')
        current = {} if replace else {r['id']: r for r in state.get('occurrences', [])}
        for k, row in enumerate(rows or []):
            rid = str(row.get('id') or '').strip()
            if not rid or len(str(row.get('description', '')).strip()) < 5:
                raise ValueError(f'rows[{k}]: id and description (appearance) are required')
            inspection = self._inspection(row.get('inspection_id'))
            t = float(row['seconds'])
            if not any(abs(f['seconds'] - t) <= 0.5 for f in inspection['frames']):
                raise ValueError(f'{rid}: inspection {row["inspection_id"]} shows no frame within 0.5s of {t}s')
            current[rid] = dict(id=rid, seconds=t, description=row['description'], inspection_id=row['inspection_id'])
        state['occurrences'] = sorted(current.values(), key=lambda r: r['seconds'])
        state.pop('groups', None)
        self.save(state)
        return dict(occurrences=len(state['occurrences']), next='workflow_groups')

    def groups(self, video_path, groups):
        state = self._state('distinct_entities')
        ids = [r['id'] for r in state.get('occurrences', [])]
        if not ids:
            raise ValueError('Record workflow_occurrences first')
        if not isinstance(groups, dict) or not groups:
            raise ValueError('groups: {"name": {"members": [occurrence ids], "features": "..."}}')
        seen = []
        for name, group in groups.items():
            if len(str(group.get('features', '')).strip()) < 5:
                raise ValueError(f'{name}: features that distinguish this entity')
            seen += list(group.get('members', []))
        if sorted(seen) != sorted(ids):
            extra = sorted(set(seen) - set(ids)); missing = sorted(set(ids) - set(seen))
            dup = sorted({x for x in seen if seen.count(x) > 1})
            raise ValueError(f'Every occurrence must be in exactly one group (missing {missing}, unknown {extra}, repeated {dup})')
        state['groups'] = groups
        self.save(state)
        return dict(groups=len(groups), steps=self.steps(state))

    # -- answer ----------------------------------------------------------------------------
    def answer(self, video_path, operation, labels=None, value=None, derivation=''):
        state = self._state()
        missing = self.missing(state)
        if missing:
            return dict(answer=None, missing_steps=missing,
                        note='Complete these steps; the answer is computed only after all are recorded.')
        if self.phase() == 'label':
            if operation != 'labels':
                raise ValueError('This is the labelling pass: finish with workflow_answer operation "labels"')
            state['labelled'] = True
            self.save(state)
            included = [v for v in state.get('verdicts', {}).values() if v['decision'] == 'include']
            tallies = {}
            for v in included:
                tallies[v.get('label') or '(none)'] = tallies.get(v.get('label') or '(none)', 0) + 1
            return dict(answer='LABELLED', final_line='ANSWER: LABELLED', included=len(included), tallies=tallies,
                        note='Labels recorded and locked. End your reply with exactly this final line.')
        if operation == 'labels':
            raise ValueError('operation "labels" is only for the labelling pass')
        family = state['family']
        if family == 'quick_events':
            verdicts = state['verdicts']
            included = [v for v in verdicts.values() if v['decision'] == 'include']
            values = state['reference']['labels']
            if operation == 'count':
                result = len(included)
            elif operation == 'sum':
                total = sum(values[v['label']] for v in included)
                result = int(total) if float(total).is_integer() else total
            elif operation in ('count_labels', 'percent'):
                chosen = set(labels or [])
                if not chosen or not chosen <= set(values):
                    raise ValueError(f'labels: a non-empty subset of {sorted(values)}')
                hits = sum(v['label'] in chosen for v in included)
                if operation == 'count_labels':
                    result = hits
                else:
                    if not included:
                        raise ValueError('No included events; a percentage is undefined')
                    result = _round_half_up(100 * hits / len(included))
            else:
                raise ValueError('operation for quick_events: count | sum | count_labels | percent')
        elif family == 'subject_at_end':
            if operation == 'rank':
                result = len(state['end_state']['ahead']) + 1
            elif operation == 'free':
                result = _free(value, derivation)
            else:
                raise ValueError('operation for subject_at_end: rank | free')
        elif family == 'bounce_ledger':
            result = self.bounce_answer(state, operation, labels, value, derivation)
        elif family == 'tilt_ledger':
            result = self.tilt_answer(state, operation, labels, value, derivation)
        elif family == 'contact_ledger':
            result = self.contact_answer(state, operation, labels, value, derivation)
        elif family == 'distinct_entities':
            if operation != 'groups':
                raise ValueError('operation for distinct_entities: groups')
            result = len(state['groups'])
        else:
            if operation != 'free':
                raise ValueError('operation for other: free (with value and derivation)')
            result = _free(value, derivation)
        state['answer'] = dict(value=str(result), operation=operation, labels=labels or [], derivation=derivation)
        self.save(state)
        return dict(answer=str(result), final_line=f'ANSWER: {result}',
                    note='End your reply with exactly this final line.')


FACINGS = ('toward camera', 'away from camera')
BALL_AFTER = ('back toward the opponent', 'into the net', 'out', 'not reached', 'not visible')
BALL_BEFORE = ('arriving from another player', 'tossed or held by the actor', 'not visible')
PHASES = ('label', 'answer')


def own_side(image_side, facing):
    """The actor's own left/right from an image side: facing the camera mirrors it."""
    side = image_side.split('-')[1]
    if facing == 'toward camera':
        side = {'left': 'right', 'right': 'left'}[side]
    return 'own-' + side


def _free(value, derivation):
    if value is None or not str(value).strip():
        raise ValueError('value is required')
    if len(str(derivation).strip()) < 20:
        raise ValueError('derivation: how the value follows from what you inspected')
    return str(value).strip()


def _union(intervals):
    out = []
    for a, b in sorted((float(a), float(b)) for a, b in intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
