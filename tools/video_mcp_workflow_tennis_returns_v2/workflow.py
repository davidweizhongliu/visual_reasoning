"""Required workflow per question family; the answer is computed from recorded per-event verdicts.

tennis_returns_v2 (tennis_returns_v1 plus) tightens the return ledger's point structure with measured gates in
workflow_shot_owners (rally_checks.py, from the ball track): a shot labelled a serve needs serve evidence (no live
shot within the clip's dead-ball interval before it unless a scene cut intervenes, a toss measured or shown in
frames, the server's feet at or behind the baseline); a point may start "in progress" only when no earlier play is
in the footage since the last cut; every return needs the ball to go back toward the opponent after the contact
(the ball track decides; frames only where the track is too sparse, or mid-rally when the opponent's next shot is a
measured hit); and one player's two shots closer than twice the clip's shortest measured flight are refused unless
the ball track shows the ball going to the opponent and back. In workflow_strokes a label against a stable pose
measurement is refused unless the measurement shows it posed someone other than the hitter, and a stable
measurement must have been taken at the contact frame the label cites (workflow_stroke_side contact_seconds).

tennis_returns_v1 (tennis_bounce_v1 plus) adds the return_ledger family: counts and ratios of one player's
returns in a rally game, built from the rally's shot list instead of motion events. After the court and the
rallies (each point's shots in order, serve first), workflow_players names the players (appearance, hitting
hand from a clear example), workflow_shot_owners gives every listed shot to the player at the court end it was
hit from (measured from the hitter's position; consecutive shots of a live point must come from opposite ends
unless a rule exception is shown in frames; a shot the tracker did not measure is kept only with key frames of
the stroke and the ball leaving the racket), and workflow_strokes labels each counted return forehand/backhand
from which side of the hitter's own body the stroke is on, checked against a pose measurement
(workflow_stroke_side: image side of the stroke, which way the player faces, mirrored to the player's own side).
A motion that is not a listed shot can never become a return. The answer (returns, returns with a label, their
percentage) is computed from the ledger.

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

return_ledger     counts or ratios of one player's returns (or shots) in a rally game
  1 overview; 2 court; 3 rallies (each point's shots in order, serve first); 4 players (names, appearance,
  hitting hand); 5 shot owners (each shot's court end and player, alternation enforced); 6 stroke measures
  and 7 strokes (when a label is asked: forehand/backhand per counted return, checked against the pose
  measurement) -> returns, returns_with, ratio, option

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
    'bounce_ledger': 'where the ball lands in a rally of a court game: the court zone of a given bounce of a point '
                     '(e.g. the fourth-to-last), or the zone where it lands most often',
    'return_ledger': 'counts or ratios of one player\'s returns or shots in a rally game of a court sport (how many '
                     'returns, how many forehand or backhand returns, what share are forehands): built from each '
                     'point\'s shot sequence, not from motion events',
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
        allowed = (family,) if isinstance(family, str) else tuple(family or ())
        if allowed and state['family'] not in allowed:
            raise ValueError(f'This step belongs to the {" or ".join(allowed)} workflow; this question was started as '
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
                     duration=video['duration_seconds'], restarts=previous.get('restarts', 0) + bool(previous))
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
        'return_ledger': ('A player\'s returns are his shots in the rally, so they are read from each point\'s shot '
                          'sequence, not from motion: a racket waved between strokes, a bounce at a player\'s feet '
                          'or a tracker blip on a body is not a shot. List each point\'s shots in order (serve '
                          'first, or the first shot seen when the footage joins a point in progress); the tool gives '
                          'each shot to the player at the court end it was hit from and checks that shots alternate '
                          'between the ends. One contact is one shot. A new point starts with a serve only after the '
                          'ball has been dead; a serve needs evidence (a toss, the server at the baseline). A '
                          'player\'s returns are his shots that answer the opponent\'s previous shot (not serves) '
                          'and send the ball back toward the opponent, which the ball track measures. A forehand or '
                          'backhand is decided by which side of the hitter\'s OWN body the stroke is on: a player '
                          'beyond the net faces the camera, so his own right is image-left. workflow_stroke_side '
                          'measures image side and facing from a pose model; a stable measurement decides the label. '
                          'The answer is computed from the ledger.'),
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
        elif family == 'return_ledger':
            points = [r['point'] for r in state.get('rallies', [])]
            owned = state.get('owners', {})
            unowned = [p for p in points if str(p) not in owned]
            players = state.get('players') or {}
            steps += [
                dict(step='court', done=bool(state.get('court')) and bool(state.get('court_view')),
                     do='workflow_court: the four outer court corners on a clear frame; check the drawn lines fit'),
                dict(step='rallies', done=bool(points),
                     do='workflow_rallies: every point the question needs, each shot\'s contact time in order (the '
                        'serve first) and how the point ended'),
                dict(step='players', done=bool(players),
                     do='workflow_players: each player\'s name, appearance and hitting hand (from a clear stroke), '
                        'and whose strokes need a forehand/backhand label'),
                dict(step='shot_owners', done=bool(points) and not unowned,
                     do='workflow_shot_owners: for every point, which player is at the far and near end; each shot '
                        'is given to the player at the end it was hit from (measured), alternating; serves need '
                        'serve evidence and returns a measured ball direction back toward the opponent'
                        + (f' (points without owners: {unowned})' if points and unowned else '')),
            ]
            if players.get('stroke_labels_for'):
                need = self.label_targets(state)
                measured = state.get('stroke_measures', {})
                unmeasured = [s for s in need if s not in measured]
                unlabelled = [s for s in need if s not in state.get('strokes', {})]
                steps += [
                    dict(step='stroke_measures', done=bool(owned) and not unowned and not unmeasured,
                         do='workflow_stroke_side for every counted return of ' + ', '.join(players['stroke_labels_for'])
                            + ' (a pose measurement of the stroke side and facing; an unavailable measurement is '
                              'recorded and does not block)' + (f' (not yet: {", ".join(unmeasured)[:300]})' if unmeasured else '')),
                    dict(step='strokes', done=bool(owned) and not unowned and not unlabelled,
                         do='workflow_shot_frames then workflow_strokes: forehand/backhand for every counted return '
                            'of ' + ', '.join(players['stroke_labels_for'])
                            + (f' (not yet: {", ".join(unlabelled)[:300]})' if unlabelled else '')),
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
        state = self._state(COURT_FAMILIES)
        inspection = self._inspection(inspection_id)
        if not any(abs(f['seconds'] - float(seconds)) <= 0.1 for f in inspection['frames']):
            raise ValueError('inspection_id must show the frame at seconds')
        if state.get('bounces') or state.get('owners'):
            raise ValueError('Bounces or shot owners were already recorded; call workflow_start again to change the '
                             'court')
        state['court'] = dict(corners=[[float(v) for v in c] for c in corners], seconds=float(seconds),
                              homography=C.fit(corners).tolist(), inspection_id=inspection_id, fit_px=None)
        state.pop('court_view', None)
        self.save(state)
        return state['court']

    def record_court_view(self, inspection_id, fit_px=None):
        state = self._state(COURT_FAMILIES)
        state['court_view'] = inspection_id
        state['court']['fit_px'] = fit_px
        self.save(state)

    def set_rallies(self, video_path, rallies, revision_reason=''):
        self._locked()
        state = self._state(COURT_FAMILIES)
        duration = self._video(video_path)['duration_seconds']
        if (state.get('bounces') or state.get('owners')) and len(str(revision_reason).strip()) < 10:
            raise ValueError('Bounces or shot owners were already recorded; give revision_reason to change the '
                             'rallies')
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
            # Shot owners (and the stroke records built on them) stay only for points whose shots are unchanged.
            kept = {str(r['point']) for r in saved
                    if state.get('owners', {}).get(str(r['point']), {}).get('shot_seconds') == r['shots']}
            state['owners'] = {p: v for p, v in state.get('owners', {}).items() if p in kept}
            for key in ('strokes', 'stroke_measures'):
                state[key] = {s: v for s, v in state.get(key, {}).items() if s.split('S')[0][1:] in kept}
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

    # -- return ledger -----------------------------------------------------------------------
    def set_players(self, video_path, players, stroke_labels_for=None, revision_reason=''):
        """The players by name: appearance and hitting hand (from a clear stroke), and whose returns need a
        forehand/backhand label."""
        self._locked()
        state = self._state('return_ledger')
        if state.get('strokes') and len(str(revision_reason).strip()) < 10:
            raise ValueError('Strokes were already labelled; give revision_reason to change the players')
        if not isinstance(players, dict) or len(players) < 2:
            raise ValueError('players: {"<name>": {"appearance", "hand": "right" | "left" | "unknown", '
                             '"hand_evidence": {"inspection_id", "seconds", "note"}}, ...} - every player, at least two')
        labelled = list(stroke_labels_for or [])
        unknown = [n for n in labelled if n not in players]
        if unknown:
            raise ValueError(f'stroke_labels_for: names from players ({unknown} unknown)')
        saved = {}
        for name, p in players.items():
            name = str(name).strip()
            if not name or len(name) > 40 or len(str(p.get('appearance') or '').strip()) < 5:
                raise ValueError(f'{name!r}: a short name and appearance (clothing colours, as seen magnified)')
            hand = p.get('hand')
            if hand not in HANDS:
                raise ValueError(f'{name}: hand one of {list(HANDS)}')
            entry = dict(appearance=str(p['appearance']).strip(), hand=hand)
            if name in labelled and hand == 'unknown':
                raise ValueError(f'{name}: his strokes are labelled, so his hitting hand is needed - judge it from a '
                                 'clear stroke (the hand holding the racket at contact) and cite it in hand_evidence')
            if hand != 'unknown':
                ev = p.get('hand_evidence') or {}
                inspection = self._inspection(ev.get('inspection_id'))
                try:
                    seconds = float(ev.get('seconds'))
                except (TypeError, ValueError):
                    seconds = None
                if seconds is None or not any(abs(f['seconds'] - seconds) <= 0.1 for f in inspection['frames']) \
                        or len(str(ev.get('note') or '').strip()) < 20:
                    raise ValueError(f'{name}: hand_evidence {{"inspection_id", "seconds" (a frame of that view where '
                                     'the racket hand is clear), "note" (what shows which hand holds the racket)}}')
                entry['hand_evidence'] = dict(inspection_id=ev['inspection_id'], seconds=seconds,
                                              note=str(ev['note']).strip())
            saved[name] = entry
        state['players'] = dict(players=saved, stroke_labels_for=labelled)
        if revision_reason:
            state.setdefault('revisions', []).append(str(revision_reason).strip())
        self.save(state)
        return dict(recorded=True, steps=self.steps(state))

    def shot(self, state, shot_id):
        """(rally, shot number 1.., contact seconds) of a shot id P<point>S<n>."""
        for r in state.get('rallies', []):
            for n, t in enumerate(r['shots']):
                if shot_id == f'P{r["point"]}S{n + 1}':
                    return r, n + 1, t
        raise ValueError(f'{shot_id!r}: not a shot of workflow_rallies (ids P<point>S<n>, the serve is S1). Only the '
                         'rally\'s listed shots can be shots; add a missed one to workflow_rallies first.')

    def shot_window(self, video_path, shot_id, center_seconds=None):
        """KEY_FRAMES consecutive native frames centred on a shot's contact (or center_seconds near it)."""
        state = self._state('return_ledger')
        _, _, t = self.shot(state, shot_id)
        center = t if center_seconds is None else float(center_seconds)
        if abs(center - t) > KEY_SLACK:
            raise ValueError(f'{shot_id}: center_seconds within {KEY_SLACK}s of its contact time {t}s')
        elapsed = self._video(video_path)['elapsed']
        index = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - center))
        lo = max(0, min(index - KEY_FRAMES // 2, len(elapsed) - KEY_FRAMES))
        hi = min(len(elapsed) - 1, lo + KEY_FRAMES - 1)
        return dict(start_seconds=elapsed[lo], end_seconds=elapsed[hi], name=shot_id)

    def record_shot_view(self, inspection_id, shot_id):
        state = self._state('return_ledger')
        state.setdefault('shot_views', {})[inspection_id] = shot_id
        self.save(state)

    def _shot_view(self, state, inspection_id, shot_id, *seconds):
        """Whether inspection_id is a workflow_shot_frames view of shot_id showing each of seconds with KEY_HALF
        native frames either side."""
        if state.get('shot_views', {}).get(inspection_id) != shot_id:
            return False
        inspection = self._inspections().get(inspection_id)
        if not inspection:
            return False
        shown = {f['frame_index']: f['seconds'] for f in inspection['frames']}
        for t in seconds:
            if t is None or not shown:
                return False
            nearest = min(shown, key=lambda i: abs(shown[i] - t))
            if abs(shown[nearest] - t) > 0.02:
                return False
            if not all(i in shown for i in range(max(0, nearest - KEY_HALF), nearest + 1)):
                return False
        return True

    def set_shot_owners(self, video_path, points, measured, revision_reason='', evidence=None):
        """points: [{point, far_player, near_player, inspection_id, rule_exceptions, end_overrides, added_shots,
        start, serve_evidence, ball_reads}].
        measured: {point: [per shot: {end: far|near, hit_id, contact_seconds, ...} or None]} from the ball tracker
        and the court mapping (server). Each shot's end is the measured one (or an override shown in frames);
        consecutive shots alternate ends unless a rule exception is shown; a shot with no measured hit is kept
        only with key frames of the stroke and the ball leaving the racket.
        evidence (tennis_returns_v2, from the server's ball track; None skips these measured gates): {timing,
        direction(seconds, end), there_and_back(t1, t2, end), hits {hit_id: hit}, cuts}. With it, a serve needs
        serve evidence (dead ball before it, toss, server at the baseline), a return needs the ball sent back
        toward the opponent, and one player's two shots closer than the clip allows are refused."""
        self._locked()
        state = self._state('return_ledger')
        players = (state.get('players') or {}).get('players')
        if not players:
            raise ValueError('Record workflow_players first')
        rallies = {r['point']: r for r in state.get('rallies', [])}
        if not rallies:
            raise ValueError('Record workflow_rallies first')
        if not isinstance(points, list) or not points:
            raise ValueError('points: [{point, far_player, near_player, inspection_id, ...}] for the points of '
                             'workflow_rallies')
        owners = state.setdefault('owners', {})
        results = {}
        problems = []   # measured-gate refusals (tennis_returns_v2), reported together
        for p in points:
            point = int(p.get('point'))
            rally = rallies.get(point)
            if rally is None:
                raise ValueError(f'point {point} is not in workflow_rallies')
            if str(point) in owners and len(str(revision_reason).strip()) < 10:
                raise ValueError(f'point {point} already has shot owners; give revision_reason to record them again')
            far, near = p.get('far_player'), p.get('near_player')
            if far not in players or near not in players or far == near:
                raise ValueError(f'point {point}: far_player and near_player - two different names from '
                                 f'workflow_players {sorted(players)} (who is at the far end and who at the near end '
                                 'during this point; players change ends between games)')
            self._inspection(p.get('inspection_id'))
            shots = rally['shots']
            n = len(shots)
            meas = list((measured or {}).get(point) or (measured or {}).get(str(point)) or [None] * n)
            meas += [None] * (n - len(meas))
            ids = [f'P{point}S{k + 1}' for k in range(n)]

            def shown(item, k, what, *times):
                iid = item.get('inspection_id')
                if not any(self._shot_view(state, iid, ids[j], *times) for j in k):
                    raise ValueError(f'point {point}: {what} - cite inspection_id, a workflow_shot_frames view of '
                                     f'{" or ".join(ids[j] for j in k)} showing the frames you name')
                return iid

            exceptions = {}
            for e in p.get('rule_exceptions') or []:
                k = int(e.get('after_shot'))
                kind, reason = e.get('kind'), str(e.get('reason') or '').strip()
                if not 1 <= k < n or kind not in RULE_EXCEPTIONS or len(reason) < 20:
                    raise ValueError(f'point {point}: rule_exceptions [{{"after_shot": n (1..{n - 1}), "kind": one of '
                                     f'{list(RULE_EXCEPTIONS)}, "reason", "inspection_id"}}] - shot n+1 is played from '
                                     'the SAME end as shot n only in such a case')
                iid = shown(e, (k - 1, k), f'rule exception after shot {k}')
                exceptions[k] = dict(kind=kind, reason=reason, inspection_id=iid)
            overrides = {}
            for o in p.get('end_overrides') or []:
                k = int(o.get('shot'))
                reason = str(o.get('reason') or '').strip()
                if not 1 <= k <= n or o.get('end') not in ('far', 'near') or len(reason) < 20:
                    raise ValueError(f'point {point}: end_overrides [{{"shot": n, "end": "far" | "near", "reason", '
                                     '"inspection_id"}] - only when the frames show the measurement put the shot at the '
                                     'wrong end (e.g. the tracker took the other player)')
                iid = shown(o, (k - 1,), f'end override for shot {k}')
                overrides[k] = dict(end=o['end'], reason=reason, inspection_id=iid)
            added = {}
            for a in p.get('added_shots') or []:
                k = int(a.get('shot'))
                try:
                    stroke, leaving = float(a.get('stroke_seconds')), float(a.get('ball_leaving_seconds'))
                except (TypeError, ValueError):
                    stroke = leaving = None
                note = str(a.get('note') or '').strip()
                if not 1 <= k <= n or stroke is None or not stroke < leaving or len(note) < 20:
                    raise ValueError(f'point {point}: added_shots [{{"shot": n, "inspection_id", "stroke_seconds" (a '
                                     'frame where the racket meets the ball), "ball_leaving_seconds" (a later frame with '
                                     'the ball leaving the racket), "note"}]')
                iid = shown(a, (k - 1,), f'added shot {k} (stroke and ball leaving the racket)', stroke, leaving)
                added[k] = dict(inspection_id=iid, stroke_seconds=stroke, ball_leaving_seconds=leaving, note=note)
            ends, sources = [], []
            for k in range(1, n + 1):
                m = meas[k - 1]
                if k in overrides:
                    ends.append(overrides[k]['end']); sources.append('override')
                elif m and m.get('end') in ('far', 'near'):
                    ends.append(m['end']); sources.append('measured')
                elif k in added:
                    ends.append(None); sources.append('added')
                else:
                    raise ValueError(
                        f'{ids[k - 1]} ({shots[k - 1]}s): no ball hit was measured there' +
                        (f' ({m["why_not"]})' if m and m.get('why_not') else '') +
                        '. A motion is a shot only when the ball comes off a racket: if the frames show a stroke '
                        'meeting the ball, give added_shots for it (a workflow_shot_frames view with the stroke and '
                        'the ball leaving the racket); otherwise remove it from workflow_rallies (revision_reason).')
            # Ends not measured follow from the alternation (or a rule exception) with a neighbour.
            for _ in range(n):
                for k in range(n - 1):
                    same = (k + 1) in exceptions
                    if ends[k] and not ends[k + 1]:
                        ends[k + 1] = ends[k] if same else OTHER_END[ends[k]]
                    elif ends[k + 1] and not ends[k]:
                        ends[k] = ends[k + 1] if same else OTHER_END[ends[k + 1]]
            if not all(ends):
                raise ValueError(f'point {point}: no shot has a measured end; give end_overrides for one shot')
            for k in range(1, n):
                same = ends[k - 1] == ends[k]
                if same and k not in exceptions:
                    raise ValueError(
                        f'point {point}: {ids[k - 1]} ({shots[k - 1]}s, {sources[k - 1]}) and {ids[k]} ({shots[k]}s, '
                        f'{sources[k]}) are both from the {ends[k]} end. In a live point the shots alternate between '
                        'the ends, so one of them is not a shot (a bounce, a racket waved, a tracker blip on a '
                        'player), a shot between them is missing, or a measured end is wrong. Check both in '
                        'workflow_shot_frames and fix workflow_rallies (revision_reason), give end_overrides from the '
                        'frames, or a rule_exception (e.g. a second serve after a fault) shown in frames.')
                if not same and k in exceptions:
                    raise ValueError(f'point {point}: the rule exception after shot {k} says shot {k + 1} comes from the '
                                     f'same end, but they are from {ends[k - 1]} and {ends[k]}')
            start = str(p.get('start') or 'serve')
            if start not in POINT_STARTS:
                raise ValueError(f'point {point}: start one of {list(POINT_STARTS)} ("serve": S1 is this point\'s '
                                 'serve; "in progress": the footage joins the point after its serve, e.g. after a '
                                 'scene cut or at the start of the clip)')
            serve = [start == 'serve']
            for k in range(1, n):
                second = exceptions.get(k, {}).get('kind') == 'second serve'
                if second and not serve[k - 1]:
                    raise ValueError(f'point {point}: a second serve follows a serve; shot {k} is not one')
                serve.append(second)
            serve_checks, return_checks = {}, {}
            if evidence is not None:
                reads = self._numbered(p.get('ball_reads'), point, 'ball_reads', n)
                serve_items = self._numbered(p.get('serve_evidence'), point, 'serve_evidence', n)
                if start == 'in progress':
                    problems += self._in_progress_gate(state, evidence, point, shots[0])
                for k in range(n):
                    if serve[k]:
                        check, problem = self._serve_gate(state, evidence, ids[k], shots[k], ends[k], meas[k],
                                                          serve_items.get(k + 1), k + 1 in overrides)
                        serve_checks[k] = check
                        if problem:
                            problems.append(problem)
            rows = []
            for k in range(n):
                player = far if ends[k] == 'far' else near
                answers = k > 0 and not serve[k] and rows[k - 1]['player'] != player
                first_in_progress = k == 0 and start == 'in progress'
                is_return = answers
                if evidence is not None and (answers or first_in_progress):
                    following = k + 1 < n and ends[k + 1] != ends[k] and sources[k + 1] == 'measured'
                    check, problem = self._return_gate(state, evidence, ids[k], shots[k], ends[k], player,
                                                       reads.get(k + 1), following, first_in_progress,
                                                       (meas[k] or {}).get('static_hit'))
                    return_checks[k] = check
                    if problem:
                        problems.append(problem)
                    if first_in_progress:
                        is_return = check.get('incoming_seen', False) and check.get('confirmed', False)
                m = meas[k] or {}
                rows.append(dict(shot=ids[k], seconds=shots[k], end=ends[k], end_source=sources[k], player=player,
                                 serve=serve[k], answers_opponent=answers, is_return=is_return,
                                 **({'measured': {x: m[x] for x in ('hit_id', 'contact_seconds', 'end', 'box') if x in m}}
                                    if m.get('hit_id') else {}),
                                 **({'override': overrides[k + 1]} if k + 1 in overrides else {}),
                                 **({'added': added[k + 1]} if k + 1 in added else {}),
                                 **({'serve_check': serve_checks[k]} if k in serve_checks else {}),
                                 **({'return_check': return_checks[k]} if k in return_checks else {})))
            results[str(point)] = dict(far_player=far, near_player=near, inspection_id=p['inspection_id'],
                                       shot_seconds=shots, rule_exceptions=exceptions, shots=rows, start=start)
        if evidence is not None:
            merged = dict(owners, **results)
            problems += self._duplicate_contacts(evidence, merged)
        if problems:
            raise ValueError('Not recorded (measured checks):\n- ' + '\n- '.join(problems))
        for point, record in results.items():
            old = {r['shot']: r for r in owners.get(point, {}).get('shots', [])}
            new = {r['shot']: r for r in record['shots']}
            for key in ('strokes', 'stroke_measures'):  # a changed owner invalidates its stroke records
                state[key] = {s: v for s, v in state.get(key, {}).items()
                              if not (s in old and (s not in new or new[s]['player'] != old[s]['player']))}
            owners[point] = record
        if revision_reason:
            state.setdefault('revisions', []).append(str(revision_reason).strip())
        self.save(state)
        summary = {}
        for record in owners.values():
            for r in record['shots']:
                s = summary.setdefault(r['player'], dict(shots=0, serves=0, returns=0))
                s['shots'] += 1; s['serves'] += r['serve']; s['returns'] += r['is_return']
        def checked(r):
            c = r.get('return_check') or {}
            return f' ({c["source"]})' if c.get('source') else ''
        return dict(points={p: [f"{r['shot']} {r['seconds']}s {r['end']} {r['player']}"
                                + (' serve' if r['serve'] else ' return' + checked(r) if r['is_return'] else '')
                                for r in v['shots']] for p, v in results.items()},
                    per_player=summary, steps=self.steps(state))

    # -- measured gates for the shot list (tennis_returns_v2) ---------------------------------------
    @staticmethod
    def _numbered(items, point, field, n):
        """{shot number: item} from a list of {"shot": n, ...}."""
        out = {}
        for item in items or []:
            try:
                k = int(item.get('shot'))
            except (TypeError, ValueError, AttributeError):
                k = 0
            if not 1 <= k <= n:
                raise ValueError(f'point {point}: {field} items need "shot": n (1..{n})')
            out[k] = item
        return out

    def _frames_shown(self, state, inspection_ids, shot_id):
        """Seconds of every frame in the cited workflow_shot_frames views of shot_id."""
        ids = inspection_ids if isinstance(inspection_ids, list) else [inspection_ids]
        shown = []
        for iid in ids:
            if state.get('shot_views', {}).get(iid) != shot_id:
                continue
            shown += [f['seconds'] for f in (self._inspections().get(iid) or {}).get('frames', [])]
        return shown

    @staticmethod
    def _on_frame(shown, t):
        return t is not None and any(abs(s - t) <= 0.02 for s in shown)

    def _previous_shot(self, state, seconds):
        """The latest listed shot (any point) before seconds: (shot id, seconds) or None."""
        best = None
        for r in state.get('rallies', []):
            for j, t in enumerate(r['shots']):
                if t < seconds - 1e-6 and (best is None or t > best[1]):
                    best = (f'P{r["point"]}S{j + 1}', t)
        return best

    def _in_progress_gate(self, state, evidence, point, first):
        """A point may start "in progress" only when no other point's shot lies between the last scene cut (or
        the start of the clip) and its first shot: otherwise the footage shows how the ball came into play."""
        cut = max([c for c in evidence.get('cuts', []) if c <= first], default=0.0)
        earlier = [(f'P{r["point"]}S{j + 1}', t) for r in state.get('rallies', []) if r['point'] != point
                   for j, t in enumerate(r['shots']) if cut < t < first]
        if earlier:
            sid, t = max(earlier, key=lambda x: x[1])
            return [f'point {point} starts "in progress", but {sid} ({t}s) lies between the last scene cut (or the '
                    f'start of the clip, {cut}s) and its first shot ({first}s): the footage shows the play before '
                    'it. If the ball stayed live, this is the same point (merge them in workflow_rallies); if the '
                    'ball went dead, this point starts with a serve.']
        return []

    def _serve_gate(self, state, evidence, sid, seconds, end, measured, item, overridden):
        """Serve evidence for a shot labelled a serve: dead ball before it, a toss, the server at the baseline.
        Returns (check record, problem text or None)."""
        timing = evidence['timing']
        dead = float(timing['dead_ball_seconds'])
        cuts = evidence.get('cuts', [])
        hit = (evidence.get('hits') or {}).get((measured or {}).get('hit_id')) or {}
        item = item or {}
        check, missing = dict(dead_ball_needed_seconds=dead), []
        # 1. Dead ball: no listed shot (any point) and no ball at the opponent shortly before, unless a cut intervenes.
        prev = self._previous_shot(state, seconds)
        cut_between = prev is not None and any(prev[1] < c <= seconds for c in cuts)
        if prev:
            check['previous_shot'] = dict(shot=prev[0], seconds=prev[1], gap_seconds=round(seconds - prev[1], 3),
                                          scene_cut_between=cut_between)
        if prev and not cut_between and seconds - prev[1] < dead:
            missing.append(f'the previous listed shot {prev[0]} ({prev[1]}s) is only {seconds - prev[1]:.2f}s '
                           f'earlier with no scene cut between, so the ball was live: a serve comes after the ball '
                           f'has been dead for at least {dead}s ({DEAD_BALL_TEXT}, typical interval '
                           f'{timing["typical_interval_seconds"]}s)')
        incoming = hit.get('incoming') or {}
        if incoming.get('from_opponent') and incoming.get('latest_seconds') is not None \
                and seconds - incoming['latest_seconds'] < dead:
            check['ball_at_opponent_seconds'] = incoming['latest_seconds']
            missing.append(f'the ball tracker saw the ball at the opponent {seconds - incoming["latest_seconds"]:.2f}s '
                           'before this contact (an incoming ball, i.e. live play)')
        # 2. Toss: measured, or a frame of a workflow_shot_frames view of this shot with the ball tossed.
        toss = ((hit.get('start_of_play') or {}).get('toss') or {})
        if toss.get('detected'):
            check['toss'] = dict(source='measured', **{k: toss[k] for k in ('points', 'above_head') if k in toss})
        else:
            shown = self._frames_shown(state, item.get('inspection_ids') or item.get('inspection_id'), sid)
            try:
                tossed = float(item.get('toss_seconds'))
            except (TypeError, ValueError):
                tossed = None
            note = str(item.get('note') or '').strip()
            if tossed is not None and tossed < seconds and self._on_frame(shown, tossed) and len(note) >= 20:
                check['toss'] = dict(source='frames', toss_seconds=tossed, note=note)
            else:
                missing.append('no toss was measured (ball_hits start_of_play.toss: '
                               f'{toss or "no measured hit"}); give serve_evidence {{"shot", "inspection_ids": '
                               f'workflow_shot_frames views of {sid}, "toss_seconds": a frame of them, before the '
                               'contact, where the ball is released above the server\'s head, "note"}')
        # 3. Position: the server's feet at or behind his baseline.
        homography = (state.get('court') or {}).get('homography')
        fit_px = (state.get('court') or {}).get('fit_px')
        box = (measured or {}).get('box')
        feet = None
        if box and not overridden:
            feet = dict(source='measured hitter box', xy=[(box[0] + box[2]) / 2, box[3]], box_height=box[3] - box[1])
        elif item.get('server_feet_xy') is not None:
            shown = self._frames_shown(state, item.get('inspection_ids') or item.get('inspection_id'), sid)
            try:
                xy = [float(v) for v in item['server_feet_xy']]
                at = float(item.get('feet_seconds'))
            except (TypeError, ValueError):
                xy, at = None, None
            if xy and len(xy) == 2 and self._on_frame(shown, at):
                feet = dict(source='frames', xy=xy, seconds=at, box_height=0.0)
        if homography is None:
            missing.append('no court is recorded (workflow_court), so the server\'s position cannot be measured')
        elif feet is None:
            missing.append('the server\'s position is not measured (no measured hitter box' +
                           (', or its end was overridden' if overridden else '') + '): give serve_evidence '
                           '"server_feet_xy" (source pixels, between the server\'s feet) and "feet_seconds" (a frame '
                           f'of the cited workflow_shot_frames views of {sid})')
        else:
            import rally_checks
            pos = rally_checks.feet_position(homography, feet['xy'], end, fit_px, feet['box_height'])
            check['position'] = dict(pos, source=feet['source'])
            if pos['metres_in_front_of_baseline'] > pos['tolerance_metres']:
                missing.append(f'the server\'s feet are measured {pos["metres_in_front_of_baseline"]} m inside the '
                               f'{end} baseline (measurement tolerance {pos["tolerance_metres"]} m); a serve is struck '
                               'from behind the baseline')
        check['accepted'] = not missing
        if missing:
            return check, (f'{sid} ({seconds}s) is labelled a serve without serve evidence: ' + '; '.join(missing) +
                           '. Otherwise it is a rally shot: if play was live, it belongs to the previous point '
                           '(merge the points in workflow_rallies with revision_reason; if one contact is listed '
                           'twice, remove one), or the point started before the footage ("start": "in progress").')
        return check, None

    def _reads_check(self, state, sid, seconds, end, item, need_incoming, threshold):
        """A stroke and the ball's direction read from workflow_shot_frames views when the tracker could not
        measure them. Returns (check record, problem text or None)."""
        import rally_checks
        item = item or {}
        shown = self._frames_shown(state, item.get('inspection_ids') or item.get('inspection_id'), sid)
        try:
            back, contact = float(item.get('swing_back_seconds')), float(item.get('contact_seconds'))
        except (TypeError, ValueError):
            back = contact = None
        note = str(item.get('note') or '').strip()
        usage = (f'ball_reads {{"shot", "inspection_ids": workflow_shot_frames views of {sid}, "swing_back_seconds" '
                 '(a frame with the racket drawn back), "contact_seconds" (the frame where the racket meets the ball), '
                 '"ball_after": [[seconds, x, y], ...] (the ball in at least two later frames, source pixels; '
                 'workflow_shot_frames gives to_source), ' + ('"ball_before": [[seconds, x, y], ...] (the ball in at '
                 'least two frames before the contact), ' if need_incoming else '') + '"note"}')
        if back is None or not (back < contact) or abs(contact - seconds) > KEY_SLACK \
                or not self._on_frame(shown, back) or not self._on_frame(shown, contact) or len(note) < 20:
            return dict(source='frames', accepted=False), usage

        def travel(points, after):
            try:
                pts = sorted((float(t), float(x), float(y)) for t, x, y in points or [])
            except (TypeError, ValueError):
                return None
            pts = [q for q in pts if (q[0] > contact if after else q[0] < contact) and self._on_frame(shown, q[0])]
            if len(pts) < 2:
                return None
            return round(rally_checks.toward_sign(end) * (pts[-1][2] - pts[0][2]), 1)
        after = travel(item.get('ball_after'), True)
        before = travel(item.get('ball_before'), False)
        check = dict(source='frames', swing_back_seconds=back, contact_seconds=contact, travel_after_px=after,
                     travel_before_px=before, threshold_px=threshold, note=note)
        if after is None:
            return dict(check, accepted=False), usage
        if after < threshold:
            return dict(check, accepted=False), (f'the ball positions you read after the contact move {after} px '
                                                 f'toward the opponent; a return sends it at least {threshold} px '
                                                 'toward the opponent\'s side')
        check['incoming_seen'] = before is not None and before <= -threshold
        if need_incoming and not check['incoming_seen']:
            return dict(check, accepted=True, counted=False), None
        return dict(check, accepted=True), None

    def _return_gate(self, state, evidence, sid, seconds, end, player, item, following, first_in_progress,
                     static_hit=None):
        """A return must send the ball back toward the opponent: the ball track around the contact decides; the
        frames decide only where the track is too sparse (or, mid-rally, when the opponent's next shot is a
        measured hit). A shot whose only measured hit is static (the ball did not move at "contact": the tracker on
        a player standing still, no stroke) is dismissed unless the track shows the ball going back, or mid-rally
        as above. Returns (check record, problem text or None)."""
        neighbours = sorted(t for r in state.get('rallies', []) for t in r['shots'])
        previous = max([t for t in neighbours if t < seconds - 1e-6], default=None)
        following_t = min([t for t in neighbours if t > seconds + 1e-6], default=None)
        d = evidence['direction'](seconds, end, previous, following_t)
        check = dict(measured=d)
        if d['status'] == 'returned':
            check.update(confirmed=True, source='ball track',
                         incoming_seen=d['before'].get('direction') == 'toward hitter')
            return check, None
        if static_hit:
            check['static_hit'] = static_hit
        if item is not None and ((d['status'] == 'unmeasured' and not static_hit) or following):
            reads, problem = self._reads_check(state, sid, seconds, end, item, first_in_progress, d['threshold_px'])
            check['frames'] = reads
            if problem is None:
                check.update(confirmed=reads.get('counted', True), source='frames',
                             incoming_seen=bool(reads.get('incoming_seen')) or d['before'].get('direction') == 'toward hitter')
                return check, None
            what = problem
        elif static_hit:
            what = (f'the only ball hit measured here ({static_hit["hit_id"]}) is static - the ball did not move at '
                    f'"contact" (largest step {static_hit.get("max_step_px")} px), the tracker on a player who is not '
                    'striking it - and the ball track does not show the ball going back toward the opponent' +
                    (' - the opponent\'s next shot is a measured hit, so if the frames show this stroke, give '
                     'ball_reads for it' if following else ''))
        elif d['status'] == 'unmeasured':
            what = ('the ball track is too sparse around it to measure the ball\'s direction; show the stroke and the '
                    'ball leaving toward the opponent with ' + self._reads_check(state, sid, seconds, end, {}, first_in_progress,
                                                                       d['threshold_px'])[1])
        else:
            what = ('the ball track does not show the ball going back toward the opponent - ' +
                    ('it was already travelling toward the opponent before this time (it left a racket earlier)'
                     if d['status'] == 'no direction change' else
                     f'after it the ball moves {d["after"].get("travel_px")} px toward the opponent '
                     f'({d["after"]["samples"]} detections; {d["threshold_px"]} px needed)') +
                    (' - the opponent\'s next shot is a measured hit, so if the frames show this stroke, give '
                     'ball_reads for it' if following else ''))
        check['confirmed'] = False
        return check, (f'{sid} ({seconds}s, {player}) is dismissed as a return: {what}. Measured: before '
                       f'{_motion_text(d["before"])}, after {_motion_text(d["after"])} (ball track from '
                       f'{d["window_seconds"][0]}s to {d["window_seconds"][1]}s). A return is a stroke that sends the ball back toward the '
                       'opponent. If no stroke met the ball here, remove the shot from workflow_rallies '
                       '(revision_reason); if the contact time is off, correct it to the frame where the racket '
                       'meets the ball.')

    def _duplicate_contacts(self, evidence, owners):
        """One contact, one shot: the same player's shots closer than the clip allows (same_player_min_seconds)
        are refused unless the ball track shows it went to the opponent and came back between them."""
        timing = evidence['timing']
        least = float(timing['same_player_min_seconds'])
        rows = sorted((r for rec in owners.values() for r in rec['shots']), key=lambda r: r['seconds'])
        problems = []
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                gap = b['seconds'] - a['seconds']
                if gap >= least:
                    break
                if b['player'] != a['player']:
                    continue
                trip = evidence['there_and_back'](a['seconds'], b['seconds'], a['end'])
                if trip.get('changed_twice'):
                    continue
                problems.append(
                    f'{a["shot"]} ({a["seconds"]}s) and {b["shot"]} ({b["seconds"]}s) are both {a["player"]}\'s, '
                    f'{gap:.2f}s apart. One player can hit again only after the ball has crossed to the opponent and '
                    f'come back: at least {least}s here (twice the shortest flight measured in this clip, '
                    f'{timing["shortest_flight_seconds"]}s), and the ball track does not show the ball going to the '
                    f'opponent and back between them ({trip}). They are one contact listed twice, or one of them is '
                    'not a shot: keep the one where the racket meets the ball (workflow_shot_frames) and remove the '
                    'other from workflow_rallies (revision_reason).')
        return problems

    def owned_shots(self, state):
        return [r for p in sorted(state.get('owners', {}), key=int) for r in state['owners'][p]['shots']]

    def label_targets(self, state):
        """Shot ids that need a stroke label: every counted return of the players in stroke_labels_for."""
        who = set((state.get('players') or {}).get('stroke_labels_for') or [])
        return [r['shot'] for r in self.owned_shots(state) if r['is_return'] and r['player'] in who]

    def record_stroke_measure(self, shot_id, result, inspection_id=None):
        state = self._state('return_ledger')
        if shot_id not in {r['shot'] for r in self.owned_shots(state)}:
            raise ValueError(f'{shot_id!r}: not a shot with an owner (workflow_shot_owners first)')
        old = state.setdefault('stroke_measures', {}).get(shot_id)
        history = (old or {}).get('history', []) + ([{k: v for k, v in old.items() if k != 'history'}] if old else [])
        state['stroke_measures'][shot_id] = dict(result, inspection_id=inspection_id,
                                                 **({'history': history} if history else {}))
        self.save(state)

    def set_strokes(self, video_path, strokes, revision_reason=''):
        """One forehand/backhand record per counted return, from its own key frames; checked against the side of
        the player's own body (facing mirrors image sides) and against the pose measurement."""
        self._locked()
        state = self._state('return_ledger')
        players = (state.get('players') or {}).get('players') or {}
        rows = {r['shot']: r for r in self.owned_shots(state)}
        if not rows:
            raise ValueError('Record workflow_shot_owners first')
        recorded = state.setdefault('strokes', {})
        if not isinstance(strokes, list) or not strokes:
            raise ValueError('strokes: [{shot, label, actor_facing, contact_side_image, contact_seconds, '
                             'key_frames_inspection_id, note}]')
        for s in strokes:
            sid = s.get('shot')
            if sid not in rows:
                self.shot(state, sid)  # raises for anything that is not a listed shot
                raise ValueError(f'{sid}: its point has no shot owners yet')
            row = rows[sid]
            if not row['is_return']:
                raise ValueError(f'{sid} is ' + ('a serve' if row['serve'] else 'not an answer to the opponent\'s shot')
                                 + ', not a return; only returns are labelled')
            hand = players[row['player']]['hand']
            if hand == 'unknown':
                raise ValueError(f'{row["player"]}: hitting hand unknown; record it in workflow_players')
            label, facing, image_side = s.get('label'), s.get('actor_facing'), s.get('contact_side_image')
            if label not in STROKES or facing not in FACINGS or image_side not in ('image-left', 'image-right'):
                raise ValueError(f'{sid}: label {list(STROKES)}, actor_facing {list(FACINGS)} and contact_side_image '
                                 '("image-left" | "image-right": where the racket meets the ball relative to the '
                                 'hitter\'s body IN THE IMAGE)')
            try:
                contact = float(s.get('contact_seconds'))
            except (TypeError, ValueError):
                contact = None
            kid = s.get('key_frames_inspection_id')
            if contact is None or abs(contact - row['seconds']) > KEY_SLACK or not self._shot_view(state, kid, sid, contact):
                raise ValueError(f'{sid}: contact_seconds (the frame where the racket meets the ball, within '
                                 f'{KEY_SLACK}s of {row["seconds"]}s) and key_frames_inspection_id, a workflow_shot_frames '
                                 f'view of {sid} showing that frame and {KEY_HALF} frames before it')
            note = str(s.get('note') or '').strip()
            if len(note) < 15:
                raise ValueError(f'{sid}: note - what the key frames show (arm, racket, ball at contact)')
            own = own_side(image_side, facing)
            expected = stroke_label(own, hand)
            if label != expected:
                raise ValueError(f'{sid}: {image_side} for a player facing {facing} is his {own}; for a {hand}-handed '
                                 f'player that is a {expected}, not a {label}. Fix the label, or re-check which way he '
                                 'faces and where the contact is.')
            entry = dict(label=label, actor_facing=facing, contact_side_image=image_side, own_side=own,
                         contact_seconds=contact, key_frames_inspection_id=kid, note=note, player=row['player'])
            court_facing = END_FACING[row['end']]
            if facing != court_facing:
                why = str(s.get('facing_note') or '').strip()
                if len(why) < 20:
                    raise ValueError(f'{sid}: {row["player"]} plays this shot from the {row["end"]} end, where a player '
                                     f'facing the net is {court_facing}, but you recorded {facing}. Re-check; keep '
                                     'yours only with facing_note saying what the frames show')
                entry['facing_note'] = why
            m = state.get('stroke_measures', {}).get(sid)
            if m is None:
                raise ValueError(f'{sid}: run workflow_stroke_side for it first (an unavailable measurement is recorded '
                                 'and does not block)')
            entry['measurement'] = {k: m.get(k) for k in ('status', 'label', 'own_side', 'facing', 'side', 'reason',
                                                           'inspection_id', 'contact_seconds', 'hitter_check') if k in m}
            # tennis_returns_v2: the measurement must be taken at the contact the label is read from.
            measured_at = m.get('contact_seconds', row['seconds'])
            elapsed = self._video(video_path)['elapsed']
            frame = (elapsed[-1] - elapsed[0]) / max(1, len(elapsed) - 1)
            if m.get('status') == 'stable' and abs(float(measured_at) - contact) > KEY_HALF * frame + 1e-6:
                raise ValueError(f'{sid}: the pose measurement was taken at {measured_at}s, but you read the contact at '
                                 f'{contact}s ({abs(float(measured_at) - contact) / frame:.0f} frames apart). Run '
                                 f'workflow_stroke_side for {sid} with contact_seconds={contact} so the measurement '
                                 'covers the contact you label')
            if m.get('status') == 'stable' and m.get('label') and m['label'] != label:
                override = s.get('measurement_override')
                hitter = m.get('hitter_check') or {}
                if override not in POSE_OVERRIDES or not hitter.get('mismatch'):
                    raise ValueError(
                        f'{sid}: the pose measurement is stable and reads a {m["label"]} (stroke on {m.get("side")} of '
                        f'the body in the image, facing {m.get("facing")}, so his {m.get("own_side")}), but you '
                        f'recorded a {label}. A stable measurement decides the label; a reading of the frames does '
                        'not override it. It can be set aside only for a measured reason: measurement_override '
                        f'{list(POSE_OVERRIDES)[0]!r} when the measurement itself shows the posed person away from '
                        f'the measured hitter (hitter_check: {hitter or "not measured"}). If it was taken at the wrong '
                        f'moment, re-run workflow_stroke_side with contact_seconds; otherwise record a {m["label"]}.')
                entry['measurement_override'] = dict(reason=override, hitter_check=hitter)
            if s.get('measurement_note'):
                entry['measurement_note'] = str(s['measurement_note']).strip()
            if sid in recorded and len(str(revision_reason).strip()) < 10:
                raise ValueError(f'{sid} was already labelled; give revision_reason to record it again')
            history = recorded.get(sid, {}).get('history', []) + [dict(entry)]
            recorded[sid] = dict(entry, history=history)
        self.save(state)
        tallies = {}
        for v in recorded.values():
            key = f'{v["player"]} {v["label"]}'
            tallies[key] = tallies.get(key, 0) + 1
        return dict(labelled=len(recorded), tallies=tallies, steps=self.steps(state))

    def return_answer(self, state, operation, labels, value, derivation):
        players = (state.get('players') or {}).get('players') or {}
        rows = self.owned_shots(state)
        strokes = state.get('strokes', {})

        def computed(op, args):
            if not args or args[0] not in players:
                raise ValueError(f'labels: [player, ...] with a name from workflow_players {sorted(players)}')
            mine = [r for r in rows if r['player'] == args[0] and r['is_return']]
            if op == 'returns':
                return len(mine)
            if op in ('returns_with', 'ratio'):
                if len(args) < 2 or args[1] not in STROKES:
                    raise ValueError(f'labels: [player, one of {list(STROKES)}]')
                missing = [r['shot'] for r in mine if r['shot'] not in strokes]
                if missing:
                    raise ValueError(f'{args[0]}\'s returns {missing} have no stroke label; list him in '
                                     'stroke_labels_for (workflow_players) and record them with workflow_strokes')
                hits = sum(strokes[r['shot']]['label'] == args[1] for r in mine)
                if op == 'returns_with':
                    return hits
                if not mine:
                    raise ValueError(f'{args[0]} has no returns; a percentage is undefined')
                return _round_half_up(100 * hits / len(mine))
            raise ValueError('return_ledger operation: returns (labels [player]) | returns_with (labels [player, '
                             'forehand|backhand]) | ratio (labels [player, forehand|backhand]: percent of his returns, '
                             'rounded half up) | option (labels [returns|returns_with|ratio, ...], value: the option '
                             'letter naming the computed number, derivation quoting it)')
        if operation == 'option':
            if not labels or not str(value or '').strip():
                raise ValueError('option: labels [returns|returns_with|ratio, player, ...] and value, the letter of the '
                                 'option that states the computed number')
            number = computed(labels[0], list(labels[1:]))
            if str(number) not in str(derivation):
                raise ValueError(f'derivation: quote the computed number ({number}) and say which option states it')
            return str(value).strip()
        return computed(operation, list(labels or []))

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
        elif family == 'return_ledger':
            result = self.return_answer(state, operation, labels, value, derivation)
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
COURT_FAMILIES = ('bounce_ledger', 'return_ledger')   # families that use workflow_court and workflow_rallies
HANDS = ('right', 'left', 'unknown')
STROKES = ('forehand', 'backhand')
RULE_EXCEPTIONS = ('second serve', 'other')       # the only cases where shot n+1 comes from shot n's end
POINT_STARTS = ('serve', 'in progress')          # how a point's first listed shot came into play (tennis_returns_v2)
DEAD_BALL_TEXT = 'twice the clip\'s typical time between shots'   # rally_checks.DEAD_BALL_INTERVALS, in words
POSE_OVERRIDES = ('posed person is not the hitter',)   # the only measured reason to label against a stable pose


def _motion_text(side):
    """One side of a rally_checks.direction measurement in words."""
    if side.get('direction') == 'insufficient':
        return f'{side.get("samples", 0)} usable ball detections (too few)'
    return f'{side["direction"]} ({side.get("travel_px")} px over {side.get("span_seconds")}s, {side["samples"]} detections)'
OTHER_END = {'far': 'near', 'near': 'far'}
# Players face the net: from a camera behind the near baseline, the far player faces it, the near one has his back to it.
END_FACING = {'far': 'toward camera', 'near': 'away from camera'}


def own_side(image_side, facing):
    """The actor's own left/right from an image side: facing the camera mirrors it."""
    side = image_side.split('-')[1]
    if facing == 'toward camera':
        side = {'left': 'right', 'right': 'left'}[side]
    return 'own-' + side


def stroke_label(own, hand):
    """forehand when the stroke is on the side of the player's hitting hand, else backhand."""
    return 'forehand' if own == 'own-' + hand else 'backhand'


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
