"""Required workflow per question family; the answer is computed from recorded per-event verdicts.

bouldering_v10 (bouldering_v9 plus): contact is GEOMETRIC. A limb end is on an object when its measured position is
within the object's followed extent plus the limb's reach, whatever the object's light shows at that moment (a hand
or shoe on a lit object covers its light, fully or partly; lit-ness is judged when the object is registered, from a
view where it is uncovered). Registrations whose followed positions coincide are merged after the limb track, so
each physical object has one id (timelines may still name a merged id; it counts as the kept one). Each limb's
position at the first frame is checked against the counted objects; a geometric "on" there must be the timeline's
first segment or be dismissed. Dismissals of placement candidates and starting checks need a geometric
reason_kind with measured support (a point where the limb is seen away from the object, a nearer other object,
another limb measured at the object, or the limb seen moving more than its reach), and a reason that does not rest
on the object's light. Each candidate reports how much of the object's outline looks as in a clear view
(led_visible_share) for information only.

bouldering_v9 (bouldering_v8 plus): contact_ledger counts come from LIMB TIMELINES. workflow_limb_track measures
every limb end with a pose model over the whole video (limb_track.py) and proposes placement candidates: stretches
where the limb is nearly still within reach of a counted object, starting positions included, with bounds derived
from the video's own keypoint noise, the limb's own moving speed and the climber's size. For each limb the agent
records a timeline tiling the whole video (on an object / free / not visible); every candidate is covered by an
"on" segment of that limb or dismissed with a reason and a view. A touch is the start of a stay on a counted
object (one that starts at 0 included; a continuing stay is one touch; a stay shorter than the limb's measured
minimum stay is not a placement). The v8 candidate rows and touch review stay available but are optional; any
touch a review records must appear in a timeline.

bouldering_v8 (bouldering_v7 plus): a row marked inside_grip (not resting contact, wholly within another limb's
resting contact on the same object) cannot be a new touch: it continues that touch or is no touch.

bouldering_v7 (bouldering_v6 plus): a row marked handover_from (another hand, or the other foot, measured leaving the
object as this limb stays on it) cannot be decided as continuing that row's touch: it is a different limb.

bouldering_v6 (bouldering_v5 plus): each candidate row carries covered (how much of the object's outline is covered)
and resting_contact (covered, the limb nearly still relative to the object, for at least a second; thresholds fitted
on the training clip). A resting_contact row cannot be decided "no touch": it is a new touch or continues one.

bouldering_v5 (bouldering_v4 plus): each candidate row carries the limb's median speed relative to the object.

bouldering_v4 (bouldering_v3 plus): the inset outlines the object as it looks at the clear moment; the guidance adds
that a foot stands on a hold with the tip or edge of the shoe.

bouldering_v3 (bouldering_v2 plus): the touch frames' inset pairs the object at a clear moment (one of its anchors
with no limb near, warped into the current frame) with the current view; the guidance asks for that comparison.

bouldering_v2 (bouldering_v1 plus): a row can record more than one touch (another limb placed on the same object
within the row, or the same limb placed again after leaving it: more_touches), and the guidance no longer
suggests that a visible light means no contact (a shoe or fingers on a lit hold often leave part of it lit).

bouldering_v1 (tennis_v6 plus) adds the contact_ledger family: touches by a person's hands and feet on fixed
objects (climbing holds), counted per object. The agent marks each object; the tool follows them through the
camera's motion (holds.py) and proposes touch candidates from limb positions; the agent decides every candidate
from drawn native frames; the answer (most touches on one object, or all touches) is computed from the ledger.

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
import re
import statistics
from pathlib import Path

FAMILIES = {
    'quick_events': 'counts, signed sums or ratios of brief actions or events (page turns, strokes, hits, '
                    'throws, moves, steps, passes, goals)',
    'subject_at_end': 'rank, position or state of ONE particular subject at a later moment',
    'distinct_entities': 'how many DIFFERENT people or objects do something or meet a condition',
    'contact_ledger': 'touches of a person\'s hands or feet on fixed objects (e.g. climbing holds): how many in '
                      'total, or the most on any one object',
    'other': 'anything else',
}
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
        'contact_ledger': ('Count from limb timelines. Hands are large and move fast; feet move little when placed, '
                           'a shoe can hide the object, and a limb that STARTS on an object never moves onto it, so '
                           'a count built from moments of motion misses feet and starting positions. For each of '
                           'the four limbs record where it is over the WHOLE video: on an object, free, or not '
                           'visible. workflow_limb_track measures each limb end with a pose model and lists every '
                           'stretch where it stays nearly still within reach of a counted object (starting '
                           'positions included); each must be covered by an "on" segment of that limb or dismissed '
                           'with a reason and a view. '
                           'The camera may move, so an object is not where it was a moment ago. A hand or foot on a '
                           'lit object may hide all, part or none of its light: judge contact by comparing the '
                           'inset\'s clear view of the object with the current one - a limb covering part of the '
                           'object\'s body is on it, whether or not the light still shows. A foot stands on a '
                           'hold with the tip or edge of its shoe, so a toe resting against the outlined object is '
                           'on it even when most of the object stays visible; look at what is under the shoe in the '
                           'clear view: if no other hold is there, the shoe is not on a neighbouring hold. Each '
                           'proposal also gives the limb\'s median speed relative to the object: a limb resting on '
                           'it stays nearly still, a passing limb moves; compare rows rather than expect zero. Rows '
                           'marked resting_contact are measured touches (decide only new or continuing). Mark every '
                           'object once where it is clear; the tool follows them through the camera\'s motion. A '
                           'touch is the start of a stay of a limb on a counted object; a limb staying on it is one '
                           'touch however long; leaving it (free, or onto another object) and coming back is '
                           'another. The answer is counted from the timelines; the optional candidate rows and '
                           'touch review (workflow_touch_candidates, workflow_touch_review) help decide hard '
                           'moments, and every touch they record must also be in a timeline.'),
        'distinct_entities': ('List every occurrence with a magnified view and description, then group occurrences '
                              'into entities by comparing them; the answer is the number of groups.'),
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
        elif family == 'contact_ledger':
            ledger = state.get('ledger', {})
            pages = ledger.get('follow_pages')
            seen_pages = set(ledger.get('follow_seen', []))
            track = self._current_track(ledger)
            unseen_sheets = self._unseen_sheets(track) if track else None
            timelines = ledger.get('timelines', {})
            timeline_issues = {}
            if track:
                for limb in LIMB_NAMES:
                    if limb not in timelines:
                        timeline_issues[limb] = ['no timeline recorded']
                    else:
                        problems = self.timeline_problems(state, limb, timelines[limb])
                        if problems:
                            timeline_issues[limb] = problems
            steps += [
                dict(step='holds', done=bool(ledger.get('holds')),
                     do='workflow_holds: every object of the kind asked about (e.g. every lit hold) with an anchor '
                        '(a time and its point in source pixels) on a view showing it clearly; other objects a limb '
                        'stands or hangs on may be added with counted false'),
                dict(step='follow', done=pages is not None and seen_pages >= set(range(pages)),
                     do='workflow_hold_follow, every page: the objects followed through the camera\'s motion; add an '
                        'anchor with workflow_holds where a circle has drifted off its object'
                        + (f' (pages not yet seen: {sorted(set(range(pages)) - seen_pages)})' if pages else '')),
                dict(step='limb_track', done=bool(track) and not unseen_sheets,
                     do='workflow_limb_track after the last change of holds, every page of every limb\'s sheet: '
                        'the pose-measured placement candidates of each hand and foot, each limb\'s starting check '
                        'at the first frame, and registrations merged because they follow one physical object'
                        + (f' (not yet seen: {unseen_sheets})' if unseen_sheets else '')),
                dict(step='timelines', done=bool(track) and not timeline_issues,
                     do='workflow_limb_timeline for each of ' + ', '.join(LIMB_NAMES) + ': segments tiling the whole '
                        'video (on an object / free / not visible), every placement candidate and a geometric "on" '
                        'starting check of that limb covered by an "on" segment or dismissed with a geometric '
                        'reason_kind (contact is judged from where the limb is relative to the object, not from '
                        'whether its light shows)'
                        + (' (' + '; '.join(f'{limb}: {" | ".join(p)[:400]}' for limb, p in timeline_issues.items()) + ')'
                           if timeline_issues else '')),
            ]
            unmatched = self.unmatched_review_touches(state)
            if unmatched:
                steps.append(dict(step='consistency', done=False,
                                  do='every touch recorded with workflow_touch_review must be the start or part of an '
                                     '"on" segment on that object in some limb timeline; not found: '
                                     + '; '.join(unmatched)[:600]
                                     + '. Fix the timeline, or revise the review verdict (revision_reason).'))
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

    # -- contact ledger ------------------------------------------------------------------------
    def set_holds(self, video_path, holds):
        """holds: [{hold_id, appearance, anchors: [{seconds, xy, inspection_id}]}] - replaces the list."""
        self._locked()
        state = self._state('contact_ledger')
        video = self._video(video_path)
        elapsed = video['elapsed']
        if not isinstance(holds, list) or not holds:
            raise ValueError('holds: a non-empty list of {hold_id, appearance, anchors}')
        saved = {}
        for h in holds:
            hid = str(h.get('hold_id') or '').strip()
            if not hid or len(hid) > 12 or hid in saved:
                raise ValueError('hold_id: a short unique name per object, e.g. H1')
            if len(str(h.get('appearance') or '').strip()) < 5:
                raise ValueError(f'{hid}: appearance (colour, shape, where it sits among its neighbours)')
            anchors = []
            for a in h.get('anchors') or []:
                frame = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - float(a['seconds'])))
                x, y = (float(v) for v in a['xy'])
                if not (0 <= x < video['width'] and 0 <= y < video['height']):
                    raise ValueError(f'{hid}: anchor xy outside the frame')
                inspection = self._inspection(a.get('inspection_id'))
                if not any(abs(f['seconds'] - elapsed[frame]) <= 0.1 for f in inspection['frames']):
                    raise ValueError(f'{hid}: the anchor\'s inspection_id must show the frame at {a["seconds"]}s')
                anchors.append(dict(frame=frame, xy=[x, y], inspection_id=a['inspection_id']))
            if not anchors:
                raise ValueError(f'{hid}: at least one anchor')
            counted = h.get('counted', True)
            if not isinstance(counted, bool):
                raise ValueError(f'{hid}: counted is true (an object of the kind the question counts, e.g. a lit '
                                 'hold) or false (another object a limb may be on)')
            saved[hid] = dict(appearance=str(h['appearance']).strip(), anchors=anchors, counted=counted)
        if not any(v['counted'] for v in saved.values()):
            raise ValueError('holds: at least one object with counted true (the kind the question asks about)')
        verdicts = state.get('ledger', {}).get('verdicts')
        if verdicts:
            raise ValueError('Touches were already reviewed; call workflow_start again to change the holds')
        timelines = state.get('ledger', {}).get('timelines')
        # Timelines are kept (they are re-checked against the new objects and the re-run limb track).
        state['ledger'] = dict(holds=saved, **({'timelines': timelines} if timelines else {}))
        self.save(state)
        return dict(holds=sorted(saved), counted=sorted(k for k, v in saved.items() if v['counted']),
                    next='workflow_hold_follow, every page; then workflow_limb_track'
                         + (' (recorded timelines are kept and re-checked)' if timelines else ''))

    def _merged(self, ledger):
        """{alias: kept id} from the current limb track (empty before it, or after the objects changed)."""
        track = self._current_track(ledger)
        return dict((track or {}).get('merged') or {})

    def _groups(self, ledger, merged=None):
        """{kept id: [member ids]} for every registered object (one member when nothing was merged into it)."""
        merged = self._merged(ledger) if merged is None else merged
        groups = {}
        for h in ledger.get('holds', {}):
            groups.setdefault(merged.get(h, h), []).append(h)
        return groups

    def _group_anchors(self, ledger, merged=None):
        return {kept: [dict(frame=a['frame'], xy=a['xy']) for m in members for a in ledger['holds'][m]['anchors']]
                for kept, members in self._groups(ledger, merged).items()}

    def _counted_ids(self, ledger, merged=None):
        """Kept ids of counted objects (a merged object is counted when any of its registrations is)."""
        return {kept for kept, members in self._groups(ledger, merged).items()
                if any(ledger['holds'][m].get('counted', True) for m in members)}

    def hold_anchor_frames(self, hold):
        ledger = self._state('contact_ledger')['ledger']
        merged = self._merged(ledger)
        kept = merged.get(hold, hold)
        return [a['frame'] for m, v in ledger['holds'].items() if merged.get(m, m) == kept for a in v['anchors']]

    def raw_hold_positions(self, video_path):
        """Followed positions of every registration as given (no merging)."""
        import holds as H
        state = self._state('contact_ledger')
        ledger = state.get('ledger', {})
        if not ledger.get('holds'):
            raise ValueError('Call workflow_holds first')
        return H.follow(self.workspace, self._video(video_path),
                        {k: [dict(frame=a['frame'], xy=a['xy']) for a in v['anchors']] for k, v in ledger['holds'].items()})

    def hold_positions(self, video_path):
        """Followed positions, one per physical object: after the limb track, registrations it found to follow the
        same object are one object under the kept id, followed from all their anchors."""
        import holds as H
        state = self._state('contact_ledger')
        ledger = state.get('ledger', {})
        if not ledger.get('holds'):
            raise ValueError('Call workflow_holds first')
        merged = self._merged(ledger)
        if not merged:
            return self.raw_hold_positions(video_path)
        return H.follow(self.workspace, self._video(video_path), self._group_anchors(ledger, merged))

    def record_hold_follow(self, page, pages, inspection_id):
        state = self._state('contact_ledger')
        ledger = state['ledger']
        ledger['follow_pages'] = pages
        ledger['follow_seen'] = sorted(set(ledger.get('follow_seen', [])) | {page})
        ledger.setdefault('follow_inspections', []).append(inspection_id)
        self.save(state)

    def touch_candidates(self, video_path, extra=None):
        import holds as H
        self._locked()
        state = self._state('contact_ledger')
        ledger = state.get('ledger', {})
        pages = ledger.get('follow_pages')
        if pages is None or set(ledger.get('follow_seen', [])) < set(range(pages)):
            raise ValueError('Show every page of workflow_hold_follow first')
        if ledger.get('verdicts'):
            raise ValueError('Touches were already reviewed; call workflow_start again to recompute candidates')
        video = self._video(video_path)
        positions, limb_rows = self.hold_positions(video_path), H.limbs(self.workspace, video)
        found = H.mark_contact(H.candidates(video, positions, limb_rows), video, positions, limb_rows,
                               {h: self.hold_anchor_frames(h) for h in ledger['holds']}, H.homographies(self.workspace, video))
        for k, e in enumerate(extra or []):
            if e.get('hold') not in ledger['holds'] or e.get('limb') not in H.LIMBS:
                raise ValueError(f'extra[{k}]: hold one of {sorted(ledger["holds"])}, limb one of {list(H.LIMBS)}')
            a, b = float(e['start_seconds']), float(e['end_seconds'])
            if not 0 <= a <= b <= video['duration_seconds'] or len(str(e.get('why') or '').strip()) < 10:
                raise ValueError(f'extra[{k}]: start_seconds <= end_seconds within the video, and why')
            found.append(dict(hold=e['hold'], limb=e['limb'], start_seconds=a, end_seconds=b,
                              closest_seconds=round((a + b) / 2, 3), closest_shin_lengths=None,
                              source='extra: ' + str(e['why']).strip()[:120]))
        found.sort(key=lambda c: (c['start_seconds'], c['hold'], c['limb']))
        ledger['rows'] = H.mark_inside_grip(H.mark_handover([dict(c, event=f'T{n + 1:02d}') for n, c in enumerate(found)],
                                                            video, positions, limb_rows))
        ledger['candidates_done'] = True
        # Views of rows are reset with the rows; views of limb-track candidates are kept.
        ledger['views'] = {k: v for k, v in ledger.get('views', {}).items() if not str(v).startswith('T')}
        self.save(state)
        return dict(rows=ledger['rows'], note='Each row: a limb end came within reach of a followed object. Show '
                    'every row with workflow_touch_frames and decide it with workflow_touch_review.')

    def touch_window(self, video_path, event, center_seconds=None, count=12):
        """Frames for a row: every native frame around center (default the closest approach), or, for a long
        row, frames spread over it."""
        state = self._state('contact_ledger')
        ledger = state.get('ledger', {})
        row = next((r for r in ledger.get('rows', []) if r['event'] == event), None)
        if row is None:  # bouldering_v9: a placement candidate from workflow_limb_track
            track = self._current_track(ledger)
            row = next((dict(c, event=c['candidate']) for c in (track or {}).get('candidates', [])
                        if c['candidate'] == event), None)
        if row is None:  # bouldering_v10: a starting check with a geometric "on" verdict
            start = next((c for c in ((track or {}).get('start_checks') or {}).values()
                          if c['check'] == event and c.get('hold')), None)
            if start:
                row = dict(self._start_target(track, start), event=event, closest_seconds=start['seconds'])
        if row is None:
            raise ValueError(f'{event!r}: not a row from workflow_touch_candidates or a candidate from '
                             'workflow_limb_track')
        elapsed = self._video(video_path)['elapsed']
        if center_seconds is None and row['end_seconds'] - row['start_seconds'] > count / 30 * 2:
            targets = [row['start_seconds'] + (row['end_seconds'] - row['start_seconds']) * j / (count - 1) for j in range(count)]
            return row, sorted({min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - t)) for t in targets})
        center = float(center_seconds if center_seconds is not None else row['closest_seconds'])
        index = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - center))
        lo = max(0, min(index - count // 2, len(elapsed) - count))
        return row, list(range(lo, min(len(elapsed), lo + count)))

    def record_touch_view(self, inspection_id, event):
        state = self._state('contact_ledger')
        state['ledger'].setdefault('views', {})[inspection_id] = event
        self.save(state)

    def touch_review(self, video_path, verdicts, revision_reason=''):
        self._locked()
        state = self._state('contact_ledger')
        ledger = state.get('ledger', {})
        rows = {r['event']: r for r in ledger.get('rows', [])}
        recorded = ledger.setdefault('verdicts', {})
        if not isinstance(verdicts, list) or not verdicts:
            raise ValueError('verdicts: [{event, inspection_id, decision, ...}]')
        for v in verdicts:
            event = v.get('event')
            if event not in rows:
                raise ValueError(f'{event!r}: not a row from workflow_touch_candidates')
            iid = v.get('inspection_id')
            if ledger.get('views', {}).get(iid) != event:
                raise ValueError(f'{event}: cite a workflow_touch_frames view of {event}')
            decision = v.get('decision')
            if decision not in TOUCH_DECISIONS:
                raise ValueError(f'{event}: decision one of {list(TOUCH_DECISIONS)}')
            if decision == 'no touch' and rows[event].get('resting_contact'):
                raise ValueError(f'{event}: measured resting contact - the object\'s outline is covered while the limb '
                                 'stays nearly still against it for over a second, so this row is a touch. Decide '
                                 'whether it is a new touch (with limb_seen and touch_seconds) or continues an earlier '
                                 'touch by the same limb (continues_event). A foot often stands on the edge of a hold, '
                                 'leaving most of it and its light visible.')
            note = str(v.get('note') or '').strip()
            if len(note) < 10:
                raise ValueError(f'{event}: note - what the frames show the limb doing at the circled object')
            entry = dict(decision=decision, inspection_id=iid, note=note, hold=rows[event]['hold'], limb=rows[event]['limb'])
            if decision == 'new touch' and rows[event].get('inside_grip'):
                inside = rows[event]['inside_grip']
                raise ValueError(f'{event}: measured inside {inside} - this row is brief and not resting, and lies wholly '
                                 f'within the {rows[inside]["limb"]}\'s resting grip on the same object, so it is that '
                                 f'limb\'s pose point passing, not a second placement: decide continues touch '
                                 f'(continues_event {inside}) or no touch.')
            if decision == 'new touch':
                seen = str(v.get('limb_seen') or '').strip()
                try:
                    seconds = float(v.get('touch_seconds'))
                except (TypeError, ValueError):
                    seconds = None
                frames = self._inspections()[iid]['frames']
                if len(seen) < 5 or seconds is None or not any(abs(f['seconds'] - seconds) <= 0.05 for f in frames):
                    raise ValueError(f'{event}: a new touch needs limb_seen (which hand or foot, as seen) and '
                                     'touch_seconds, a frame of the cited view where it is on the circled object')
                entry.update(limb_seen=seen, touch_seconds=seconds)
                more = v.get('more_touches') or []
                if not isinstance(more, list):
                    raise ValueError(f'{event}: more_touches - a list of {{limb_seen, touch_seconds, note}}')
                entry['more_touches'] = []
                for m in more:
                    try:
                        t = float(m.get('touch_seconds'))
                    except (TypeError, ValueError, AttributeError):
                        t = None
                    if t is None or not any(abs(f['seconds'] - t) <= 0.05 for f in frames) \
                            or len(str(m.get('limb_seen') or '').strip()) < 5 or len(str(m.get('note') or '').strip()) < 10:
                        raise ValueError(f'{event}: each of more_touches needs limb_seen, touch_seconds (a frame of the '
                                         'cited view where that limb is on the circled object) and a note')
                    if abs(t - seconds) <= 0.05 and str(m['limb_seen']).strip().lower() == seen.lower():
                        raise ValueError(f'{event}: a further touch is another limb, or the same limb placed again later')
                    entry['more_touches'].append(dict(limb_seen=str(m['limb_seen']).strip(), touch_seconds=t,
                                                      note=str(m['note']).strip()))
            elif decision == 'continues touch':
                earlier = v.get('continues_event')
                if earlier is not None and rows[event].get('handover_from') == earlier:
                    raise ValueError(f'{event}: measured hand-over from {earlier} - the {rows[earlier]["limb"]} leaves the '
                                     f'object while the {rows[event]["limb"]} stays on it, so these are two different '
                                     'limbs and this row is a new touch (limb_seen, touch_seconds), not a continuation.')
                if earlier not in rows or rows[earlier]['hold'] != rows[event]['hold'] \
                        or rows[earlier]['start_seconds'] > rows[event]['start_seconds']:
                    raise ValueError(f'{event}: continues_event - the earlier row on the same object whose touch '
                                     'this one continues (the limb stays on it)')
                entry['continues_event'] = earlier
            if event in recorded and not revision_reason.strip():
                raise ValueError(f'{event} was already reviewed; give revision_reason to record a new verdict')
            if event in recorded:
                entry['revision_reason'] = revision_reason.strip()
            recorded[event] = entry
        self.save(state)
        return dict(reviewed=len(recorded), rows=len(rows), touches_per_object=self.touch_tally(state),
                    unreviewed=[e for e in rows if e not in recorded])

    @staticmethod
    def touch_tally(state):
        ledger = state.get('ledger', {})
        tally = {h: 0 for h in ledger.get('holds', {})}
        for v in ledger.get('verdicts', {}).values():
            if v['decision'] == 'new touch':
                tally[v['hold']] = tally.get(v['hold'], 0) + 1 + len(v.get('more_touches', []))
        return tally

    # -- limb timelines (bouldering_v9) -----------------------------------------------------------
    @staticmethod
    def _holds_signature(ledger):
        import hashlib
        holds = {k: dict(anchors=[[a['frame'], a['xy']] for a in v['anchors']], counted=v.get('counted', True))
                 for k, v in ledger.get('holds', {}).items()}
        return hashlib.sha256(json.dumps(holds, sort_keys=True).encode()).hexdigest()[:16]

    def _current_track(self, ledger):
        """The limb track if it was computed for the current objects, else None."""
        track = ledger.get('limb_track')
        return track if track and track.get('holds_signature') == self._holds_signature(ledger) else None

    @staticmethod
    def _unseen_sheets(track):
        return {limb: sorted(set(range(track['pages'][limb])) - set(track['sheets_seen'].get(limb, [])))
                for limb in LIMB_NAMES
                if limb not in track.get('pages', {})
                or set(track['sheets_seen'].get(limb, [])) < set(range(track['pages'][limb]))} or None

    def _series_path(self):
        return self.dir / 'limb_track_series.json'

    def limb_track(self, video_path):
        """Measure every limb end over the whole video and record the placement candidates (cached)."""
        import holds as H
        import limb_track as L
        self._locked()
        state = self._state('contact_ledger')
        ledger = state.get('ledger', {})
        pages = ledger.get('follow_pages')
        if pages is None or set(ledger.get('follow_seen', [])) < set(range(pages)):
            raise ValueError('Show every page of workflow_hold_follow first')
        track = self._current_track(ledger)
        if track and self._series_path().is_file():
            return track
        video = self._video(video_path)
        raw = self.raw_hold_positions(video_path)
        rows = L.keypoints(self.workspace, video)
        hs = H.homographies(self.workspace, video)
        torso = L.torso_lengths(rows, video['elapsed'])
        frames = H._frames(video)
        anchors = {h: [dict(frame=a['frame'], xy=a['xy']) for a in v['anchors']] for h, v in ledger['holds'].items()}
        raw_radii = L.hold_radii(frames, anchors, torso)
        # bouldering_v10: one id per physical object (registrations whose followed positions coincide are merged).
        merged, merge_evidence = L.same_objects(frames, anchors, raw, raw_radii, torso, order=list(ledger['holds']),
                                                counted=[h for h, v in ledger['holds'].items() if v.get('counted', True)])
        group_anchors = self._group_anchors(ledger, merged)
        positions = H.follow(self.workspace, video, group_anchors) if merged else raw
        radii = {kept: max(raw_radii.get(m) or 0.0 for m in members)
                 for kept, members in self._groups(ledger, merged).items()}
        counted = sorted(self._counted_ids(ledger, merged))
        result = L.placements(video['elapsed'], rows, positions, counted, hs, radii, every_xy=positions)
        elapsed = video['elapsed']
        frame_seconds = statistics.median(b - a for a, b in zip(elapsed, elapsed[1:])) if len(elapsed) > 1 else 1 / 30
        starts = L.start_checks(elapsed, rows, positions, counted, radii, result['bounds'], torso,
                                window=max(VIEW_SLACK, frame_seconds))
        self._light_report(video, frames, hs, positions, group_anchors, result['candidates'])
        track = dict(holds_signature=self._holds_signature(ledger), candidates=result['candidates'],
                     bounds=result['bounds'], not_measured=result['not_measured'], hold_radius_torso=radii,
                     merged=merged, merge_evidence=merge_evidence, counted=counted, start_checks=starts,
                     frame_seconds=round(frame_seconds, 6),
                     end_seconds=round(float(max(elapsed[-1], state['duration'])), 3),
                     last_frame_seconds=round(float(elapsed[-1]), 3), sheets_seen={}, pages={})
        self.dir.mkdir(exist_ok=True)
        self._series_path().write_text(json.dumps(dict(series=result['series'], holds_signature=track['holds_signature'],
                                                       torso=[round(float(v), 2) for v in torso])))
        ledger['limb_track'] = track
        self.save(state)
        return track

    def _light_report(self, video, frames, hs, positions, group_anchors, candidates):
        """Report only: led_visible_share per candidate - the share of the object's outline (as at a clear moment)
        that looks unchanged at three frames of the stretch (median). A limb on a lit object usually covers part
        or all of its light, so a low share is expected during contact and a high one is no evidence against it."""
        import holds as H
        try:
            limb_rows = H.limbs(self.workspace, video)
        except Exception:  # noqa: BLE001 - a report only
            return
        elapsed = video['elapsed']
        for c in candidates:
            c['led_visible_share'] = None
            try:
                path = positions[c['hold']]
                a = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - c['start_seconds']))
                b = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - c['end_seconds']))
                reference = H.clear_reference([m['frame'] for m in group_anchors[c['hold']]], path, limb_rows,
                                              (a + b) // 2, frames)
                values = [v for v in (H._covered(frames, hs, path, reference, k) for k in sorted({a, (a + b) // 2, b}))
                          if v is not None]
                if values:
                    c['led_visible_share'] = round(1 - float(statistics.median(values)), 2)
            except Exception:  # noqa: BLE001 - a report only
                pass

    def limb_sheet_inputs(self, video_path):
        state = self._state('contact_ledger')
        track = self._current_track(state.get('ledger', {}))
        if not track:
            raise ValueError('Run workflow_limb_track first (after the last change of holds)')
        series = json.loads(self._series_path().read_text())['series']
        counted = sorted(self._counted_ids(state['ledger']))
        return dict(track, series=series), counted

    def record_limb_sheet(self, limb, page, pages, inspection_id):
        state = self._state('contact_ledger')
        track = state['ledger']['limb_track']
        track['pages'][limb] = pages
        track['sheets_seen'][limb] = sorted(set(track['sheets_seen'].get(limb, [])) | {page})
        track.setdefault('sheet_inspections', {})[inspection_id] = limb
        self.save(state)

    def _frame_tolerance(self, track):
        return float(track.get('frame_seconds') or 1 / 30) + 1e-6

    def limb_timeline(self, video_path, limb, segments, dismissals=None):
        """Record one limb's timeline over the whole video (replaces that limb's earlier timeline)."""
        self._locked()
        state = self._state('contact_ledger')
        ledger = state.get('ledger', {})
        track = self._current_track(ledger)
        if not track:
            raise ValueError('Run workflow_limb_track first (after the last change of holds)')
        if limb not in LIMB_NAMES:
            raise ValueError(f'limb: one of {list(LIMB_NAMES)}')
        tol = self._frame_tolerance(track)
        if not isinstance(segments, list) or not segments:
            raise ValueError('segments: an ordered list of {state, hold_id, start_seconds, end_seconds, inspection_id, '
                             'note} covering the whole video')
        holds = ledger['holds']
        merged = self._merged(ledger)
        cleaned = []
        for n, s in enumerate(segments):
            if not isinstance(s, dict):
                raise ValueError(f'segments[{n}]: an object')
            kind = s.get('state')
            if kind not in TIMELINE_STATES:
                raise ValueError(f'segments[{n}]: state one of {list(TIMELINE_STATES)}')
            try:
                a, b = float(s.get('start_seconds')), float(s.get('end_seconds'))
            except (TypeError, ValueError):
                raise ValueError(f'segments[{n}]: start_seconds and end_seconds (numbers)')
            if not b > a:
                raise ValueError(f'segments[{n}]: end_seconds must be after start_seconds')
            hold = s.get('hold_id')
            if kind == 'on':
                if hold not in holds and hold != OTHER_SURFACE:
                    raise ValueError(f'segments[{n}]: hold_id one of the objects from workflow_holds '
                                     f'({", ".join(sorted(holds))}) or "{OTHER_SURFACE}" for anything not registered')
            elif hold not in (None, ''):
                raise ValueError(f'segments[{n}]: hold_id only with state "on"')
            iid = s.get('inspection_id')
            inspection = self._inspection(iid)
            if not any(abs(f['seconds'] - a) <= VIEW_SLACK for f in inspection['frames']):
                raise ValueError(f'segments[{n}]: inspection {iid} must show the start of the segment (a frame within '
                                 f'{VIEW_SLACK}s of {a:.2f}s)')
            note = str(s.get('note') or '').strip()
            if kind == 'not visible' and len(note) < 15:
                raise ValueError(f'segments[{n}]: a "not visible" segment needs a note saying what hides the limb '
                                 '(out of frame, behind the body, too dark)')
            extra = {}
            if kind == 'on':
                extra['hold_id'] = merged.get(hold, hold)
                if hold in merged:   # bouldering_v10: a registration merged into another one is that object
                    extra['registered_as'] = hold
            cleaned.append(dict(state=kind, **extra, start_seconds=round(a, 3),
                                end_seconds=round(b, 3), inspection_id=iid, note=note))
        if abs(cleaned[0]['start_seconds']) > tol:
            raise ValueError(f'The timeline must start at 0 (first segment starts at {cleaned[0]["start_seconds"]}s): '
                             'record where the limb is from the first frame (its starting position)')
        for n, (p, q) in enumerate(zip(cleaned, cleaned[1:])):
            gap = q['start_seconds'] - p['end_seconds']
            if gap > tol:
                raise ValueError(f'Gap of {gap:.3f}s between segments[{n}] (ends {p["end_seconds"]}s) and '
                                 f'segments[{n + 1}] (starts {q["start_seconds"]}s): segments must tile the video '
                                 f'(tolerance one frame, {tol:.3f}s)')
            if gap < -tol:
                raise ValueError(f'segments[{n}] (ends {p["end_seconds"]}s) overlaps segments[{n + 1}] (starts '
                                 f'{q["start_seconds"]}s): one limb is in one state at a time; segments must tile the '
                                 f'video (tolerance one frame, {tol:.3f}s)')
        end = cleaned[-1]['end_seconds']
        if end < track['last_frame_seconds'] - tol or end > track['end_seconds'] + tol:
            raise ValueError(f'The last segment must end at the end of the video ({track["end_seconds"]}s; it ends at '
                             f'{end}s)')
        mine = {c['candidate']: c for c in track['candidates'] if c['limb'] == limb}
        start = (track.get('start_checks') or {}).get(limb)
        if start and start.get('verdict') == 'on':
            mine[start['check']] = self._start_target(track, start)
        clean_dismissals = []
        for n, d in enumerate(dismissals or []):
            cid = (d or {}).get('candidate')
            if cid not in mine:
                raise ValueError(f'dismissals[{n}]: candidate one of this limb\'s candidates or its starting check '
                                 f'({", ".join(mine) or "none"})')
            clean_dismissals.append(self._dismissal(video_path, track, limb, n, d, mine[cid]))
        entry = dict(segments=cleaned, dismissals=clean_dismissals)
        problems = self.timeline_problems(state, limb, entry)
        if problems:
            raise ValueError(f'{limb}: ' + ' | '.join(problems))
        ledger.setdefault('timelines', {})[limb] = entry
        self.save(state)
        counted = self._counted_ids(ledger)
        touches, short, warnings = timeline_touches({limb: entry}, counted, self._min_stays(track), tol)
        not_visible = sum(s['end_seconds'] - s['start_seconds'] for s in cleaned if s['state'] == 'not visible')
        return dict(recorded=limb, placements=touches, short_stays_not_counted=short, warnings=warnings,
                    not_visible_seconds=round(not_visible, 3),
                    not_visible_share=round(not_visible / max(track['end_seconds'], 1e-6), 3),
                    limbs_recorded=sorted(ledger['timelines']),
                    steps=[s for s in self.steps(state) if not s['done']])

    def _start_target(self, track, start):
        """A starting check as a stretch a dismissal can cite: the checked frame up to VIEW_SLACK after it."""
        return dict(candidate=start['check'], limb=start['limb'], hold=start['hold'], near_holds=[start['hold']],
                    start_seconds=start['seconds'], end_seconds=round(start['seconds'] + VIEW_SLACK, 3),
                    starting_check=True)

    def _seen_points(self, video_path, track, n, cid, d, target, inspection, minimum):
        """[(frame index, [x, y])] from a dismissal's seen list, each at a frame of the cited view inside the stretch."""
        tol = self._frame_tolerance(track)
        seen = d.get('seen')
        if not isinstance(seen, list) or len(seen) < minimum:
            raise ValueError(f'dismissals[{n}] ({cid}): {d.get("reason_kind")!r} needs seen: at least {minimum} '
                             '{"seconds", "xy": [x, y] source pixels} - where the limb end is, at frames of the cited '
                             'view inside the stretch')
        elapsed = self._video(video_path)['elapsed']
        points = []
        for m in seen:
            try:
                t = float(m.get('seconds'))
                x, y = (float(v) for v in m.get('xy'))
            except (TypeError, ValueError, AttributeError):
                raise ValueError(f'dismissals[{n}] ({cid}): each seen item is {{"seconds", "xy": [x, y]}}')
            if not any(abs(f['seconds'] - t) <= 0.05 for f in inspection['frames']) \
                    or not target['start_seconds'] - tol <= t <= target['end_seconds'] + tol:
                raise ValueError(f'dismissals[{n}] ({cid}): seen at {t}s must be a frame of the cited view inside '
                                 f'{target["start_seconds"]}-{target["end_seconds"]}s')
            points.append((min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - t)), [x, y]))
        return points

    def _dismissal(self, video_path, track, limb, n, d, target):
        """Check one dismissal of a placement candidate or starting check (bouldering_v10: geometric reasons only)."""
        import numpy as np
        import holds as H
        tol = self._frame_tolerance(track)
        cid = target['candidate']
        reason = str(d.get('reason') or '').strip()
        if len(reason) < 15:
            raise ValueError(f'dismissals[{n}] ({cid}): reason - what the view shows the limb doing instead of a '
                             'placement on the object (where the limb end is, whether it moves, which limb it is)')
        kind = d.get('reason_kind')
        if kind not in DISMISS_KINDS:
            raise ValueError(f'dismissals[{n}] ({cid}): reason_kind one of {list(DISMISS_KINDS)}: ' + DISMISS_HELP)
        light = LIGHT_WORDS.search(reason)
        if light:
            raise ValueError(f'dismissals[{n}] ({cid}): the reason rests on the object\'s light ("{light.group(0)}"). '
                             'Contact is geometric: the measured limb end is within the object\'s followed extent '
                             'plus its reach. A hand or shoe on a lit object covers its light, fully or partly, and '
                             'the light often still shows beside it; whether light shows during contact is not '
                             'evidence against contact (whether the object is lit was settled when you registered '
                             'it). Describe where the limb end is relative to the object\'s circle, not its light.')
        iid = d.get('inspection_id')
        inspection = self._inspection(iid)
        if inspection['tool'] == 'workflow_limb_track':
            raise ValueError(f'dismissals[{n}] ({cid}): cite a view of the moment itself (workflow_touch_frames '
                             'with this candidate id, or video_frames), not the limb-track sheet')
        if not any(target['start_seconds'] - tol <= f['seconds'] <= target['end_seconds'] + tol for f in inspection['frames']):
            raise ValueError(f'dismissals[{n}] ({cid}): inspection {iid} shows no frame within the candidate\'s '
                             f'stretch {target["start_seconds"]}-{target["end_seconds"]}s')
        entry = dict(candidate=cid, limb=limb, hold=target['hold'], start_seconds=target['start_seconds'],
                     end_seconds=target['end_seconds'], reason=reason, reason_kind=kind, inspection_id=iid)
        reach = float(track['bounds'][limb]['reach_torso'])
        radius = track.get('hold_radius_torso') or {}
        if kind == 'other limb':
            others = [c['candidate'] for c in track['candidates']
                      if c['limb'] != limb and (c['hold'] == target['hold'] or target['hold'] in c.get('near_holds', []))
                      and c['start_seconds'] - tol <= target['end_seconds'] and target['start_seconds'] <= c['end_seconds'] + tol]
            others += [c['check'] for l, c in (track.get('start_checks') or {}).items()
                       if target.get('starting_check') and l != limb and c.get('verdict') == 'on' and c['hold'] == target['hold']]
            if not others:
                raise ValueError(f'dismissals[{n}] ({cid}): no other limb is measured on {target["hold"]} during this '
                                 'stretch, so the measurement does not show a label swap. If this limb end is '
                                 'somewhere else, use reason_kind "limb elsewhere" with seen points.')
            entry['other_limb_candidates'] = others
            return entry
        points = self._seen_points(video_path, track, n, cid, d, target, inspection, 2 if kind == 'in motion' else 1)
        video = self._video(video_path)
        torso = json.loads(self._series_path().read_text()).get('torso') or []
        size = lambda k: float(torso[k]) if k < len(torso) and torso[k] else float(track['bounds'][limb].get('torso_px_median') or 1.0)
        if kind == 'in motion':
            hs = H.homographies(self.workspace, video)
            (k0, p0), (k1, p1) = min(points), max(points)
            if k0 == k1:
                raise ValueError(f'dismissals[{n}] ({cid}): "in motion" needs seen points at two different frames')
            v = H.chain(hs, k0, k1) @ np.array([p0[0], p0[1], 1.0])
            moved = math.hypot(v[0] / v[2] - p1[0], v[1] / v[2] - p1[1]) / size(k1)
            entry['moved_torso'] = round(moved, 3)
            if moved <= reach:
                raise ValueError(f'dismissals[{n}] ({cid}): between your seen points the limb end moves '
                                 f'{moved:.2f} torso lengths on the wall, within its reach ({reach:.2f}): it can stay '
                                 'on the object while moving that little. Cover the stretch with an "on" segment, or '
                                 'give seen points farther apart in time that show it travelling past.')
            entry['seen'] = [dict(frame_index=k, xy=p) for k, p in points]
            return entry
        positions = self.hold_positions(video_path)
        def gap(hold, k, p):
            pos = positions.get(hold, [None] * (k + 1))[k]
            if pos is None:
                return None
            return math.hypot(p[0] - pos[0], p[1] - pos[1]) / size(k) - float(radius.get(hold) or 0.0)
        if kind == 'limb elsewhere':
            for k, p in points:
                g = gap(target['hold'], k, p)
                if g is not None and g <= reach:
                    raise ValueError(f'dismissals[{n}] ({cid}): the point you saw the limb end at '
                                     f'({p[0]:.0f}, {p[1]:.0f}) at frame {k} is within {target["hold"]}\'s followed '
                                     f'extent plus reach ({g:.2f} <= {reach:.2f} torso lengths): geometrically the limb '
                                     'is on the object there, whatever its light shows. Cover the stretch with an "on" '
                                     'segment, or give the point where the limb end really is.')
            entry['seen'] = [dict(frame_index=k, xy=p, distance_torso=None if gap(target['hold'], k, p) is None
                                  else round(gap(target['hold'], k, p), 3)) for k, p in points]
            return entry
        # on another object
        ledger = self.load().get('ledger', {})
        merged = self._merged(ledger)
        other = d.get('other_hold_id')
        if other not in ledger.get('holds', {}):
            raise ValueError(f'dismissals[{n}] ({cid}): "on another object" needs other_hold_id, a registered object '
                             '(register the object the limb is on with workflow_holds, counted false if it is not of '
                             'the kind asked about)')
        kept = merged.get(other, other)
        if kept == target['hold']:
            raise ValueError(f'dismissals[{n}] ({cid}): {other} and {target["hold"]} are one physical object (their '
                             'followed positions coincide; the limb track merged them), so a limb on it is on '
                             f'{target["hold"]}. Whether it is lit was settled at registration, from a view where it is '
                             'uncovered; a hand or shoe on it covers its light.')
        for k, p in points:
            g_other, g_target = gap(kept, k, p), gap(target['hold'], k, p)
            if g_other is None or (g_target is not None and g_other >= g_target):
                raise ValueError(f'dismissals[{n}] ({cid}): at frame {k} the point you saw the limb end at '
                                 f'({p[0]:.0f}, {p[1]:.0f}) is not nearer to {kept} than to {target["hold"]} '
                                 f'(distances less radius: {kept} {g_other if g_other is None else round(g_other, 2)}, '
                                 f'{target["hold"]} {g_target if g_target is None else round(g_target, 2)} torso '
                                 'lengths): the measurement puts the limb on the counted object.')
        entry.update(other_hold_id=kept, seen=[dict(frame_index=k, xy=p) for k, p in points])
        return entry

    @staticmethod
    def _min_stays(track):
        return {limb: float(b.get('min_stay_seconds') or 0.0) for limb, b in (track or {}).get('bounds', {}).items()}

    def timeline_problems(self, state, limb, entry):
        """What keeps one limb's recorded timeline from being complete against the current objects and candidates."""
        ledger = state.get('ledger', {})
        track = self._current_track(ledger)
        if not track:
            return ['run workflow_limb_track (after the last change of holds)']
        tol = self._frame_tolerance(track)
        holds = ledger.get('holds', {})
        problems = []
        merged = self._merged(ledger)
        segments = _canonical_segments(entry['segments'], merged)
        for s in segments:
            if s['state'] == 'on' and s['hold_id'] not in holds and s['hold_id'] != OTHER_SURFACE:
                problems.append(f'segment {s["start_seconds"]}s is on {s["hold_id"]}, no longer a registered object')
        start = (track.get('start_checks') or {}).get(limb)
        if start and start.get('verdict') == 'on':
            key = (start['check'], start['hold'], start['seconds'])
            if key not in {(d['candidate'], d['hold'], d['start_seconds']) for d in entry.get('dismissals', [])}:
                at = next((s for s in segments if s['start_seconds'] - tol <= start['seconds'] <= s['end_seconds'] + tol), None)
                if not at or at['state'] != 'on' or at.get('hold_id') != start['hold']:
                    problems.append(
                        f'{start["check"]}: at the first frame ({start["seconds"]}s) the {limb} is measured within '
                        f'{start["hold"]}\'s followed extent plus reach ({start["distance_torso"]} <= '
                        f'{start["reach_torso"]} torso lengths) - a limb that starts on a counted object is a touch, '
                        'and a covered light is expected while it is on it. Start the timeline "on" '
                        f'{start["hold"]}, or dismiss {start["check"]} with a geometric reason_kind.')
        dismissed = {(d['candidate'], d['hold'], d['start_seconds'], d['end_seconds']) for d in entry.get('dismissals', [])}
        for c in track['candidates']:
            if c['limb'] != limb:
                continue
            if (c['candidate'], c['hold'], c['start_seconds'], c['end_seconds']) in dismissed:
                continue
            span = max(c['end_seconds'] - c['start_seconds'], tol)
            covered = any(s['state'] == 'on' and s['hold_id'] in c['near_holds']
                          and min(s['end_seconds'], c['end_seconds']) - max(s['start_seconds'], c['start_seconds'])
                          >= COVER_SHARE * span - tol for s in segments)
            if covered:
                continue
            text = (f'{c["candidate"]} ({c["start_seconds"]}-{c["end_seconds"]}s, still within reach of '
                    f'{"/".join(c["near_holds"])}{", starting position" if c.get("starting_position") else ""}) is '
                    'neither covered by an "on" segment on one of those objects nor dismissed')
            hidden = [s for s in segments if s['state'] == 'not visible'
                      and s['start_seconds'] < c['end_seconds'] and c['start_seconds'] < s['end_seconds']]
            if hidden:
                text += (f'; it falls in your "not visible" segment {hidden[0]["start_seconds"]}-'
                         f'{hidden[0]["end_seconds"]}s, but the pose model measured the limb there - look again '
                         '(workflow_touch_frames with this candidate id) or give a reason in dismissals')
            problems.append(text)
        return problems

    def unmatched_review_touches(self, state):
        """Touches recorded by workflow_touch_review that no limb timeline has on that object at that moment."""
        ledger = state.get('ledger', {})
        verdicts = ledger.get('verdicts', {})
        if not verdicts:
            return []
        track = ledger.get('limb_track') or {}
        tol = self._frame_tolerance(track)
        merged = self._merged(ledger)
        stays = [s for entry in ledger.get('timelines', {}).values() for s in _canonical_segments(entry['segments'], merged)
                 if s['state'] == 'on']
        missing = []
        for event, v in sorted(verdicts.items()):
            if v['decision'] != 'new touch':
                continue
            for t, who in [(v['touch_seconds'], v.get('limb_seen'))] + [(m['touch_seconds'], m.get('limb_seen'))
                                                                     for m in v.get('more_touches', [])]:
                if not any(s['hold_id'] == merged.get(v['hold'], v['hold']) and s['start_seconds'] - tol <= t <= s['end_seconds'] + tol
                           for s in stays):
                    missing.append(f'{event}: {who} on {v["hold"]} at {t}s')
        return missing

    def timeline_tally(self, state):
        ledger = state.get('ledger', {})
        track = ledger.get('limb_track') or {}
        merged = self._merged(ledger)
        counted = self._counted_ids(ledger, merged) if ledger.get('holds') else set()
        timelines = {limb: dict(entry, segments=_canonical_segments(entry['segments'], merged))
                     for limb, entry in ledger.get('timelines', {}).items()}
        touches, short, warnings = timeline_touches(timelines, counted, self._min_stays(track),
                                                    self._frame_tolerance(track))
        per_hold = {h: 0 for h in sorted(counted)}
        per_limb = {limb: 0 for limb in LIMB_NAMES}
        for t in touches:
            per_hold[t['hold']] += 1
            per_limb[t['limb']] += 1
        return dict(touches=touches, per_hold=per_hold, per_limb=per_limb, short_stays_not_counted=short,
                    warnings=warnings)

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
        elif family == 'contact_ledger':
            # bouldering_v9: counted from the limb timelines (the optional touch review is reported alongside).
            tally = self.timeline_tally(state)
            if operation in ('max_on_one', 'max_touches'):
                result = max(tally['per_hold'].values(), default=0)
            elif operation == 'touch_count':
                result = len(tally['touches'])
            else:
                raise ValueError('operation for contact_ledger: touch_count | max_on_one (max_touches is the same)')
            derivation = (derivation + ' | placements per object: ' + json.dumps(tally['per_hold'])
                          + ' | per limb: ' + json.dumps(tally['per_limb'])).strip(' |')
            if state.get('ledger', {}).get('verdicts'):
                derivation += ' | touch review (not used for the count): ' + json.dumps(self.touch_tally(state))
            state['answer'] = dict(value=str(result), operation=operation, labels=labels or [], derivation=derivation)
            self.save(state)
            return dict(answer=str(result), final_line=f'ANSWER: {result}', breakdown=tally,
                        note='End your reply with exactly this final line.')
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
BALL_BEFORE = ('arriving from another player', 'tossed or held by the actor', 'not visible')
PHASES = ('label', 'answer')
TOUCH_DECISIONS = ('new touch', 'continues touch', 'no touch')
# bouldering_v9 limb timelines
LIMB_NAMES = ('left hand', 'right hand', 'left foot', 'right foot')
TIMELINE_STATES = ('on', 'free', 'not visible')
OTHER_SURFACE = 'unlit/other surface'   # "on" something that is not a registered object
VIEW_SLACK = 0.5      # seconds: a segment's view shows a frame this close to its start
COVER_SHARE = 0.5     # an "on" segment covers a placement candidate when it overlaps at least half of its stretch
# bouldering_v10: geometric dismissals
DISMISS_KINDS = ('limb elsewhere', 'on another object', 'other limb', 'in motion')
DISMISS_HELP = ('"limb elsewhere" (the limb end is not at the object\'s circle - the pose point or the label is wrong; '
                'seen: [{seconds, xy}] where it really is, outside the object\'s extent plus reach), "on another '
                'object" (other_hold_id: a registered object, not merged with this one, and seen points nearer to it '
                'than to this one), "other limb" (another limb is measured at this object at the same time - a '
                'left/right label swap), "in motion" (seen at two frames, travelling more than its reach on the wall). '
                'The object\'s light is not a reason: a hand or shoe on a lit object covers its light.')
LIGHT_WORDS = re.compile(r"\b(leds?|lights?|lit|unlit|glow\w*|illuminat\w*|shin(?:e|es|ing)|bright\w*|uncovered|lamps?)\b"
                         r"|\b(?:stays|remains|fully|still|clearly)\s+visible\b"
                         r"|(?:\bnot|n't|\bwithout|\bnever)\s+(?:\w+\s+)?cover\w*", re.IGNORECASE)


def _canonical_segments(segments, merged):
    """Segments with merged registrations named by the kept id (bouldering_v10)."""
    if not merged:
        return segments
    return [dict(s, hold_id=merged.get(s['hold_id'], s['hold_id'])) if s.get('hold_id') in merged else s
            for s in segments]


def timeline_touches(timelines, counted, min_stay=None, tol=1 / 30):
    """Placements on counted objects from limb timelines: (touches, short_stays, warnings).

    Consecutive segments of one limb in the same state on the same object are one stay. Each stay "on" a counted
    object is one placement (a stay starting at 0 - the starting position - included), unless it is shorter than
    that limb's minimum stay (min_stay {limb: seconds}): a reach that touches and leaves is not a placement."""
    touches, short, warnings = [], [], []
    for limb in LIMB_NAMES:
        if limb not in timelines:
            continue
        stays = []
        for s in timelines[limb]['segments']:
            if (stays and stays[-1]['state'] == s['state'] and stays[-1].get('hold_id') == s.get('hold_id')
                    and s['start_seconds'] - stays[-1]['end_seconds'] <= tol):
                stays[-1]['end_seconds'] = s['end_seconds']
            else:
                stays.append(dict(s))
        bound = float((min_stay or {}).get(limb) or 0.0)
        for n, s in enumerate(stays):
            if s['state'] != 'on' or s['hold_id'] not in counted:
                continue
            item = dict(limb=limb, hold=s['hold_id'], start_seconds=s['start_seconds'], end_seconds=s['end_seconds'],
                        starting_position=s['start_seconds'] <= tol, inspection_id=s['inspection_id'])
            if s['end_seconds'] - s['start_seconds'] < bound - tol:
                short.append(dict(item, min_stay_seconds=round(bound, 3)))
            else:
                touches.append(item)
            if n >= 2 and stays[n - 1]['state'] == 'not visible' and stays[n - 2].get('hold_id') == s['hold_id'] \
                    and stays[n - 2]['state'] == 'on':
                warnings.append(f'{limb}: on {s["hold_id"]} before and after the "not visible" stretch '
                                f'{stays[n - 1]["start_seconds"]}-{stays[n - 1]["end_seconds"]}s counts as two '
                                'placements; if the limb stayed on it while hidden, record one "on" segment')
    touches.sort(key=lambda x: (x['start_seconds'], x['limb']))
    return touches, short, warnings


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
