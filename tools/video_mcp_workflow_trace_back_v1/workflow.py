"""Required workflow per question family; the answer is computed from recorded per-event verdicts.

trace_back_v1 (eating_contest_v2 plus) adds the trace_back family: which source (person, cup, player...) an object
seen at a later moment came from. The agent marks the object at that moment, follows it BACKWARD with
video_follow_sheet, checks its identity at every crossing, fork and low-confidence tile in the stretch it relies on,
and names the source from a full-frame view of the moment the object leaves it. The answer is the named source.

eating_contest_v2 (eating_contest_v1 plus): person_events is described as events of one or more particular people
(e.g. how many items one person eats), for things that take a person seconds or longer each; each event is
recorded at the moment it is complete.

eating_contest_v1 (bouldering_v3 plus) adds the person_events family: events by each of several people over time
(e.g. each portion a contestant finishes), counted per person or ordered across people. The agent marks each
person; the tool follows them (people.py) and shows each one's magnified timeline over the whole video and every
native frame around any moment the agent picks; the agent records each event with the frame that shows it and what
shows it; counts and the order across people are computed from that record. Nothing proposes or filters moments.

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
from pathlib import Path

FAMILIES = {
    'quick_events': 'counts, signed sums or ratios of brief actions or events (page turns, strokes, hits, '
                    'throws, moves, steps, passes, goals)',
    'subject_at_end': 'rank, position or state of ONE particular subject at a later moment',
    'distinct_entities': 'how many DIFFERENT people or objects do something or meet a condition',
    'contact_ledger': 'touches of a person\'s hands or feet on fixed objects (e.g. climbing holds): how many in '
                      'total, or the most on any one object',
    'person_events': 'events of one or more particular people over time that take a person seconds or longer each '
                     '(e.g. items a person eats or finishes, portions each contestant completes): how many for a '
                     'person, or the order of events across people',
    'trace_back': 'which source (person, player, cup...) an object seen at a later moment came from, e.g. who '
                  'kicked the ball that ends in the bin: the object is followed backward from that moment',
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
        if family and state['family'] not in (family if isinstance(family, tuple) else (family,)):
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
        'contact_ledger': ('The camera may move, so an object is not where it was a moment ago. A hand or foot on a '
                           'lit object may hide all, part or none of its light: judge contact by comparing the '
                           'inset\'s clear view of the object with the current one - a limb covering part of the '
                           'object\'s body is on it, whether or not the light still shows. Mark every '
                           'object once where it is clear; the tool follows them through the camera\'s motion and '
                           'proposes every moment a hand or foot comes within reach of one. Decide each proposal '
                           'from its drawn frames: a new touch, the same touch continuing, or no touch; a row in '
                           'which a second limb is also placed on the object records that as another touch. The '
                           'answer is counted from those decisions.'),
        'person_events': ('Each person\'s events are read from that person\'s own magnified timeline over the whole '
                          'video, page by page. A sign that an event happened can last only a fraction of a second '
                          'and fall between timeline samples, so wherever the timeline suggests a change, view every '
                          'native frame there. Record each event at the moment it is complete, citing a frame that shows it complete: for something eaten or used up, when it is gone (an empty mouth or hand, the next one taken), not when it is picked up, started or bitten. Record each event with the frame that shows it and what '
                          'in that frame shows it; counts per person and the order across people are computed from '
                          'the record.'),
        'trace_back': ('Look-alikes fly, cross and swap. Mark the object where its end state is clear, follow it '
                       'BACKWARD to where it leaves its source, check its identity wherever the follow is uncertain '
                       '(crossings, forks, low-confidence tiles) against the features you recorded, and name the '
                       'source from a full-frame view of that moment. A follow that jumps to a look-alike carries '
                       'the wrong object back: re-seed on the right one and follow again.'),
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
        if family == 'person_events':  # each person's timeline covers the whole video instead
            ledger = state.get('people_ledger', {})
            seen = ledger.get('timeline_seen', {})
            pages = ledger.get('timeline_pages')
            unseen = {p: sorted(set(range(pages)) - set(seen.get(p, []))) for p in ledger.get('people', {})} if pages else {}
            steps = [
                dict(step='people', done=bool(ledger.get('people')),
                     do='workflow_people: every person the question is about, each with an anchor point on a view'),
                dict(step='timeline', done=bool(pages) and not any(unseen.values()),
                     do='workflow_person_timeline, every page for every person'
                        + (f' (pages not yet seen: {json.dumps({p: u for p, u in unseen.items() if u})[:300]})'
                           if pages and any(unseen.values()) else '')),
                dict(step='events', done='events' in ledger,
                     do='workflow_person_events: every event of every person, each with a workflow_person_frames view '
                        'showing it (an empty list when there are none)'),
            ]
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
            rows = ledger.get('rows', [])
            shown = ledger.get('views', {})
            pages = ledger.get('follow_pages')
            seen_pages = set(ledger.get('follow_seen', []))
            steps += [
                dict(step='holds', done=bool(ledger.get('holds')),
                     do='workflow_holds: every object of the kind asked about (e.g. every lit hold) with an anchor '
                        '(a time and its point in source pixels) on a view showing it clearly'),
                dict(step='follow', done=pages is not None and seen_pages >= set(range(pages)),
                     do='workflow_hold_follow, every page: the objects followed through the camera\'s motion; add an '
                        'anchor with workflow_holds where a circle has drifted off its object'
                        + (f' (pages not yet seen: {sorted(set(range(pages)) - seen_pages)})' if pages else '')),
                dict(step='candidates', done=bool(ledger.get('candidates_done')),
                     do='workflow_touch_candidates after the last change of holds (add touches it missed as extra)'),
                dict(step='touch_frames', done=bool(rows) and all(r['event'] in shown.values() for r in rows),
                     do='workflow_touch_frames for every candidate row'
                        + (f' (not yet shown: {", ".join(r["event"] for r in rows if r["event"] not in shown.values())[:300]})'
                           if rows else '')),
                dict(step='review', done=bool(rows) and all(r['event'] in ledger.get('verdicts', {}) for r in rows),
                     do='workflow_touch_review: one verdict per row - new touch, continues an earlier touch, or no touch'),
            ]
        elif family == 'trace_back':
            steps += [
                dict(step='target', done=bool(state.get('subject')),
                     do='workflow_target: the object at the moment the question is about (e.g. in the bin), its '
                        'features, the time and point, citing a magnified view'),
                dict(step='follow', done=bool(self.follow_summaries()),
                     do='video_follow_sheet seeded on the object at that moment and running BACK to the start '
                        '(fps 10 or more for fast objects; re-seed after any lost or switched stretch), every page'),
                dict(step='origin', done=bool(state.get('origin')),
                     do='workflow_origin_view around the moment the object leaves its source, then workflow_origin: '
                        'that moment and the source named from the full-frame view; every crossing, fork and '
                        'low-confidence tile between it and the target needs workflow_identity_check'),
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
            saved[hid] = dict(appearance=str(h['appearance']).strip(), anchors=anchors)
        verdicts = state.get('ledger', {}).get('verdicts')
        if verdicts:
            raise ValueError('Touches were already reviewed; call workflow_start again to change the holds')
        state['ledger'] = dict(holds=saved)
        self.save(state)
        return dict(holds=sorted(saved), next='workflow_hold_follow, every page')

    # -- person events ------------------------------------------------------------------------
    def set_people(self, video_path, people):
        """people: [{person_id, appearance, anchors: [{seconds, xy, inspection_id}]}] - replaces the list."""
        self._locked()
        state = self._state('person_events')
        video = self._video(video_path)
        elapsed = video['elapsed']
        if not isinstance(people, list) or not people:
            raise ValueError('people: a non-empty list of {person_id, appearance, anchors}')
        saved = {}
        for h in people:
            pid = str(h.get('person_id') or '').strip()
            if not pid or len(pid) > 12 or pid in saved:
                raise ValueError('person_id: a short unique name per person, e.g. left')
            if len(str(h.get('appearance') or '').strip()) < 5:
                raise ValueError(f'{pid}: appearance (clothing, hair, where they are)')
            anchors = []
            for a in h.get('anchors') or []:
                frame = min(range(len(elapsed)), key=lambda i: abs(elapsed[i] - float(a['seconds'])))
                x, y = (float(v) for v in a['xy'])
                if not (0 <= x < video['width'] and 0 <= y < video['height']):
                    raise ValueError(f'{pid}: anchor xy outside the frame')
                inspection = self._inspection(a.get('inspection_id'))
                if not any(abs(f['seconds'] - elapsed[frame]) <= 0.1 for f in inspection['frames']):
                    raise ValueError(f'{pid}: the anchor\'s inspection_id must show the frame at {a["seconds"]}s')
                anchors.append(dict(frame=frame, xy=[x, y], inspection_id=a['inspection_id']))
            if not anchors:
                raise ValueError(f'{pid}: at least one anchor (a point on the person)')
            saved[pid] = dict(appearance=str(h['appearance']).strip(), anchors=anchors)
        if 'events' in state.get('people_ledger', {}):
            raise ValueError('Events were already recorded; call workflow_start again to change the people')
        state['people_ledger'] = dict(people=saved)
        self.save(state)
        return dict(people=sorted(saved), next='workflow_person_timeline, every page for every person')

    def person_crops(self, video_path):
        import people as P
        ledger = self._state('person_events').get('people_ledger', {})
        if not ledger.get('people'):
            raise ValueError('Call workflow_people first')
        video = self._video(video_path)
        paths = P.follow(P.poses(self.workspace, video),
                         {k: [dict(frame=a['frame'], xy=a['xy']) for a in v['anchors']] for k, v in ledger['people'].items()})
        return {k: P.crop_boxes(path, video['width'], video['height']) for k, path in paths.items()}

    def record_timeline_page(self, person, page, pages, inspection_id):
        state = self._state('person_events')
        ledger = state['people_ledger']
        ledger['timeline_pages'] = pages
        seen = ledger.setdefault('timeline_seen', {}).setdefault(person, [])
        if page not in seen:
            seen.append(page)
        ledger.setdefault('views', {})[inspection_id] = dict(person=person, kind='timeline')
        self.save(state)

    def record_person_view(self, inspection_id, person):
        state = self._state('person_events')
        state['people_ledger'].setdefault('views', {})[inspection_id] = dict(person=person, kind='frames')
        self.save(state)

    def person_events(self, video_path, events, revision_reason=''):
        """events: [{person, seconds, inspection_id, cue, note}] - the whole record (replaces the previous one)."""
        self._locked()
        state = self._state('person_events')
        ledger = state.get('people_ledger', {})
        if not ledger.get('people'):
            raise ValueError('Call workflow_people first')
        if not isinstance(events, list):
            raise ValueError('events: a list of {person, seconds, inspection_id, cue, note} ([] if there are none)')
        if 'events' in ledger and len(str(revision_reason).strip()) < 10:
            raise ValueError('Events were already recorded; give revision_reason to replace the record')
        views = ledger.get('views', {})
        saved = []
        for n, e in enumerate(events):
            person = e.get('person')
            if person not in ledger['people']:
                raise ValueError(f'events[{n}]: person one of {sorted(ledger["people"])}')
            try:
                seconds = float(e.get('seconds'))
            except (TypeError, ValueError):
                raise ValueError(f'events[{n}]: seconds')
            iid = e.get('inspection_id')
            if views.get(iid) != dict(person=person, kind='frames'):
                raise ValueError(f'events[{n}]: cite a workflow_person_frames view of {person}')
            if not any(abs(f['seconds'] - seconds) <= 0.05 for f in self._inspections()[iid]['frames']):
                raise ValueError(f'events[{n}]: seconds must be a frame of the cited view that shows the event')
            cue, note = str(e.get('cue') or '').strip(), str(e.get('note') or '').strip()
            if len(cue) < 5 or len(note) < 10:
                raise ValueError(f'events[{n}]: cue (what in that frame shows the event) and note (what happens around it)')
            saved.append(dict(person=person, seconds=round(seconds, 3), inspection_id=iid, cue=cue, note=note))
        times = {}
        for e in sorted(saved, key=lambda e: e['seconds']):
            if e['person'] in times and e['seconds'] - times[e['person']] < 0.5:
                raise ValueError(f'{e["person"]}: two events {times[e["person"]]}s and {e["seconds"]}s are the same moment')
            times[e['person']] = e['seconds']
        ledger['events'] = saved
        if revision_reason:
            ledger.setdefault('revisions', []).append(str(revision_reason).strip())
        self.save(state)
        tally = {p: sum(e['person'] == p for e in saved) for p in ledger['people']}
        return dict(events_per_person=tally, order=[e['person'] for e in sorted(saved, key=lambda e: e['seconds'])])

    def hold_anchor_frames(self, hold):
        return [a['frame'] for a in self._state('contact_ledger')['ledger']['holds'][hold]['anchors']]

    def hold_positions(self, video_path):
        import holds as H
        state = self._state('contact_ledger')
        ledger = state.get('ledger', {})
        if not ledger.get('holds'):
            raise ValueError('Call workflow_holds first')
        return H.follow(self.workspace, self._video(video_path),
                        {k: [dict(frame=a['frame'], xy=a['xy']) for a in v['anchors']] for k, v in ledger['holds'].items()})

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
        found = H.candidates(video, self.hold_positions(video_path), H.limbs(self.workspace, video))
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
        ledger['rows'] = [dict(c, event=f'T{n + 1:02d}') for n, c in enumerate(found)]
        ledger['candidates_done'] = True
        ledger['views'] = {}
        self.save(state)
        return dict(rows=ledger['rows'], note='Each row: a limb end came within reach of a followed object. Show '
                    'every row with workflow_touch_frames and decide it with workflow_touch_review.')

    def touch_window(self, video_path, event, center_seconds=None, count=12):
        """Frames for a row: every native frame around center (default the closest approach), or, for a long
        row, frames spread over it."""
        state = self._state('contact_ledger')
        row = next((r for r in state.get('ledger', {}).get('rows', []) if r['event'] == event), None)
        if row is None:
            raise ValueError(f'{event!r}: not a row from workflow_touch_candidates')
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
        state['ledger']['views'][inspection_id] = event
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
            note = str(v.get('note') or '').strip()
            if len(note) < 10:
                raise ValueError(f'{event}: note - what the frames show the limb doing at the circled object')
            entry = dict(decision=decision, inspection_id=iid, note=note, hold=rows[event]['hold'], limb=rows[event]['limb'])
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
        state = self._state(('subject_at_end', 'trace_back'))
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
        if state.get('family') not in ('subject_at_end', 'trace_back'):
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
        state = self._state(('subject_at_end', 'trace_back'))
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

    # -- trace back --------------------------------------------------------------------------
    LOW_MATCH = 0.5  # follow_sheet's flag threshold: a tile below it is uncertain

    def _sheet_tiles(self, sheet_id):
        """Every viewed tile of a follow run: (seconds, frame_index, centre or None, match or None)."""
        stored = self.follow_summaries()[sheet_id]
        inspections = self._inspections()
        tiles = []
        for iid in stored['pages_viewed'].values():
            for f in inspections.get(iid, {}).get('frames', []):
                roi = f.get('roi')
                centre = None if not roi else ((roi[0] + roi[2]) / 2, (roi[1] + roi[3]) / 2)
                tiles.append((f['seconds'], f['frame_index'], centre, f.get('match')))
        return sorted(tiles)

    def origin_frames(self, follow_inspection_id, center_seconds, count=8):
        """The follow run's tiles nearest center_seconds that have a position: [(frame_index, seconds, centre)]."""
        sheet_id = self._sheet_of(follow_inspection_id)
        tiles = [t for t in self._sheet_tiles(sheet_id) if t[2] is not None]
        if not tiles:
            raise ValueError('That follow run has no positioned tiles')
        tiles.sort(key=lambda t: abs(t[0] - float(center_seconds)))
        return sheet_id, sorted((t[1], t[0], t[2]) for t in tiles[:count])

    def record_origin_view(self, inspection_id, sheet_id):
        state = self._state('trace_back')
        state.setdefault('origin_views', {})[inspection_id] = sheet_id
        self.save(state)

    def origin(self, video_path, origin_seconds, source, identification, origin_view_id, follow_inspection_ids):
        state = self._state('trace_back')
        target = state.get('subject')
        if not target:
            raise ValueError('Record workflow_target first')
        sheet_of_view = state.get('origin_views', {}).get(origin_view_id)
        if sheet_of_view is None:
            raise ValueError('origin_view_id: a workflow_origin_view showing the moment the object leaves its source')
        frames = self._inspections()[origin_view_id]['frames']
        if not any(abs(f['seconds'] - float(origin_seconds)) <= 0.05 for f in frames):
            raise ValueError('origin_seconds: a frame of the cited origin view')
        if len(str(source).strip()) < 3 or len(str(identification).strip()) < 15:
            raise ValueError('source: who or what the object leaves (as you would answer); identification: what in '
                             'the full-frame view shows it (the label, position, clothing...)')
        sheets = []
        for iid in follow_inspection_ids:
            sheet_id = self._sheet_of(iid)
            if sheet_id not in sheets:
                sheets.append(sheet_id)
        if sheet_of_view not in sheets:
            raise ValueError('follow_inspection_ids must include the follow run the origin view was drawn from')
        summaries = self.follow_summaries()
        checks = state.get('identity_checks', [])
        start, end = float(origin_seconds), target['seed_seconds']
        missing = []
        for sheet_id in sheets:
            stored = summaries[sheet_id]
            unseen = [p for p in range(stored['pages']) if str(p) not in stored['pages_viewed']]
            if unseen:
                raise ValueError(f'Follow sheet {sheet_id}: view every page (missing pages {unseen})')
            for t, _, centre, match in self._sheet_tiles(sheet_id):
                if start - 0.05 <= t <= end and centre is not None and match is not None and match < self.LOW_MATCH \
                        and not any(c['sheet_id'] == sheet_id and abs(c['at_seconds'] - t) <= 0.35 for c in checks):
                    missing.append(f'sheet {sheet_id} low-confidence tile at {t:.2f}s')
            for item in list(stored.get('crossings', [])) + list(stored.get('forks', [])):
                t = float(item['seconds'])
                if start <= t <= end and not any(c['sheet_id'] == sheet_id and abs(c['at_seconds'] - t) <= 1.0
                                                 for c in checks):
                    missing.append(f'sheet {sheet_id} crossing/fork at {t:.2f}s')
            broken = [c['at_seconds'] for c in checks if c['sheet_id'] == sheet_id and c['verdict'] != 'same'
                      and start <= c['at_seconds'] <= end]
            if broken and sheet_id == sheet_of_view:
                raise ValueError(f'Sheet {sheet_id} lost the object at {max(broken):.2f}s (identity check not "same"): '
                                 're-seed on the object there and follow it back again')
        if missing:
            raise ValueError('Check identity first (workflow_identity_check, against the target\'s features) at: '
                             + ', '.join(missing[:10]))
        used = state.setdefault('follow_used', [])
        used.extend(i for i in sheets if i not in used)
        state['origin'] = dict(origin_seconds=float(origin_seconds), source=str(source).strip(),
                               identification=str(identification).strip(), origin_view_id=origin_view_id,
                               follow_inspection_ids=follow_inspection_ids)
        self.save(state)
        return dict(recorded=True, source=state['origin']['source'], steps=self.steps(state))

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
            tally = self.touch_tally(state)
            if operation == 'max_touches':
                result = max(tally.values(), default=0)
            elif operation == 'touch_count':
                result = sum(tally.values())
            else:
                raise ValueError('operation for contact_ledger: max_touches | touch_count')
            derivation = (derivation + ' | touches per object: ' + json.dumps(tally)).strip(' |')
        elif family == 'person_events':
            ledger = state['people_ledger']
            events = sorted(ledger['events'], key=lambda e: e['seconds'])
            tally = {p: sum(e['person'] == p for e in events) for p in ledger['people']}
            order = [e['person'] for e in events]
            if operation == 'person_count':
                if not labels or len(labels) != 1 or labels[0] not in tally:
                    raise ValueError(f'labels: [one person id] from {sorted(tally)}')
                result = tally[labels[0]]
            elif operation == 'total':
                result = len(events)
            elif operation == 'order_option':
                if list(labels or []) != order:
                    raise ValueError(f'labels must be the recorded order of events, {order}: give the person id of '
                                     'each entry of the chosen option in turn (and value = that option\'s letter); an '
                                     'option that lists a different order does not match the record')
                if not str(value or '').strip():
                    raise ValueError('value: the letter of the option whose order matches the record')
                result = str(value).strip()
            else:
                raise ValueError('operation for person_events: person_count (labels [person]) | total | order_option')
            derivation = (derivation + ' | events per person: ' + json.dumps(tally) + ' | order: ' + json.dumps(order)).strip(' |')
        elif family == 'trace_back':
            source = state['origin']['source']
            if operation == 'source':
                result = source
            elif operation == 'option':
                if not str(value or '').strip():
                    raise ValueError('value: the letter of the option that names the recorded source')
                if source.lower() not in str(derivation).lower():
                    raise ValueError(f'derivation: quote the recorded source ("{source}") and say which option names it')
                result = str(value).strip()
            else:
                raise ValueError('operation for trace_back: source (the recorded source) | option (value: the letter '
                                 'naming it, derivation quoting the source)')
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
