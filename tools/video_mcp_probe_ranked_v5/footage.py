"""v5 footage labels for the research cache: a footage TYPE (how the video was filmed or produced) plus a short free-text
ACTIVITY ("first_person: graffiti painting").

The fixed types were derived by reviewing every VSTAT video (the development set; 828 local files): one middle frame per
video on labelled contact sheets. Types describe how footage is filmed or produced, never a dataset, task or answer.
Videos per type in that review: synthetic_render 453, tabletop_closeup 128, broadcast_sports 89, recorded_sports 73,
first_person 35, overhead_workspace 19, everyday_scene 12, broadcast_event 10, screen_display 6, composited_overlay 3.
When no type fits, research creates one (create_type), stored in the research cache's footage_types.json so later runs
see it; a created type needs a definition and a reason no existing type fits.

Ratings in the cache are grouped by "type:activity". Lookups match on type first, then on shared activity words.
Entries written before v5 hold a preset word (e.g. "tennis") or "other"; they read as type "unknown" with that activity.

install() patches the shared model_library module in THIS process only (research and inference stages of v5); other
pipelines (v4 and earlier) keep their behaviour.
"""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re

FOOTAGE_TYPES = {
    'synthetic_render': 'Computer-generated or animated scenes (3D renders, simulations, animated instructions); no camera '
                        'filmed real objects.',
    'tabletop_closeup': 'A static or lightly handheld camera close to a table, desk or counter, showing hands and objects '
                        'being handled (front or angled view, including a person standing or seated at the table).',
    'broadcast_sports': 'Produced television or streaming coverage of a sports event: broadcast cameras, cuts and replays, '
                        'score or clock graphics.',
    'recorded_sports': 'Sport or physical activity recorded outside a broadcast: phone, tripod or venue camera at training, '
                       'pickup games, challenges or climbing sessions; usually one continuous camera.',
    'first_person': "A camera worn or held at the actor's own viewpoint (head, chest or hand-held facing forward); the "
                    "actor's hands, arms or tools appear from the bottom of the frame.",
    'overhead_workspace': 'A fixed camera looking straight down at a work surface (packing station, desk, counter) while a '
                          'person works on it.',
    'everyday_scene': 'People, places or activities filmed by a phone or camera (handheld or on a tripod) that are not '
                      'sport, not first-person and not a close-up of a work surface.',
    'broadcast_event': 'Produced coverage of a non-sport competition, show or performance: multiple cameras, an audience, '
                       'timers or other on-screen graphics.',
    'screen_display': 'A screen recording, or footage dominated by a device or game screen being used.',
    'composited_overlay': 'Real footage with computer-generated objects or graphics overlaid as the subject to watch.',
}
LEGACY = 'unknown'          # footage rated before v5: the type was not recorded
NAME = re.compile(r'^[a-z][a-z_]{2,39}$')
REGISTRY = 'footage_types.json'


def _root(env=None):
    from model_library import configured
    library = configured(env)
    return library.root if library is not None else None


def created_types(env=None):
    root = _root(env)
    path = root / REGISTRY if root else None
    if not path or not path.exists():
        return {}
    try:
        return {k: v for k, v in json.loads(path.read_text()).get('types', {}).items() if k not in FOOTAGE_TYPES}
    except (OSError, ValueError):
        return {}


def all_types(env=None):
    """Fixed types and those created by earlier research, each with its definition."""
    return {**{k: dict(definition=v, origin='fixed') for k, v in FOOTAGE_TYPES.items()},
            **{k: dict(definition=v['definition'], origin='created', created_at=v.get('created_at'))
               for k, v in created_types(env).items()}}


def create_type(name, definition, why_no_existing_fits, env=None):
    """Register a new footage type in the research cache; returns its record. Refuses near-duplicates."""
    name = str(name or '').strip()
    if not NAME.fullmatch(name) or len(name.split('_')) > 4 or '__' in name:
        raise ValueError('name: lower-case snake_case, 3-40 letters, at most 4 words (e.g. dashcam_driving)')
    known = all_types(env)
    if name in known:
        raise ValueError(f'{name} already exists: use it')
    words = set(name.split('_'))
    for other in known:
        if words == set(other.split('_')):
            raise ValueError(f'{name} duplicates {other}: use it')
    definition = ' '.join(str(definition or '').split())
    reason = ' '.join(str(why_no_existing_fits or '').split())
    if not 30 <= len(definition) <= 400:
        raise ValueError('definition: 30-400 characters describing how such footage is filmed or produced')
    if len(reason) < 20:
        raise ValueError('why_no_existing_fits: say which existing types come closest and why each does not fit')
    if re.search(r'\d', definition) or re.search(r'\b(question|answer|option)\b', definition, re.I):
        raise ValueError('definition: describe the footage only (no numbers, questions, answers or options)')
    root = _root(env)
    if root is None:
        raise ValueError('No research cache is configured; use the closest existing type')
    root.mkdir(parents=True, exist_ok=True)
    path = root / REGISTRY
    with open(root / (REGISTRY + '.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else dict(types={})
        if name in data['types']:
            raise ValueError(f'{name} already exists: use it')
        record = dict(definition=definition, why_no_existing_fits=reason,
                      created_at=datetime.now(timezone.utc).isoformat())
        data['types'][name] = record
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(data, indent=2)); os.replace(tmp, path)
    return dict(name=name, **record)


def activity_words(text):
    return [w for w in re.sub(r'[^a-z ]+', ' ', str(text or '').casefold()).split() if len(w) > 1][:5]


def legacy_activity(text):
    """Text without a footage type (pre-v5 ratings, or free text): only the matching pre-v5 preset word survives,
    as before, so names, places and other details in free text never reach the cache."""
    from research import DOMAINS
    key = str(text or '').strip().casefold()
    if key in DOMAINS:
        return DOMAINS[key]
    norm = ' ' + re.sub(r'[^a-z0-9]+', ' ', key) + ' '
    for _, term in sorted(DOMAINS.items(), key=lambda kv: -len(kv[1])):
        if term and f' {term} ' in norm:
            return term
    return ''


def parse(label, env=None):
    """'type: activity' -> (type, activity words). Text without a known type -> (unknown, its pre-v5 preset word)."""
    text = str(label or '').strip()
    head, sep, tail = text.partition(':')
    head = head.strip().casefold()
    if sep and (head == LEGACY or head in all_types(env)):   # idempotent on labels already in this form
        return head, ' '.join(activity_words(tail))
    return LEGACY, legacy_activity(text)


def coarse_domain(label, env=None):
    """v5 replacement for model_library.coarse_domain: 'type:activity' (no names, numbers or punctuation)."""
    kind, activity = parse(label, env)
    return f'{kind}:{activity}'


def check_domain(label, env=None):
    """Research's video_assessment.domain must be '<footage type>: <activity>' with a known type."""
    text = str(label or '').strip()
    head, sep, tail = text.partition(':')
    if not sep:
        raise ValueError('video_assessment.domain: write "<footage type>: <activity>", e.g. "first_person: wall '
                         'painting"; footage types are listed in probe_catalog.footage_types')
    if head.strip() not in all_types(env):
        raise ValueError(f'video_assessment.domain: unknown footage type {head.strip()!r}. Use one from '
                         'probe_catalog.footage_types, or create one with footage_type_create if none fits')
    words = activity_words(tail)
    if not words or len(tail.split()) > 5 or re.search(r'[\dA-Z]', tail):
        raise ValueError('video_assessment.domain: the activity is 1-5 plain lower-case words, no numbers or names '
                         '(e.g. "wall painting", "packing orders")')


def match(wanted, rated):
    """How a rating's footage relates to the footage now being researched: same_type_and_activity, same_type,
    same_activity or None."""
    wt, _, wa = wanted.partition(':'); rt, _, ra = rated.partition(':')
    shared = set(wa.split()) & set(ra.split())
    if wt == rt and wt != LEGACY:
        return 'same_type_and_activity' if shared else 'same_type'
    return 'same_activity' if shared else None


def install():
    """Use v5 footage labels in this process's model_library (research lookups and published ratings)."""
    import model_library
    if getattr(model_library, '_v5_footage', False):
        return
    original = model_library.capability_models
    model_library.coarse_domain = coarse_domain

    def capability_models(library, capability, domain=''):
        rows = original(library, capability, domain)
        wanted = coarse_domain(domain) if domain else None
        order = ('same_type_and_activity', 'same_type', 'same_activity')
        for r in rows:
            grouped = {k: {} for k in order}
            for rated, counts in (r.get('ratings') or {}).items():
                kind = match(wanted, coarse_domain(rated)) if wanted else None
                if kind:
                    for verdict, n in counts.items():
                        grouped[kind][verdict] = grouped[kind].get(verdict, 0) + n
            r['matching_domain_ratings'] = {k: v for k, v in grouped.items() if v} if wanted else None
        def useful(r):
            m = r['matching_domain_ratings'] or {}
            return tuple(-(m.get(k) or {}).get('useful', 0) for k in order)
        rows.sort(key=lambda r: (useful(r), not r['working_recipe'],
                                 -sum(c.get('useful', 0) for c in r['ratings'].values()), r['model']))
        return rows

    model_library.capability_models = capability_models
    model_library._v5_footage = True
