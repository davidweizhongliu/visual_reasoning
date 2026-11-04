"""Custom measurement recipes in the research cache (<VR_RESEARCH_CACHE>/custom_recipes/): a validated script
with its measurement spec, named per-video parameters and validation history. Separate from entries/, so the
model-library readers are unaffected. A recipe is evidence that an approach worked on similar footage, never an
output: every reuse reruns and revalidates it on the new video. No question text, answers or grades are stored."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re

SPEC_FIELDS = ('what', 'inputs', 'parameters', 'output_schema', 'validation_plan', 'specialists')


def root_dir(environ=None):
    environ = os.environ if environ is None else environ
    cache = environ.get('VR_RESEARCH_CACHE')
    return Path(cache) / 'custom_recipes' if cache else None


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'recipes.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')
    tmp.replace(path)


def _read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def spec_text(spec):
    return ' '.join(str(spec.get(k, '')) for k in SPEC_FIELDS)


def recipe_id(spec, code):
    return 'C' + hashlib.sha256((spec_text(spec) + '\0' + code).encode()).hexdigest()[:23]


def footage_profile(info):
    return {k: info.get(k) for k in ('width', 'height', 'fps', 'frame_count')}


def publish(root, spec, code, params, verdict_record, info, reused_from=None):
    """Store a validated (useful/uncertain) recipe, or add this validation to an existing identical recipe."""
    if verdict_record['verdict'] not in {'useful', 'uncertain'}:
        raise ValueError('Only validated measurements become recipes; record failures with publish_attempt')
    rid = recipe_id(spec, code)
    rating = dict(verdict=verdict_record['verdict'], footage=footage_profile(info),
                  transformation_tests=[{k: t.get(k) for k in ('transform', 'relation', 'passed')}
                                        for t in verdict_record.get('transformation_tests', [])],
                  limitations=verdict_record.get('limitations', ''),
                  params=params, validated_at=datetime.now(timezone.utc).isoformat())
    with locked(root):
        path = root / f'{rid}.json'
        value = _read(path) or dict(recipe_id=rid, spec={k: spec.get(k) for k in SPEC_FIELDS},
                                    tool=verdict_record.get('tool'),
                                    code=code, code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                                    default_params=params, created_at=rating['validated_at'],
                                    reused_from=reused_from, ratings=[])
        value['ratings'].append(rating)
        _write(path, value)
        index = _read(root / 'index.json', {'recipes': {}})
        index['recipes'][rid] = dict(what=spec.get('what'), ratings=_counts(value['ratings']),
                                     updated_at=rating['validated_at'])
        _write(root / 'index.json', index)
    return rid


def publish_attempt(root, spec, reason, info):
    """A failed build: kept so later research sees the approach was tried; never offered as a tool."""
    with locked(root):
        folder = root / 'attempts'; folder.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256((spec_text(spec) + reason).encode()).hexdigest()[:20]
        _write(folder / f'{key}.json', dict(spec={k: spec.get(k) for k in SPEC_FIELDS}, reason=str(reason)[:2000],
                                            footage=footage_profile(info),
                                            recorded_at=datetime.now(timezone.utc).isoformat()))
    return key


def _counts(ratings):
    counts = {'useful': 0, 'uncertain': 0}
    for r in ratings:
        counts[r['verdict']] = counts.get(r['verdict'], 0) + 1
    return counts


def _tokens(text):
    return {t for t in re.findall(r'[a-z0-9]+', str(text).lower()) if len(t) > 2}


def search(root, query, limit=8):
    """Recipes ranked by word overlap between the query and their spec; with validation counts and footage."""
    if root is None or not (root / 'index.json').is_file():
        return []
    wanted = _tokens(query)
    found = []
    for path in sorted(root.glob('C*.json')):
        value = _read(path)
        score = len(wanted & _tokens(spec_text(value['spec'])))
        if score:
            found.append((score, value))
    found.sort(key=lambda x: (-x[0], x[1]['recipe_id']))
    return [dict(recipe_id=v['recipe_id'], spec=v['spec'], ratings=_counts(v['ratings']),
                 footage=[r['footage'] for r in v['ratings'][-5:]], match=score) for score, v in found[:limit]]


def attempts(root, query, limit=5):
    if root is None or not (root / 'attempts').is_dir():
        return []
    wanted = _tokens(query)
    rows = [(_read(p), p) for p in sorted((root / 'attempts').glob('*.json'))]
    scored = sorted(((len(wanted & _tokens(spec_text(v['spec']))), v) for v, _ in rows), key=lambda x: -x[0])
    return [dict(spec=v['spec'], reason=v['reason'], footage=v['footage']) for s, v in scored[:limit] if s]


def load(root, rid):
    if root is None or not re.fullmatch(r'C[0-9a-f]{23}', str(rid)):
        raise ValueError('Unknown recipe_id')
    value = _read(root / f'{rid}.json')
    if not value or hashlib.sha256(value['code'].encode()).hexdigest() != value['code_sha256']:
        raise ValueError('Recipe missing or failed its integrity check')
    return value
