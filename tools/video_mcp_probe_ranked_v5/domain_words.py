"""v5 cache grouping: model ratings are keyed by the meaningful words of research's free-text domain (e.g.
"broadcast indoor volleyball") instead of a fixed preset list, and a lookup counts a past rating as matching when it
shares words with the current footage.

Research is asked to write the domain in lower-case generic words. Video-specific details are dropped so they never
reach the cache: numbers, all-caps abbreviations (league or channel names), every capitalised word (names of people,
places, teams, events), filler words, and words of one or two letters. At most six words are kept. Keys from before v5 are preset names (e.g. "indoor_volleyball",
"other") and read as their words.

install() patches the shared model_library in THIS process only (v5 research and inference); other pipelines keep the
preset buckets.
"""
import re

MAX_WORDS = 6
FILLER = {'the', 'and', 'with', 'from', 'for', 'into', 'onto', 'over', 'under', 'between', 'during', 'while', 'its',
          'his', 'her', 'their', 'this', 'that', 'other', 'general', 'unknown', 'video', 'videos', 'footage', 'clip',
          'clips', 'scene', 'scenes', 'shot', 'shots', 'view', 'views', 'some', 'several', 'very', 'mostly', 'mainly'}


def words(label):
    """The kept words of a domain label, in order of first appearance."""
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]*|\d+", str(label or '').replace('_', ' '))
    kept = []
    for i, token in enumerate(tokens):
        if token.isdigit() or any(c.isdigit() for c in token):
            continue
        if len(token) > 1 and token.isupper():            # abbreviations: VNL, ATP, NBC
            continue
        if token[0].isupper():                            # names of people, places, teams, events
            continue
        word = token.casefold().strip("'-")
        if len(word) <= 2 or word in FILLER or word in kept:
            continue
        kept.append(word)
    return kept[:MAX_WORDS]


def coarse_domain(label):
    """v5 replacement for model_library.coarse_domain: the kept words, sorted, as one key ('' when none)."""
    return ' '.join(sorted(words(label)))


def shared(a, b):
    return set(a.split()) & set(b.split()) if a and b else set()


def install():
    """Use word keys in this process's model_library (research lookups and published ratings)."""
    import model_library
    if getattr(model_library, '_v5_domain_words', False):
        return
    original = model_library.capability_models
    model_library.coarse_domain = coarse_domain

    def capability_models(library, capability, domain=''):
        rows = original(library, capability, domain)
        wanted = coarse_domain(domain) if domain else ''
        for r in rows:
            matching = {}
            for rated, counts in (r.get('ratings') or {}).items():
                common = shared(wanted, coarse_domain(rated))
                if common:
                    for verdict, n in counts.items():
                        matching[verdict] = matching.get(verdict, 0) + n
            r['matching_domain_ratings'] = matching if domain else None
            r['matching_note'] = ('ratings on footage that shares words with this domain' if domain else None)
        rows.sort(key=lambda r: (-(r['matching_domain_ratings'] or {}).get('useful', 0), not r['working_recipe'],
                                 -sum(c.get('useful', 0) for c in r['ratings'].values()), r['model']))
        return rows

    model_library.capability_models = capability_models
    model_library._v5_domain_words = True
