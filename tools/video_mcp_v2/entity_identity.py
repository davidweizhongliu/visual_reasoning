"""Conditional entity accounting. Pure local bookkeeping; no inference or job calls.

Entity IDs are provisional hypotheses. Equality is transitive; inequality is not.
For uncertain groups, a witnessed clique supplies a conservative distinct subtotal,
not the best answer. It never forces an estimate to the lower bound.
"""
from itertools import combinations


def uses_entities(state):
    contract = state.get('contract') or {}
    return contract.get('task_kind') == 'count' and contract.get('count_unit') == 'entities'


def identity_count(state, event_ids=None):
    entities = state.get('entities', {})
    parent = {key: key for key in entities}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    links = list(state.get('identity_links', {}).values())
    for link in links:
        a, b = link['entity_ids']
        if a not in parent or b not in parent:
            raise ValueError('Identity link references an unknown entity')
        if link['relation'] == 'same':
            ra, rb = sorted([root(a), root(b)])
            parent[rb] = ra
    different = set()
    for link in links:
        a, b = map(root, link['entity_ids'])
        if link['relation'] == 'different':
            if a == b:
                raise ValueError('Conflicting same/different identity evidence; revise the incorrect link')
            different.add(tuple(sorted([a, b])))
    events = state['events']
    ids = event_ids if event_ids is not None else [key for key, row in events.items() if row['decision'] == 'include']
    if len(set(ids)) != len(ids) or any(key not in events or events[key]['decision'] != 'include' for key in ids):
        raise ValueError('Use distinct included event IDs')
    groups = {}
    missing = []
    for key in ids:
        entity = events[key].get('entity_id')
        if entity not in entities:
            missing.append(key)
        else:
            groups.setdefault(root(entity), []).append(key)
    active = sorted(groups)
    unresolved = []
    unresolved_count = 0
    for a, b in combinations(active, 2):
        if (a, b) not in different:
            unresolved_count += 1
            if len(unresolved) < 24:
                unresolved.append([a, b])
    # A greedy clique is a valid lower bound, even when not a maximum clique.
    # Do not mislabel it an exact minimum or demand all-pairs model calls.
    witness = []
    for a in sorted(active, key=lambda a: (-sum(tuple(sorted([a,b])) in different for b in active if b != a), a)):
        if all(tuple(sorted([a,b])) in different for b in witness):
            witness.append(a)
    active_members = {key for key in entities if root(key) in groups}
    refs = {oid for key in active_members for oid in entities[key]['observation_ids']}
    for link in links:
        if any(key in active_members for key in link['entity_ids']):
            refs.update(link['observation_ids'])
    target = None
    if unresolved:
        pair = unresolved[0]
        rows = [events[key] for entity in pair for key in groups[entity]]
        check = 'Compare the actors across these event windows: same entity or different? Inspect continuity only if it can change the distinct count.'
        for link in links:
            if sorted(root(key) for key in link['entity_ids']) == pair and link.get('next_check'):
                check = link['next_check']
                break
        target = dict(event_id=groups[pair[0]][0], entity_ids=pair,
                      event_ids=[row['event_id'] for row in rows],
                      frame_interval=[min(row['start_frame'] for row in rows), max(row['end_frame'] for row in rows)],
                      next_check=check, alternative='The two event actors may be the same entity; positions and roles can change.')
    return dict(count_unit='entities', groups=groups,
                established_distinct_subtotal=len(witness), distinct_witness=witness,
                provisional_entity_count=len(groups), unresolved_pair_count=unresolved_count,
                unresolved_pairs=unresolved, unassigned_event_ids=missing,
                observation_ids=sorted(refs), next_check=target)
