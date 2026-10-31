"""Merge cache snapshots into one entry per model revision / checkpoint (one-off migration).

Every session used to publish its own snapshot. Research entries are merged per model
revision (union of documents and cited facts, newest research date); a profile is kept
only if every snapshot already carries the same one, otherwise backfill_model_profiles.py
writes it from the merged documents. Download entries are merged per checkpoint (its
weight files), integrations and failed attempts keep the newest recipe per checkpoint,
and an attempt is dropped once a verified recipe exists. Ratings are untouched.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/video_mcp_probe'))
sys.path.insert(0, str(ROOT / 'tools/video_mcp_v2'))
from model_library import (Library, RECIPE_KINDS, checkpoint_weights, merge_recipes,  # noqa: E402
                           merge_research, recipe_key, research_key)


def entries(library):
    for path in sorted((library.root / 'entries').glob('*.json')):
        try:
            yield library.read(path.stem)
        except (ValueError, OSError, KeyError):
            continue


def groups(library):
    found = defaultdict(list)
    for value in entries(library):
        if value['payload']['kind'] == 'research':
            found[research_key(value['payload'])].append(value)
    return found


def consolidate_recipes(library, dry_run=False):
    found, verified = defaultdict(list), set()
    for value in entries(library):
        payload = value['payload']
        if payload['kind'] in RECIPE_KINDS:
            found[recipe_key(payload)].append(value)
            if payload['kind'] == 'integration':
                verified.add(research_key(payload) + (checkpoint_weights(payload),))
    rows = []
    for key, values in sorted(found.items()):
        model = values[0]['payload']['repository']['repo_id']
        if key[0] == 'integration_attempt' and key[1:] in verified:
            rows.append(dict(kind=key[0], model=model, merged=len(values), result='dropped: verified recipe exists'))
            if not dry_run:
                _drop(library, values)
            continue
        if len(values) < 2:
            continue
        payload = merge_recipes(values)
        row = dict(kind=key[0], model=model, merged=len(values), result='1 entry')
        if not dry_run:
            row['entry_id'] = library.publish(payload, dict(stage='consolidation',
                merged_entries=[v['entry_id'] for v in values]), supersedes=[v['entry_id'] for v in values])
        rows.append(row)
    return rows


def _drop(library, values):
    """Remove attempts made obsolete by a verified recipe for the same checkpoint."""
    from model_library import read_json, write_json, write_catalog
    with library.locked():
        index = read_json(library.root / 'index.json')
        for v in values:
            index['entries'].pop(v['entry_id'], None)
            (library.root / 'entries' / f"{v['entry_id']}.json").unlink(missing_ok=True)
        write_json(library.root / 'index.json', index)
        write_catalog(library)


def consolidate(library, dry_run=False):
    rows = []
    for key, values in sorted(groups(library).items()):
        if len(values) < 2:
            continue
        profiles = [v['payload']['facts'].get('profile') for v in values]
        shared = profiles[0] if profiles[0] and all(p == profiles[0] for p in profiles) else None
        payload = merge_research(values, profile=shared)
        row = dict(model=values[0]['payload']['repository']['repo_id'], revision=key[2], merged=len(values),
                   documents=len(payload['documents']), profile_kept=bool(shared))
        if not dry_run:
            row['entry_id'] = library.publish(payload, dict(stage='consolidation',
                merged_entries=[v['entry_id'] for v in values]), supersedes=[v['entry_id'] for v in values])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'scripts/evaluation/results/research_cache/training')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    library = Library(args.cache, max_age_days=365)
    rows = consolidate(library, args.dry_run)
    for row in rows:
        print(f"research {row['model']}: {row['merged']} snapshots -> 1 entry ({row['documents']} documents, "
              f"profile {'kept' if row['profile_kept'] else 'to backfill'})")
    recipes = consolidate_recipes(library, args.dry_run)
    for row in recipes:
        print(f"{row['kind']} {row['model']}: {row['merged']} entries -> {row['result']}")
    kinds = defaultdict(int)
    for value in entries(library):
        kinds[value['payload']['kind']] += 1
    print(f"{len(rows)} research and {len(recipes)} recipe groups consolidated; entries now {dict(kinds)}"
          + (' (dry run: nothing written)' if args.dry_run else ''))


if __name__ == '__main__':
    main()
