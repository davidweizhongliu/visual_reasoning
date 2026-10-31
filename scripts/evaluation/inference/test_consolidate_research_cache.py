"""Consolidation: one research entry per model revision; other entry kinds untouched."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidate_research_cache as consolidate
from test_backfill_model_profiles import entry_payload


def cite(doc, quote):
    return dict(document_id=doc, quote=quote, supports='fixture')


class ConsolidationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.library = consolidate.Library(Path(temp.name), max_age_days=365)

    def snapshot(self, evidence_at, extra=None, **facts):
        payload = entry_payload(extra)
        payload['facts'] = dict(payload['facts'], **facts)
        return self.library.publish(dict(payload, evidence_at=evidence_at), dict(stage='probe'))

    def test_snapshots_merge_into_one_entry_with_the_strongest_cited_facts(self):
        notes = dict(Dnotes=dict(document_id='Dnotes', repository_id='Qrepo', path='NOTES.md', url='https://x/NOTES.md',
                                 content='Weights: ball.pt', sha256='2' * 64))
        old = self.snapshot('2026-10-10T00:00:00+00:00', weights_status='unknown')
        new = self.snapshot('2026-10-20T00:00:00+00:00', notes, weights_status='available',
                            weights_citations=[cite('Dnotes', 'Weights: ball.pt')],
                            benchmarks=[dict(metric='F1', value=0.9)])
        other = self.library.publish(dict(entry_payload(), kind='download', checkpoint='ball.pt'), dict(stage='download'))
        [row] = consolidate.consolidate(self.library)
        self.assertEqual((row['merged'], row['profile_kept']), (2, False))
        index = json.loads((self.library.root / 'index.json').read_text())['entries']
        self.assertEqual(sorted(index), sorted([row['entry_id'], other]))
        # The newer snapshot already held everything, so the merge may reuse its id; the older one is gone.
        self.assertFalse((self.library.root / 'entries' / f'{old}.json').exists())
        self.assertEqual(sorted(p.stem for p in (self.library.root / 'entries').glob('*.json')), sorted(index))
        merged = self.library.read(row['entry_id'])['payload']
        self.assertEqual(sorted(merged['documents']), ['Ddoc', 'Dnotes'])
        self.assertEqual(merged['facts']['weights_status'], 'available')
        self.assertEqual(merged['facts']['benchmarks'], [dict(metric='F1', value=0.9)])
        self.assertEqual(merged['evidence_at'], '2026-10-20T00:00:00+00:00')
        self.assertNotIn('profile', merged['facts'])
        self.assertEqual(consolidate.consolidate(self.library), [])  # idempotent

    def test_a_profile_shared_by_every_snapshot_is_kept(self):
        profile = [dict(aspect='use_case', statement='Detects the ball.', citation=cite('Ddoc', 'Detects the ball'))]
        self.snapshot('2026-10-10T00:00:00+00:00', profile=profile)
        self.snapshot('2026-10-12T00:00:00+00:00', profile=profile, benchmarks=[dict(metric='F1', value=0.9)])
        [row] = consolidate.consolidate(self.library)
        self.assertTrue(row['profile_kept'])
        self.assertEqual(self.library.read(row['entry_id'])['payload']['facts']['profile'], profile)

    def recipe(self, kind, weights, evidence_at, **extra):
        payload = dict(entry_payload(), kind=kind, checkpoint=f'ball {weights}', evidence_at=evidence_at)
        payload.pop('facts')
        files = [dict(filename=f'{weights}.pt', role='weights', bytes=2_000_000, sha256=weights * 64, source={}, local_path='x'),
                 *extra.pop('configs', [])]
        if kind == 'download':
            payload.update(files=files, artifacts=[dict(filename=f['filename']) for f in files])
        else:
            payload.update(recipe=dict(adapter_code=extra.pop('code', 'run()'),
                                       checkpoint_files=[{k: f[k] for k in ('filename', 'sha256', 'role')} for f in files]))
            if kind == 'integration_attempt':
                payload.update(attempts=1, last_failure=dict(stage='smoke', error='boom'))
        return dict(payload, **extra)

    def test_recipes_merge_per_checkpoint_and_verified_recipes_retire_attempts(self):
        config = dict(filename='cfg.yaml', role='config', bytes=10, sha256='c' * 64, source={}, local_path='y')
        first = self.library.publish_recipe(self.recipe('download', 'a', '2026-10-10T00:00:00+00:00'), {})
        second = self.library.publish_recipe(self.recipe('download', 'a', '2026-10-11T00:00:00+00:00', configs=[config]), {})
        other = self.library.publish_recipe(self.recipe('download', 'b', '2026-10-11T00:00:00+00:00'), {})
        downloads = [v for v in consolidate.entries(self.library) if v['payload']['kind'] == 'download']
        self.assertEqual(len(downloads), 2)  # one per checkpoint
        merged = next(v for v in downloads if v['entry_id'] == second)['payload']
        self.assertEqual(sorted(f['filename'] for f in merged['files']), ['a.pt', 'cfg.yaml'])
        self.assertEqual(self.library.publish_recipe(self.recipe('download', 'a', '2026-10-12T00:00:00+00:00', configs=[config]), {}), second)
        attempt = self.library.publish_recipe(self.recipe('integration_attempt', 'a', '2026-10-12T00:00:00+00:00'), {})
        self.assertIsNotNone(attempt)
        old = self.library.publish_recipe(self.recipe('integration', 'a', '2026-10-13T00:00:00+00:00', code='old()'), {})
        new = self.library.publish_recipe(self.recipe('integration', 'a', '2026-10-14T00:00:00+00:00', code='new()'), {})
        kinds = sorted(v['payload']['kind'] for v in consolidate.entries(self.library))
        self.assertEqual(kinds, ['download', 'download', 'integration'])  # attempt retired, one recipe
        self.assertEqual(self.library.read(new)['payload']['recipe']['adapter_code'], 'new()')
        self.assertIsNone(self.library.publish_recipe(self.recipe('integration_attempt', 'a', '2026-10-15T00:00:00+00:00'), {}))
        self.assertNotEqual(first, other)

    def test_consolidation_merges_existing_recipe_snapshots(self):
        for day in ('10', '11', '12'):
            self.library.publish(self.recipe('download', 'a', f'2026-10-{day}T00:00:00+00:00', code=day), {})
            self.library.publish(self.recipe('integration', 'a', f'2026-10-{day}T00:00:00+00:00', code=day), {})
        self.library.publish(self.recipe('integration_attempt', 'a', '2026-10-09T00:00:00+00:00'), {})
        rows = consolidate.consolidate_recipes(self.library)
        self.assertEqual(sorted(r['kind'] for r in rows), ['download', 'integration', 'integration_attempt'])
        values = list(consolidate.entries(self.library))
        self.assertEqual(sorted(v['payload']['kind'] for v in values), ['download', 'integration'])
        integration = next(v for v in values if v['payload']['kind'] == 'integration')
        self.assertEqual(integration['payload']['recipe']['adapter_code'], '12')

    def test_catalog_lists_profile_checkpoints_and_ratings(self):
        profile = [dict(aspect='use_case', statement='Detects the ball.', citation=cite('Ddoc', 'Detects the ball'))]
        self.snapshot('2026-10-10T00:00:00+00:00', profile=profile, license_status='permits_use', license_name='MIT',
                      license_citations=[cite('Ddoc', 'Detects the ball')])
        self.library.publish_recipe(self.recipe('download', 'a', '2026-10-10T00:00:00+00:00'), {})
        self.library.publish_recipe(self.recipe('integration', 'a', '2026-10-10T00:00:00+00:00'), {})
        rating = dict(entry_payload(), kind='rating', verdict='useful', footage=dict(domain='indoor_volleyball'))
        rating.pop('facts')
        self.library.publish(rating, {})
        text = (self.library.root / 'catalog.md').read_text()
        for part in ('## org/ball @ aaaaaaaaaa', '**Use case:** Detects the ball.', '**License:** MIT (permits_use)',
                     'a.pt (2.0 MB); verified recipe', 'indoor_volleyball: 1 useful'):
            self.assertIn(part, text)


if __name__ == '__main__':
    unittest.main()
