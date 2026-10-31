"""Profile backfill with a fake API: verbatim citations only, entry replaced, age kept."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backfill_model_profiles as backfill

DOC = 'Detects the ball in broadcast volleyball. Trained on indoor matches at 1280x720. Fails on beach courts.'


def entry_payload(extra=None):
    repo = dict(repository_id='Qrepo', kind='github', repo_id='org/ball', revision='a' * 40,
                capability='ball_tracking', url='https://github.com/org/ball', metadata={})
    doc = dict(document_id='Ddoc', repository_id='Qrepo', path='README.md', url='https://x/README.md',
               content=DOC, sha256='0' * 64)
    facts = dict(release=dict(year=None, kind='unknown', citation=None), benchmarks=[], documented_scope=[],
                 weights_status='available', weights_citations=[], inference_status='documented', inference_citations=[])
    documents = dict({'Ddoc': doc}, **(extra or {}))
    return dict(kind='research', names=['org/ball'], repository=repo, repositories={'Qrepo': repo},
                documents=documents, facts=facts, evidence_at='2026-10-20T00:00:00+00:00')


def reply(*items):
    return json.dumps(dict(profile=[dict(aspect=a, statement=s, citation=dict(document_id=d, quote=q))
                                    for a, s, d, q in items]))


class BackfillTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.library = backfill.Library(Path(temp.name), max_age_days=365)
        self.old = self.library.publish(entry_payload(), dict(stage='probe'))

    def test_valid_items_are_kept_and_entry_is_replaced_with_original_age(self):
        answer = reply(('use_case', 'Detects the ball in broadcast volleyball.', 'Ddoc', 'Detects the ball in broadcast volleyball.'),
                       ('weakness', 'Fails on beach courts.', 'Ddoc', 'Fails on beach courts.'),
                       ('strength', 'Invented accuracy claim.', 'Ddoc', 'Accuracy is 99 percent.'),
                       ('training_domain', 'Suits this video because it is indoor.', 'Ddoc', 'Trained on indoor matches at 1280x720.'),
                       ('opinion', 'Probably good.', 'Ddoc', 'Detects the ball in broadcast volleyball.'))
        [[value]] = backfill.pending(self.library)
        with patch.object(backfill, 'call_deepseek', return_value=answer):
            profile, problems = backfill.profile_for(value['payload'], 'fake')
        self.assertEqual([i['aspect'] for i in profile], ['use_case', 'weakness'])
        self.assertEqual(len(problems), 3)  # invented quote, video-specific statement, unknown aspect
        new = backfill.replace_entry(self.library, value, profile, value['payload']['documents'])
        index = json.loads((self.library.root / 'index.json').read_text())
        self.assertEqual(list(index['entries']), [new])
        self.assertFalse((self.library.root / 'entries' / f'{self.old}.json').exists())
        saved = self.library.read(new)
        self.assertEqual(saved['payload']['facts']['profile'], profile)
        self.assertEqual(saved['payload']['evidence_at'], '2026-10-20T00:00:00+00:00')
        self.assertEqual(backfill.pending(self.library), [])

    def test_no_use_case_after_retries_leaves_entry_untouched(self):
        answer = reply(('weakness', 'Fails on beach courts.', 'Ddoc', 'Fails on beach courts.'))
        [[value]] = backfill.pending(self.library)
        with patch.object(backfill, 'call_deepseek', return_value=answer) as call:
            profile, problems = backfill.profile_for(value['payload'], 'fake')
        self.assertIsNone(profile)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(len(backfill.pending(self.library)), 1)

    def test_entries_of_one_model_share_one_profile_and_cited_documents(self):
        notes = 'Runs at 30 fps on one GPU.'
        extra = dict(Dnotes=dict(document_id='Dnotes', repository_id='Qrepo', path='NOTES.md', url='https://x/NOTES.md',
                                 content=notes, sha256='1' * 64))
        self.library.publish(dict(entry_payload(extra), evidence_at='2026-10-21T00:00:00+00:00'), dict(stage='probe'))
        [values] = backfill.pending(self.library)
        self.assertEqual(len(values), 2)
        source = backfill.pooled(values)
        self.assertEqual(sorted(source['documents']), ['Ddoc', 'Dnotes'])
        answer = reply(('use_case', 'Detects the ball in broadcast volleyball.', 'Ddoc', 'Detects the ball in broadcast volleyball.'),
                       ('compute', 'Runs at 30 fps on one GPU.', 'Dnotes', notes))
        with patch.object(backfill, 'call_deepseek', return_value=answer) as call:
            profile, _ = backfill.profile_for(source, 'fake')
        self.assertEqual(call.call_count, 1)
        new = [backfill.replace_entry(self.library, v, profile, source['documents']) for v in values]
        for key in new:
            payload = self.library.read(key)['payload']
            self.assertEqual(payload['facts']['profile'], profile)
            self.assertIn('Dnotes', payload['documents'])  # citation resolvable from every entry
        self.assertEqual(sorted(self.library.read(k)['payload']['evidence_at'] for k in new),
                         ['2026-10-20T00:00:00+00:00', '2026-10-21T00:00:00+00:00'])
        self.assertEqual(backfill.pending(self.library), [])
        # A model with one unprofiled entry is regenerated across all its entries.
        self.library.publish(entry_payload(), dict(stage='probe'))
        [group] = backfill.pending(self.library)
        self.assertEqual(len(group), 3)

    def test_prompt_contains_only_model_documentation(self):
        [[value]] = backfill.pending(self.library)
        with patch.object(backfill, 'call_deepseek', return_value='{}') as call:
            backfill.profile_for(value['payload'], 'fake', attempts=1)
        # The prompt is the fixed template filled with the repository name and its documents.
        self.assertEqual(call.call_args[0][0], backfill.PROMPT.format(
            repo='org/ball', documents='=== document_id: Ddoc (README.md)\n' + DOC))


if __name__ == '__main__':
    unittest.main()
