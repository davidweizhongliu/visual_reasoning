"""Count estimates preserve source evidence, exclusions and included-event arithmetic."""
from copy import deepcopy
import json
import unittest
from test_v2 import Fixture
from test_counting_policy import summary
from events import audit_events
from evidence_repair import check_evidence
from logic_review import build_packet


class CountEstimateTests(Fixture):
    def estimate(self, included=1, total=2, **kwargs):
        return self.events.submit('clip.mp4','The total includes a probable but unresolved completion.',
            'Checked opening, middle and ending windows; the second completion is hidden.',
            'count_estimate',count_summary=summary(included,total),
            no_further_check_reason='The source occludes the decisive motion.',**kwargs)

    def test_estimate_preserves_uncertain_row_and_subtotal(self):
        self.event();self.event('maybe','uncertain')
        out=self.estimate()
        self.assertEqual(out['answer'],'2');self.assertEqual(out['submission']['included_count'],1)
        self.assertEqual(out['submission']['answer_basis'],'estimate')
        self.assertEqual(out['submission']['unresolved_event_ids'],['maybe'])
        audit=audit_events(self.root,self.digest)
        self.assertEqual(audit['gaps'],[])
        self.assertEqual(next(e for e in audit['events'] if e['event_id']=='maybe')['decision'],'uncertain')
        check=check_evidence(self.root,self.digest,'ANSWER: 2')
        self.assertEqual(check['status'],'accepted_with_uncertainty')
        self.assertEqual(check['answer_support']['kind'],'estimate')
        self.assertFalse(check['recovery_requested'])
        packet=build_packet(self.root,self.digest,'How many?',check)
        self.assertEqual(packet['submission']['included_count'],1)
        self.assertEqual(packet['answer_support']['count_summary']['estimated_total'],2)

    def test_unresolved_does_not_force_increment(self):
        self.event();self.event('maybe','uncertain')
        out=self.estimate(total=1)
        self.assertEqual(out['answer'],'1')
        self.assertEqual(out['submission']['unresolved_event_ids'],['maybe'])

    def test_estimate_adds_only_occurrences_marked_uncertain(self):
        # An unrecorded enumeration or an extrapolated rate cannot be added on top of the ledger.
        obs=self.observation()
        with self.assertRaisesRegex(ValueError,'marked uncertain in the ledger'):
            self.estimate(included=0,total=3,observation_ids=[obs])
        for name in ('hidden1','hidden2','hidden3'):
            self.event(name,'uncertain')
        out=self.estimate(included=0,total=3,observation_ids=[obs])
        self.assertEqual(out['answer'],'3')
        self.assertEqual(out['submission']['included_count'],0)
        self.assertFalse(audit_events(self.root,self.digest)['gaps'])

    def test_silent_zero_for_uncertain_candidates_requests_review(self):
        self.event('maybe','uncertain')
        self.events.submit('clip.mp4','No included events','A candidate is hidden','count',
            no_further_check_reason='No additional view exists')
        audit=audit_events(self.root,self.digest)
        self.assertTrue(any('not automatically zero' in g for g in audit['gaps']))
        self.assertTrue(check_evidence(self.root,self.digest,'ANSWER: 0')['recovery_requested'])

    def test_estimate_does_not_bypass_arithmetic_or_summary_validation(self):
        self.event()
        with self.assertRaisesRegex(ValueError,'count_estimate requires count_summary'):
            self.events.submit('clip.mp4','Estimate','Coverage','count_estimate',answer='2')
        with self.assertRaisesRegex(ValueError,'disagrees with event arithmetic'):
            self.estimate(included=0)
        with self.assertRaisesRegex(ValueError,'Count every included event'):
            self.estimate(event_ids=[])
        with self.assertRaisesRegex(ValueError,'must match the answer'):
            self.estimate(answer='1')
        with self.assertRaisesRegex(ValueError,'Revise included events'):
            self.estimate(total=0)

    def test_exact_count_cannot_sneak_in_estimate(self):
        self.event()
        with self.assertRaisesRegex(ValueError,'must match the answer'):
            self.events.submit('clip.mp4','Count','Coverage','count',count_summary=summary(1,2))

    def test_estimate_change_requires_explanation(self):
        self.event();self.event('maybe1','uncertain');self.event('maybe2','uncertain');self.estimate()
        with self.assertRaisesRegex(ValueError,'revision_reason'):
            self.estimate(total=3)
        out=self.estimate(total=3,revision_reason='Reinterpreted an occluded interval as another completion.')
        self.assertEqual(out['answer'],'3')

    def test_mcq_manual_answer_unchanged_and_rejects_count_estimate(self):
        self.events.contract('clip.mp4','mcq','visible state',0,19,'Choose the visible state',
            'Whole clip','choice',revision_reason='Testing MCQ compatibility')
        obs=self.observation()
        with self.assertRaisesRegex(ValueError,'count contract'):
            self.estimate(included=0,observation_ids=[obs])
        out=self.events.submit('clip.mp4','Observed state','Covered source',answer='B',observation_ids=[obs])
        self.assertEqual(out['answer'],'B')


if __name__ == '__main__': unittest.main()
