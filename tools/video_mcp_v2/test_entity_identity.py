"""Conditional identity regressions: no API, model or Slurm calls."""
import unittest
from test_v2 import Fixture
from test_counting_policy import summary
from events import audit_events
from evidence_repair import check_evidence
from logic_review import build_packet, validate_review


class IdentityTests(Fixture):
    def entity_contract(self):
        self.events.contract('clip.mp4','count','Distinct objects involved',0,19,
            'Count distinct qualifying objects','Within clip','objects',
            revision_reason='Question asks for unique objects',count_unit='entities')

    def entity(self,key):
        self.events.identity('clip.mp4','record',key,'Object observed in source',[self.observation()])

    def link(self,a,b,relation,**kw):
        return self.events.identity('clip.mp4','relate',a,observation_ids=[self.observation()],
            other_entity_id=b,relation=relation,reason='Source continuity or simultaneous separate bodies',**kw)

    def three(self):
        self.entity_contract()
        for key in ('A','B','C'):
            self.entity(key);self.event('event_'+key,entity_id=key)

    def test_event_count_needs_no_entities_even_for_repeated_actor(self):
        for key in ('pickup','placement','handoff'):self.event(key)
        self.assertEqual(self.submit()['answer'],'3')
        audit=audit_events(self.root,self.digest)
        self.assertIsNone(audit['identity_count']);self.assertFalse(audit['gaps'])
        with self.assertRaisesRegex(ValueError,'only needed'):self.events.identity('clip.mp4')
        packet=build_packet(self.root,self.digest,'How many actions?',check_evidence(self.root,self.digest,'ANSWER: 3'))
        self.assertNotIn('identity_count',packet)

    def test_three_events_two_entities(self):
        self.three();self.link('A','C','same');self.link('A','B','different')
        out=self.submit();self.assertEqual(out['answer'],'2')
        self.assertEqual(out['submission']['included_count'],2)
        self.assertEqual(out['submission']['identity_count']['groups'],{'A':['event_A','event_C'],'B':['event_B']})
        check=check_evidence(self.root,self.digest,'ANSWER: 2');self.assertFalse(check['recovery_requested'])
        packet=build_packet(self.root,self.digest,'How many different objects?',check)
        self.assertEqual(packet['identity_count']['provisional_entity_count'],2)
        self.assertEqual(packet['events'][0]['entity_id'],'A');self.assertIn('identity_links',packet)

    def test_reusing_entity_id_needs_no_merge_call(self):
        self.entity_contract();self.entity('A')
        self.event('first',entity_id='A');self.event('later',entity_id='A')
        self.assertEqual(self.submit()['answer'],'1')

    def test_inequality_not_transitive_estimate_not_forced_low(self):
        self.three();self.link('A','B','different');self.link('B','C','different')
        count=self.events.identity('clip.mp4')['count']
        self.assertEqual(count['unresolved_pairs'],[['A','C']]);self.assertEqual(count['established_distinct_subtotal'],2)
        with self.assertRaisesRegex(ValueError,'identity is unresolved'):self.submit()
        out=self.events.submit('clip.mp4','Three is the best estimate given appearance.',
            'The first-to-last continuity is occluded.','count_estimate',count_summary=summary(2,3),
            no_further_check_reason='No source view resolves the intervening occlusion.')
        self.assertEqual(out['answer'],'3');self.assertEqual(out['submission']['included_count'],2)
        self.assertFalse(audit_events(self.root,self.digest)['gaps'])
        self.assertFalse(check_evidence(self.root,self.digest,'ANSWER: 3')['recovery_requested'])

    def test_unresolved_identity_targets_answer_changing_link(self):
        self.three();self.link('A','B','different');self.link('B','C','different')
        self.events.submit('clip.mp4','Estimate from appearance','Reviewed intervals',
            'count_estimate',count_summary=summary(2,2))
        audit=audit_events(self.root,self.digest)
        self.assertTrue(any('Identity affects' in g for g in audit['gaps']))
        self.assertEqual(audit['targets'][0]['entity_ids'],['A','C'])
        self.assertTrue(check_evidence(self.root,self.digest,'ANSWER: 2')['recovery_requested'])

    def test_unrelated_unknown_does_not_trigger_work(self):
        self.three()
        for a,b in (('A','B'),('B','C'),('A','C')):self.link(a,b,'different')
        self.entity('unused');self.assertEqual(self.submit()['answer'],'3')
        self.assertFalse(audit_events(self.root,self.digest)['gaps'])

    def test_entity_counts_require_registered_assignment(self):
        self.entity_contract();self.event()
        with self.assertRaisesRegex(ValueError,'Assign an entity_id'):self.submit()
        with self.assertRaisesRegex(ValueError,'Register the entity'):self.event('bad',entity_id='missing')

    def test_identity_claims_require_source_refs(self):
        self.entity_contract()
        for refs in ([],['missing']):
            with self.assertRaises(ValueError):self.events.identity('clip.mp4','record','A','Object',refs)

    def test_same_transitive_difference_conflict(self):
        self.three();self.link('A','B','same');self.link('B','C','same')
        with self.assertRaisesRegex(ValueError,'Conflicting'):self.link('A','C','different')
        self.assertEqual(self.events.identity('clip.mp4')['count']['provisional_entity_count'],1)
        self.assertEqual(self.submit()['answer'],'1')

    def test_identity_revision_requires_reason_and_invalidates_submission(self):
        self.three()
        for a,b in (('A','B'),('B','C'),('A','C')):self.link(a,b,'different')
        self.submit()
        with self.assertRaisesRegex(ValueError,'revision_reason'):self.link('A','C','same')
        self.link('A','C','same',revision_reason='Continuity establishes the same object')
        self.assertTrue(any('Evidence changed' in g for g in audit_events(self.root,self.digest)['gaps']))
        out=self.events.submit('clip.mp4','Two unique actors','Source covered','count',revision_reason='Merged repeated actor')
        self.assertEqual(out['answer'],'2')

    def test_event_mode_ignores_saved_identity_uncertainty(self):
        self.three()
        self.events.contract('clip.mp4','count','Actions',0,19,'Count actions','Within clip','events',
            revision_reason='Now asking about occurrences',count_unit='events')
        self.assertEqual(self.submit()['answer'],'3')
        self.assertIsNone(audit_events(self.root,self.digest)['identity_count'])

    def test_sparse_identity_only_observation_is_reviewed_without_forcing_repair(self):
        self.entity_contract()
        self.observation(1,3)
        oid=self.events.observe('clip.mp4',1,5,'Part of an object visible',
            uncertainty='Intermediate visibility is incomplete')['observation_id']
        self.events.identity('clip.mp4','record','A','One object supported by visible contour',[oid])
        self.event('event_A',entity_id='A');self.submit()
        check=check_evidence(self.root,self.digest,'ANSWER: 1')
        self.assertFalse(check['recovery_requested'])
        self.assertFalse(check['support_errors'])

    def test_reviewer_can_cite_identity_claims(self):
        self.three();self.link('A','C','same');self.link('A','B','different');self.submit()
        packet=build_packet(self.root,self.digest,'How many objects?',check_evidence(self.root,self.digest,'ANSWER: 2'))
        finding=dict(category='identity',premise_quote='Source continuity or simultaneous separate bodies',
            entry_ids=[],inspection_ids=[],counterexample='The proposed merge may cross an occlusion.',
            answer_impact='Two instead of three objects.',needed_check='Inspect continuity across that interval.')
        review=validate_review(dict(verdict='unsupported',rationale='Check the identity premise.',findings=[finding]),packet)
        self.assertEqual(review['verdict'],'unsupported')
        self.assertFalse(review['discarded_findings'])

    def test_noncount_identity_mode_rejected(self):
        with self.assertRaisesRegex(ValueError,'requires a count task'):
            self.events.contract('clip.mp4','mcq','Choice',0,19,'Choose','Within clip','letter',count_unit='entities')


if __name__=='__main__':unittest.main()
