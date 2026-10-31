"""Generic motion cues remain review hints, without task-specific event rules."""
import unittest

from review_base import risk_flags, SYSTEM as BASE_SYSTEM
from logic_review import SYSTEM, validate_review


class ReviewPolicyTests(unittest.TestCase):
    def test_generic_motion_and_event_claims_raise_attention_cues(self):
        for claim in ('Trajectory turns imply completed assembly actions.',
                      'Each velocity reversal proves a transfer event.',
                      'Region crossings determine the action count.'):
            with self.subTest(claim=claim):
                self.assertIn('event_count', risk_flags(claim))
        self.assertIn('boundary_timing', risk_flags('The first observation is outside the clip.'))
        self.assertNotIn('event_count', risk_flags('Velocity reversal is visible.'))

    def test_cues_do_not_force_a_reviewer_rejection(self):
        packet = dict(conclusion='Trajectory turns accompany separately observed assembly events.',
                      answer_support={}, entries=[], allowed_entry_ids=[], allowed_inspection_ids=[])
        self.assertIn('event_count', risk_flags(packet['conclusion']))
        verdict = validate_review(dict(verdict='no_issue_found', rationale='Events are directly supported.', findings=[]), packet)
        self.assertEqual(verdict['verdict'], 'no_issue_found')

    def test_tracks_joining_different_time_entities_are_surfaced(self):
        from logic_review import link_checks
        event = dict(events=[dict(entity_id='A', start_frame=70, end_frame=75),
                             dict(entity_id='B', start_frame=128, end_frame=132),
                             dict(entity_id='C', start_frame=72, end_frame=80)],
                     identity_links={'ab': dict(entity_ids=['A', 'B'], relation='different', reason='rule'),
                                     'ac': dict(entity_ids=['A', 'C'], relation='different', reason='two bodies'),
                                     'bc': dict(entity_ids=['B', 'C'], relation='same', reason='track')})
        def track(iid, frames, ids):
            return dict(inspection_id=iid, frames=[dict(frame_index=f) for f in frames], track_ids=ids)
        tracks = [track('multi', [74, 130, 160], ['P1', 'P2']), track('short', [74, 90], ['t:0']),
                  track('one', [74, 131], ['t:0'])]
        checks = {tuple(c['entity_ids']): c['connecting_track_inspection_ids'] for c in link_checks(event, tracks)}
        # Single-body tracks rank first; overlapping-time pairs and 'same' links get no cue.
        self.assertEqual(checks, {('A', 'B'): ['one', 'multi'], ('A', 'C'): []})

    def test_identity_track_cues_use_one_body_tracks_and_reach_repair_prompt(self):
        from unittest.mock import patch
        import logic_review
        from evidence_repair import repair_prompt
        event = dict(identity_count={}, events=[dict(entity_id='A', start_frame=70, end_frame=75),
                                                dict(entity_id='B', start_frame=128, end_frame=132)],
                     identity_links={'ab': dict(entity_ids=['A', 'B'], relation='different', reason='rule')})
        tracks = [dict(inspection_id='multi', frames=[dict(frame_index=74), dict(frame_index=130)], track_ids=['P1', 'P2']),
                  dict(inspection_id='one', frames=[dict(frame_index=74), dict(frame_index=131)], track_ids=['t:0'])]
        with patch.object(logic_review, 'audit_events', return_value=event), \
             patch.object(logic_review, 'track_inspections', return_value=tracks):
            cues = logic_review.identity_track_cues('ws', 'digest')
        self.assertEqual(cues, [dict(entity_ids=['A', 'B'], reason='rule', track_inspection_ids=['one'])])
        prompt = repair_prompt(dict(identity_track_checks=cues), 60)
        self.assertIn('"track_inspection_ids": ["one"]', prompt)
        self.assertIn('not a verdict', prompt)
        with patch.object(logic_review, 'audit_events', return_value=dict(event, identity_count=None)):
            self.assertEqual(logic_review.identity_track_cues('ws', 'digest'), [])

    def test_time_separated_links_without_a_track_are_gaps(self):
        from unittest.mock import patch
        import logic_review
        from evidence_repair import repair_prompt
        event = dict(identity_count={}, events=[dict(entity_id='A', start_frame=70, end_frame=75),
                                                dict(entity_id='B', start_frame=128, end_frame=132),
                                                dict(entity_id='C', start_frame=72, end_frame=80)],
                     identity_links={'ab': dict(entity_ids=['A', 'B'], relation='different', reason='rule'),
                                     'ac': dict(entity_ids=['A', 'C'], relation='different', reason='two bodies')})
        multi = dict(inspection_id='multi', frames=[dict(frame_index=74), dict(frame_index=130)], track_ids=['P1', 'P2'])
        one = dict(inspection_id='one', frames=[dict(frame_index=74), dict(frame_index=131)], track_ids=['t:0'])
        def gaps(tracks):
            with patch.object(logic_review, 'audit_events', return_value=event), \
                 patch.object(logic_review, 'track_inspections', return_value=tracks):
                return logic_review.identity_track_gaps('ws', 'digest')
        # A multi-body sheet does not count as a track; the simultaneous pair A/C never needs one.
        self.assertEqual([g['entity_ids'] for g in gaps([multi])], [['A', 'B']])
        self.assertEqual(gaps([multi])[0]['event_frames'], {'A': [[70, 75]], 'B': [[128, 132]]})
        self.assertEqual(gaps([multi, one]), [])
        prompt = repair_prompt(dict(identity_track_gaps=gaps([])), 60)
        self.assertIn('distinguishing feature', prompt)
        self.assertIn('not evidence of fewer entities', prompt)
        self.assertIn('"entity_ids": ["A", "B"]', prompt)

    def test_identity_prompt_treats_rules_and_roles_as_priors(self):
        self.assertIn('back-to-back separates only actors of adjacent actions', ' '.join(SYSTEM.split()))
        self.assertIn('identity_link_checks', SYSTEM)

    def test_reviewer_prompts_have_no_specific_arc_count_or_player_rule(self):
        for prompt in (BASE_SYSTEM, SYSTEM):
            self.assertNotIn('four arcs', prompt.lower())
            self.assertNotIn('three or four contacts', prompt.lower())
            self.assertNotIn('player contacts', prompt.lower())


if __name__ == '__main__':
    unittest.main()
