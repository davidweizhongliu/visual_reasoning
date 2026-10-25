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

    def test_reviewer_prompts_have_no_specific_arc_count_or_player_rule(self):
        for prompt in (BASE_SYSTEM, SYSTEM):
            self.assertNotIn('four arcs', prompt.lower())
            self.assertNotIn('three or four contacts', prompt.lower())
            self.assertNotIn('player contacts', prompt.lower())


if __name__ == '__main__':
    unittest.main()
