"""A computed count on a multiple-choice question is answered with the matching option letter."""
import unittest
from test_v2 import Fixture
from evidence_repair import check_evidence


class McqCountOptionTests(Fixture):
    def submit(self, **kw):
        return self.events.submit('clip.mp4', 'Two included events', 'Whole clip checked', 'count', **kw)

    def test_letter_is_the_final_line_and_count_is_kept(self):
        self.event(); self.event('event2')
        out = self.submit(answer_option='B', option_text='Twice')
        self.assertEqual(out['final_line'], 'ANSWER: B')
        self.assertEqual(out['submission']['computed_value'], '2')
        self.assertEqual(out['submission']['included_count'], 2)
        self.assertEqual(check_evidence(self.root, self.digest, 'ANSWER: B')['hard_errors'], [])

    def test_option_must_state_the_computed_number(self):
        self.event(); self.event('event2')
        with self.assertRaisesRegex(ValueError, 'states 3.0, but the computed answer is 2'):
            self.submit(answer_option='C', option_text='Three times')
        with self.assertRaisesRegex(ValueError, 'option_text must be the chosen option'):
            self.submit(answer_option='C', option_text='Several')
        with self.assertRaisesRegex(ValueError, 'single option letter'):
            self.submit(answer_option='Twice', option_text='Twice')

    def test_plain_count_unchanged(self):
        self.event(); self.event('event2')
        self.assertEqual(self.submit()['final_line'], 'ANSWER: 2')


if __name__ == '__main__':
    unittest.main()
