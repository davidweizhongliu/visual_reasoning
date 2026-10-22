import unittest
from compare_review import compare, matches


class CompareTest(unittest.TestCase):
    def test_candidates_and_gated_answer_are_distinct(self):
        rows = [dict(answer='4',answer_type='numeric',initial_prediction='4',reviewed_prediction='3',prediction=''),
                dict(answer='B',answer_type='mcq',initial_prediction='A',reviewed_prediction='b',prediction='b'),
                dict(answer='2',answer_type='numeric',initial_prediction='2.0',reviewed_prediction='2',prediction='2'),
                dict(answer='1',prediction='1')]
        result=compare(rows)
        self.assertEqual(result['comparable_rows'],3)
        self.assertEqual(result['initial_correct'],2)
        self.assertEqual(result['reviewed_correct'],2)
        self.assertEqual(result['gated_correct'],2)
        self.assertEqual(result['improved'],1)
        self.assertEqual(result['regressed'],1)
        self.assertEqual(result['missing_initial_prediction'],1)

    def test_historical_attempts_and_abstentions(self):
        row=dict(answer='4',answer_type='numeric',prediction='',evidence_repair_attempts=[
                 dict(check=dict(answer='4')),dict(check=dict(answer='INSUFFICIENT_EVIDENCE'))])
        self.assertEqual(compare([row])['regressed'],1)
        self.assertFalse(matches('NaN','NaN','numeric'))
        self.assertFalse(matches('4 hits','4','numeric'))
        self.assertFalse(matches('','0','numeric'))


if __name__ == '__main__':
    unittest.main()
