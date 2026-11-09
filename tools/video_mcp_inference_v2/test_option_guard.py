"""The inference stage rejects adapters that feed answer options to a model or ask it to pick one."""
import unittest
from unittest.mock import MagicMock

import bootstrap  # noqa: F401  (shared tool paths)
from option_guard import answer_options, check_adapter, outsourcing_problems
from inference_stage import InferenceStage

QUESTION = ('Which caption best describes this video?\n\n'
            '(A) A person walks a dog across the park and sits down on a bench.\n'
            '(B) A person runs with a dog along the beach until the sun sets.')
DOTTED = 'Which description matches segment 1?\nA. The cook flips the pancake twice.\nB. The cook serves the pancake.'
SHORT = 'Is the ball in?\n\n(A) yes\n(B) no'

MEASURING = '''
import argparse, json
from ultralytics import YOLO
p = argparse.ArgumentParser(); p.add_argument("--video"); p.add_argument("--output")
labels = ["person", "dog", "bench", "yes"]  # model label set; A/B appear only as letters
records = [{"frame_index": 0, "status": "ok", "data": {"boxes": []}, "overlay": []}]
json.dump({"schema_version": 1, "output_description": "boxes", "records": records}, open(p.parse_args().output, "w"))
'''


class OptionGuardTests(unittest.TestCase):
    def test_parses_parenthesised_and_dotted_options(self):
        self.assertEqual([o[0] for o in answer_options(QUESTION)], ['A', 'B'])
        self.assertEqual(answer_options(DOTTED)[1], ('B', 'The cook serves the pancake.'))
        self.assertEqual(answer_options('How many times does the ball bounce?'), [])

    def test_measuring_adapter_accepted(self):
        for question in (QUESTION, DOTTED, SHORT):
            self.assertEqual(outsourcing_problems(MEASURING, question), [])
            check_adapter(MEASURING, question)

    def test_short_options_do_not_trigger(self):
        code = MEASURING + '\nanswer = "yes" if True else "no"\nprint("A", "B")\n'
        self.assertEqual(outsourcing_problems(code, SHORT), [])

    def test_verbatim_option_rejected_even_with_changed_whitespace_and_case(self):
        code = MEASURING + ('\nPROMPT = """Does this match: a person walks a dog across the park\n'
                            '    and sits down on a bench."""\n')
        problems = outsourcing_problems(code, QUESTION)
        self.assertTrue(any('option (A)' in p for p in problems), problems)
        with self.assertRaisesRegex(ValueError, 'measure'):
            check_adapter(code, QUESTION)
        self.assertTrue(outsourcing_problems(MEASURING + '\n# The cook flips the pancake twice.\n', DOTTED))

    def test_option_choosing_constructs_rejected_without_option_text(self):
        for snippet in ('prompt = "Which caption best matches the clip?"',
                        'prompt = "Select the most likely option for this frame."',
                        'q = "Return the correct answer only"',
                        'q = "Answer with the letter of your choice."',
                        'q = "Here is a multiple-choice question about the video"',
                        'q = "Options: (A) left (B) right"',
                        'q = "What is the preferred caption?"'):
            with self.subTest(snippet=snippet):
                self.assertTrue(outsourcing_problems(MEASURING + '\n' + snippet + '\n', SHORT), snippet)

    def test_submit_rejects_before_any_job_or_file_access(self):
        stage = InferenceStage.__new__(InferenceStage)
        stage.selection = dict(question=QUESTION)
        stage.models = {'Q1': dict(repository_id='Q1')}
        stage.jobs = MagicMock(); stage.research = MagicMock()
        code = MEASURING + '\nprompt = "Which caption best describes this video?"\n'
        with self.assertRaisesRegex(ValueError, 'Adapter rejected'):
            stage.submit('Q1', code, 'notes', [dict(document_id='D', quote='quote text')])
        stage.jobs.submit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
