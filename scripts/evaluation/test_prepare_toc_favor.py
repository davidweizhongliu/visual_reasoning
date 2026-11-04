"""Conversion, deterministic sampling, prompt isolation and actual grader regression checks."""
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from prepare_toc_favor import TOC_DIMS, convert_favor, convert_toc, select_sample, video_alias, write_frozen

HERE = Path(__file__).resolve().parent


def prompt_function(filename):
    # Import only the pure function: importing the evaluator starts a real evaluation.
    tree = ast.parse((HERE / "inference" / filename).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_prompt")
    namespace = dict(PROMPT_SUFFIX="", PROMPT_EXTRA="")
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace["build_prompt"]


class ConversionTests(unittest.TestCase):
    def test_all_toc_formats_and_no_gold_in_prompt(self):
        common = dict(video_id="v", video_path="videos/v.mp4", metadata={"dim": "event_ordering"}, question="Question?")
        source = [
            dict(common, qa_id="mcq", format="mcq_4", correct_answer="D",
                 option_A="one", option_B="two", option_C="three", option_D="four"),
            dict(common, qa_id="sp", format="sp", correct_answer="B", statement_A="yes", statement_B="no"),
            dict(common, qa_id="count", format="numerical", correct_answer="5 or more", allowed_answers=["2", "3", "4", "5 or more"]),
            dict(common, qa_id="order", format="ordering_3", correct_order=["B", "A", "C"],
                 events=[dict(label=x, event_text="event " + x) for x in "ABC"]),
        ]
        rows = convert_toc(source)
        self.assertEqual([q["answer_type"] for q in rows], ["mcq", "mcq", "count_bucket", "ordering"])
        self.assertEqual(rows[-1]["answer"], "B,A,C")
        self.assertIn("A: event A", rows[-1]["question"])
        for evaluator in ("agent_evaluation.py", "agent_evaluation_v5.py"):
            prompt = prompt_function(evaluator)
            for q in rows:
                with self.subTest(evaluator=evaluator, kind=q["answer_type"]):
                    self.assertEqual(prompt(q, "clip.mp4"), prompt(dict(q, answer="SECRET_GOLD"), "clip.mp4"))
            self.assertIn("all event labels", prompt(rows[-1], "clip.mp4"))
            self.assertNotIn("single number", prompt(rows[-1], "clip.mp4"))
            self.assertIn("allowed count answers", prompt(rows[-2], "clip.mp4"))

    def test_favor_maps_fifth_option_without_reordering(self):
        raw = dict(question_key="v_1", video_name="v.mp4", task_type="CM", question="Motion?",
                   options=["one", "two", "three", "four", "five"], correct_answer="five")
        q = convert_favor([raw])[0]
        self.assertEqual((q["answer"], q["answer_index"]), ("E", 4))
        self.assertIn("(E) five", q["question"])
        with self.assertRaises(ValueError):
            convert_favor([dict(raw, correct_answer="missing")])

    def test_sampling_is_reproducible_stratified_and_excludes_prior_videos(self):
        rows = [dict(item_id=f"{dim}_{i}", video_path=f"hf/videos/charades_video{i}.mp4", source_task=dim)
                for dim in TOC_DIMS for i in range(30)]
        rows[1]["annotation_issue"] = "invalid permutation"
        selected, excluded = select_sample("toc", rows, {"video0.mp4"})
        self.assertEqual(len(selected), 100)
        self.assertEqual(Counter(rows[i-1]["source_task"] for i in selected), dict.fromkeys(TOC_DIMS, 10))
        self.assertEqual((selected, excluded), select_sample("toc", rows, {"video0.mp4"}))
        self.assertFalse(set(selected) & set(excluded))
        self.assertIn(2, excluded)
        favored, _ = select_sample("favor", rows, {"video0.mp4"})
        self.assertEqual(len(favored), len(set(favored)))
        self.assertEqual(len(favored), 200)

    def test_invalid_order_annotation_preserved_but_flagged(self):
        row = dict(qa_id="bad", video_id="v", video_path="videos/v.mp4", metadata={"dim":"event_ordering"},
                   question="Order events", format="ordering_4", correct_order=["A", "B", "C"],
                   events=[dict(label=x, event_text=x) for x in "ABCD"])
        q = convert_toc([row])[0]
        self.assertEqual(q["answer"], "A,B,C")
        self.assertIn("annotation_issue", q)

    def test_frozen_sample_refuses_to_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            write_frozen(path, {"indices": [1, 3]})
            write_frozen(path, {"indices": [1, 3]})
            with self.assertRaises(ValueError):
                write_frozen(path, {"indices": [1, 4]})

    def test_repackaged_video_aliases_match(self):
        self.assertEqual(video_alias("hf/videos/perception_test_video_9105.mp4"),
                         video_alias("videos/video_9105.mp4"))
        self.assertEqual(video_alias("hf/videos/charades_GNPSK.mp4"),
                         video_alias("Charades_v1_480/GNPSK.mp4"))

    def test_existing_bare_prompts_unchanged(self):
        prompt = prompt_function("agent_evaluation.py")
        for q, instruction in [
            (dict(question="How many?", answer_type="numeric"), "Answer with a single number."),
            (dict(question="Which?\n\n(A) one\n(B) two", answer_type="mcq", choices=["one", "two"]),
             "Answer with the letter of the correct option."),
        ]:
            expected = (f"The video file clip.mp4 is in your working directory.\n\n"
                        f"Watch it and answer this question:\n\n{q['question']}\n\n{instruction}\n\n"
                        "End your reply with a final line in exactly this form, nothing after it:\n"
                        "ANSWER: <your answer>")
            self.assertEqual(prompt(q, "clip.mp4"), expected)

    def test_actual_graders_score_native_formats_and_fifth_option(self):
        specs = [("mcq", "E", "E", True), ("mcq", "A", "B", False),
                 ("ordering", "B, A, C", "B,A,C", True), ("ordering", "B>C>A", "B,A,C", False),
                 ("ordering", "B,A,A,C", "B,A,C", False), ("ordering", "CBA", "C,B,A", True),
                 ("count_bucket", "5 or more", "5 or more", True), ("count_bucket", "5+", "5 or more", True),
                 ("count_bucket", "4", "3", False), ("count_bucket", "5", "5 or more", False),
                 ("numeric", "2", 2, True)]
        records = [dict(answer_type=t, prediction=p, answer=a, source_task="test", video_source="test")
                   for t, p, a, _ in specs]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            for grader in ("grade.py", "grade_lmms_eval.py"):
                result = subprocess.run([sys.executable, str(HERE / "grading" / grader), str(path)],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            strict = [json.loads(l) for l in path.with_name("predictions_graded.jsonl").read_text().splitlines()]
            self.assertEqual([r["correct"] for r in strict], [s[-1] for s in specs])
            alternate = next(Path(tmp).glob("*lmms*graded*.jsonl"), None)
            if alternate is None:
                alternate = next(Path(tmp).glob("*lmms*.jsonl"))
            scored = [json.loads(l) for l in alternate.read_text().splitlines()]
            self.assertEqual([r["score"] for r in scored], [float(s[-1]) for s in specs])


if __name__ == "__main__":
    unittest.main()
