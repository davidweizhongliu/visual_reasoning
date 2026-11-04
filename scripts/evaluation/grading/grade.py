import collections
import json
import os
import re
import sys

import yaml
from structured_answers import structured_correct

# config.yaml sits in the evaluation/ dir, one level up from grading/, so
# this resolves from any working directory.
EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(EVAL_DIR, "config.yaml")) as f:
    config = yaml.safe_load(f)

# Defaults to the LLaVA sweep's merged output. Pass a path to grade any other
# file with the same schema, e.g.
#   python grading/grade.py results/agent_predictions_fable.jsonl
PREDICTIONS = sys.argv[1] if len(sys.argv) > 1 else config["out"].replace(".jsonl", "_all.jsonl")

with open(PREDICTIONS) as f:
    records = [json.loads(line) for line in f]


def is_correct(record):
    prediction = record["prediction"].strip()
    if record["answer_type"] in {"ordering", "count_bucket"}:
        return structured_correct(record)
    if record["answer_type"] == "mcq":
        # The model often explains its choice ("(A) ball_2"), so compare on the
        # first uppercase letter only.
        match = re.search(r"[A-Z]", prediction)
        return match is not None and match.group() == record["answer"]
    # The model occasionally ends a number with a period ("12.").
    return prediction.rstrip(".") == str(record["answer"])


for record in records:
    record["correct"] = is_correct(record)


summary_lines = []


def emit(line=""):
    print(line)
    summary_lines.append(line)


def report(title, groups):
    emit(f"\n{title}")
    for name, group in sorted(groups.items()):
        correct = sum(r["correct"] for r in group)
        emit(f"  {name:<24} {correct:>4}/{len(group):<4} {correct / len(group):6.1%}")


overall = sum(r["correct"] for r in records)
emit(f"overall {overall}/{len(records)} {overall / len(records):.1%}")

by_type = collections.defaultdict(list)
by_source = collections.defaultdict(list)
by_task = collections.defaultdict(list)
for r in records:
    by_type[r["answer_type"]].append(r)
    by_source[r["video_source"]].append(r)
    by_task[r["source_task"]].append(r)

report("by answer type", by_type)
report("by video source", by_source)
report("by task", by_task)

graded = PREDICTIONS.replace(".jsonl", "_graded.jsonl")
with open(graded, "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")
print(f"\nwrote {graded}")

summary = PREDICTIONS.replace(".jsonl", "_summary.txt")
with open(summary, "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"wrote {summary}")
