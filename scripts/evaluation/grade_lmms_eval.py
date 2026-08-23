"""Alternate grader that reproduces the official VSTAT (lmms_eval) scoring,
ported from /scratch/gpfs/KARTHIKN/dl3533/visual_reasoning/test/vstat/lmms_eval/tasks/vstat/utils.py
so results are comparable to the official VSTAT leaderboard numbers.

Differs from grade.py in two ways:
  - MCQ: extracts the LAST whole-word A-D letter in the (uppercased)
    prediction, not the first uppercase letter anywhere.
  - Numeric: scores via Mean Relative Accuracy (MRA, partial credit over
    relative-error thresholds 0.5:0.95:0.05), not exact integer match.
"""
import collections
import json
import os
import re

import numpy as np
import yaml

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")) as f:
    config = yaml.safe_load(f)

PREDICTIONS = config["out"].replace(".jsonl", "_all.jsonl")

with open(PREDICTIONS) as f:
    records = [json.loads(line) for line in f]

INTEGER_PATTERN = re.compile(r"-?\d+")
MCQ_LETTER_PATTERN = re.compile(r"\b([A-D])\b")


def _extract_mcq_letter(text):
    matches = MCQ_LETTER_PATTERN.findall(str(text).upper())
    return matches[-1] if matches else None


def _extract_last_integer(text):
    matches = [int(m) for m in INTEGER_PATTERN.findall(str(text))]
    return matches[-1] if matches else None


def _target_value(record):
    # Mirrors process_docs: non-mcq answers are ints when parseable, else the
    # doc falls back to open-ended string matching (unused on this dataset --
    # every non-mcq row here is integer-valued -- but kept for fidelity).
    try:
        return int(str(record["answer"]).strip())
    except ValueError:
        return None


def abs_dist_norm(pred, target):
    if target == 0:
        return 0.0 if pred == target else float("inf")
    return abs(pred - target) / abs(target)


def mean_relative_accuracy(pred, target, start, end, interval):
    # Reproduces lmms_eval's off-by-one verbatim: (end-start)/interval + 2
    # yields 11 thresholds over [0.5, 0.95], not the 10 you'd expect from a
    # clean 0.05 step -- keep it exact so scores match the official numbers.
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()


def numeric_mra(parsed_prediction, target_value):
    if parsed_prediction is None:
        return 0.0
    try:
        return float(mean_relative_accuracy(parsed_prediction, target_value, 0.5, 0.95, 0.05))
    except (OverflowError, TypeError, ValueError, ZeroDivisionError):
        return 0.0


def score_record(record):
    """Returns (metric_name, score). metric_name is "Numeric_MRA" for
    integer-valued non-mcq rows, "MCQ_ACC" for mcq (and, in principle,
    open-ended text) rows -- matching lmms_eval's process_results bucketing."""
    prediction = record["prediction"].strip()
    is_mcq = record["answer_type"] == "mcq"

    if is_mcq:
        answer_text = str(record["answer"]).strip()
        parsed = _extract_mcq_letter(prediction)
        return "MCQ_ACC", float(parsed is not None and parsed == answer_text)

    target_value = _target_value(record)
    if target_value is not None:
        parsed = _extract_last_integer(prediction)
        return "Numeric_MRA", numeric_mra(parsed, target_value)

    # Open-ended text fallback (not exercised by the current dataset).
    answer_text = str(record["answer"]).strip().lower()
    parsed = prediction.strip().lower()
    return "MCQ_ACC", float(parsed == answer_text)


for record in records:
    metric, score = score_record(record)
    record["metric"] = metric
    record["score"] = score


def aggregate_mean(values):
    return sum(values) / len(values) if values else 0.0


summary_lines = []


def emit(line=""):
    print(line)
    summary_lines.append(line)


def report(title, groups):
    emit(f"\n{title}")
    for name, group in sorted(groups.items()):
        mean = aggregate_mean([r["score"] for r in group])
        emit(f"  {name:<24} {mean:6.1%}  (n={len(group)})")


overall = aggregate_mean([r["score"] for r in records])
emit(f"ALL_Score_avg {overall:.1%}  (n={len(records)})")

mcq_records = [r for r in records if r["metric"] == "MCQ_ACC"]
numeric_records = [r for r in records if r["metric"] == "Numeric_MRA"]
if mcq_records:
    emit(f"MCQ_ACC       {aggregate_mean([r['score'] for r in mcq_records]):.1%}  (n={len(mcq_records)})")
if numeric_records:
    emit(f"Numeric_MRA   {aggregate_mean([r['score'] for r in numeric_records]):.1%}  (n={len(numeric_records)})")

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

graded = PREDICTIONS.replace(".jsonl", "_lmms_eval_graded.jsonl")
with open(graded, "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")
print(f"\nwrote {graded}")

summary = PREDICTIONS.replace(".jsonl", "_lmms_eval_summary.txt")
with open(summary, "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"wrote {summary}")
