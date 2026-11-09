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
import sys

import numpy as np
import yaml
from structured_answers import structured_correct

# config.yaml sits in the evaluation/ dir, one level up from grading/, so
# this resolves from any working directory.
EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(EVAL_DIR, "config.yaml")) as f:
    config = yaml.safe_load(f)

# Defaults to the LLaVA sweep's merged output. Pass a path to grade any other
# file with the same schema, e.g.
#   python grading/grade_lmms_eval.py results/agent_predictions_fable.jsonl
PREDICTIONS = sys.argv[1] if len(sys.argv) > 1 else config["out"].replace(".jsonl", "_all.jsonl")

with open(PREDICTIONS) as f:
    records = [json.loads(line) for line in f]

INTEGER_PATTERN = re.compile(r"-?\d+")
MCQ_LETTER_PATTERN = re.compile(r"\b([A-D])\b")


def _extract_mcq_letter(text):
    # FAVOR has five options. Preserve the historical prose parser for A-D,
    # while accepting an explicit final option label beyond D.
    explicit = re.fullmatch(r'\s*\(?([A-Z])\)?[.)]?\s*', str(text).upper())
    if explicit:
        return explicit[1]
    matches = MCQ_LETTER_PATTERN.findall(str(text).upper())
    return matches[-1] if matches else None


def _extract_last_integer(text):
    matches = [int(m) for m in INTEGER_PATTERN.findall(str(text))]
    return matches[-1] if matches else None


NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")


def _extract_last_number(text):
    matches = [float(m) for m in NUMBER_PATTERN.findall(str(text))]
    return matches[-1] if matches else None


def _decimal_numeric(record):
    """VSI-Bench's official scorer reads predictions and answers as floats (distances in metres,
    room areas in square metres). Use that for VSI-Bench rows and any non-integer gold; integer-gold
    VSTAT rows keep VSTAT's integer parsing so earlier VSTAT scores are unchanged."""
    if str(record.get("video_source", "")).startswith("vsi"):
        return True
    try:
        int(str(record["answer"]).strip())
        return False
    except ValueError:
        return _extract_last_number(record["answer"]) is not None


def _target_value(record):
    # Mirrors process_docs: non-mcq answers are ints when parseable, else the
    # doc falls back to open-ended string matching. Decimal answers (VSI-Bench) are floats.
    if _decimal_numeric(record):
        return float(str(record["answer"]).strip())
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
    if record["answer_type"] in {"ordering", "count_bucket"}:
        return "Exact_ACC", float(structured_correct(record))
    prediction = record["prediction"].strip()
    is_mcq = record["answer_type"] == "mcq"

    if is_mcq:
        answer_text = str(record["answer"]).strip()
        parsed = _extract_mcq_letter(prediction)
        return "MCQ_ACC", float(parsed is not None and parsed == answer_text)

    target_value = _target_value(record)
    if target_value is not None:
        parsed = (_extract_last_number if _decimal_numeric(record) else _extract_last_integer)(prediction)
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
exact_records = [r for r in records if r["metric"] == "Exact_ACC"]
if mcq_records:
    emit(f"MCQ_ACC       {aggregate_mean([r['score'] for r in mcq_records]):.1%}  (n={len(mcq_records)})")
if numeric_records:
    emit(f"Numeric_MRA   {aggregate_mean([r['score'] for r in numeric_records]):.1%}  (n={len(numeric_records)})")
if exact_records:
    emit(f"Exact_ACC     {aggregate_mean([r['score'] for r in exact_records]):.1%}  (n={len(exact_records)})")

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

# Agent runs carry columns a bare-model run doesn't, and they change how the
# score should be read: a row that viewed no frames can only have guessed, and
# a row that ignored the ANSWER: contract was scored by parsing prose, where the
# last-integer rule is unreliable. Errors and timeouts score 0 by design (an
# unanswered question is not a free pass), so their count belongs next to the
# headline number.
if any("images_viewed" in r for r in records):
    emit("\nagent diagnostics")
    errored = [r for r in records if r.get("error")]
    no_frames = [r for r in records if not r.get("images_viewed")]
    no_contract = [r for r in records if not r.get("answer_line_found")]
    emit(f"  {'errored/timed out':<24} {len(errored):>4}/{len(records):<4} (scored 0)")
    emit(f"  {'viewed no frames':<24} {len(no_frames):>4}/{len(records):<4}")
    emit(f"  {'ignored ANSWER: format':<24} {len(no_contract):>4}/{len(records):<4}")

    def mean_of(field):
        vals = [r[field] for r in records if isinstance(r.get(field), (int, float))]
        return sum(vals) / len(vals) if vals else 0.0

    emit(f"  {'mean images viewed':<24} {mean_of('images_viewed'):>7.1f}")
    emit(f"  {'mean reasoning tokens':<24} {mean_of('reasoning_tokens'):>7.0f}")
    emit(f"  {'mean wall seconds':<24} {mean_of('wall_seconds'):>7.1f}")
    spend = sum(r.get("cost_usd") or r.get("cost_usd_estimated") or 0 for r in records)
    estimated = not any(r.get("cost_usd") for r in records)
    emit(f"  {'total spend':<24} ${spend:>6.2f}" + ("  (estimated)" if estimated else ""))

    # Accuracy restricted to rows that actually looked at something, so the
    # headline can be compared against a perception-only subset.
    saw = [r for r in records if r.get("images_viewed")]
    if saw and len(saw) != len(records):
        emit(f"  {'score on frame-viewing rows':<24} "
             f"{aggregate_mean([r['score'] for r in saw]):>7.1%}  (n={len(saw)})")

graded = PREDICTIONS.replace(".jsonl", "_lmms_eval_graded.jsonl")
with open(graded, "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")
print(f"\nwrote {graded}")

summary = PREDICTIONS.replace(".jsonl", "_lmms_eval_summary.txt")
with open(summary, "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"wrote {summary}")
