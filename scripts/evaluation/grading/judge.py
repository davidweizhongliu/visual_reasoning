"""Normalise messy agent replies into bare answers with a cheap model, so the
real scorer doesn't have to guess.

Why this exists: both graders here are string matchers. `grade.py` wants exact
equality, and `grade_lmms_eval.py` takes the LAST integer / LAST [A-D] in the
text. Those rules are fine for a terse VLM but wrong for an agent that writes
prose -- "Option C" scores 0 under grade.py because the first capital is "O",
and a reply ending "...not any laps from a part 1" extracts 1 instead of 3.

Deliberately an EXTRACTOR, not a judge. The model never sees the gold answer;
it is asked only what the agent's final answer was. Correctness is then decided
by the existing scorer, in code:

  - no judge bias, because the model cannot know which answer would be "right"
  - Numeric_MRA partial credit stays exact arithmetic, not a model's opinion
  - scores remain comparable to the official VSTAT numbers

Output is a predictions file with `prediction` replaced by the extracted value
(originals kept as `prediction_original`), so it feeds the normal scorer:

  python grading/judge.py results/agent_predictions_fable.jsonl
  python grading/grade_lmms_eval.py results/agent_predictions_fable_judged.jsonl

Env knobs: JUDGE_MODEL, WORKERS, REPLY_CHARS.
"""

import concurrent.futures
import json
import os
import re
import sys
import threading
import time

import requests
import yaml

EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(EVAL_DIR, "config.yaml")) as f:
    config = yaml.safe_load(f)

# Haiku 4.5 at $1/$5 per MTok: 154 extractions cost well under a dollar, and
# pulling a number out of a paragraph does not need a frontier model.
MODEL = os.environ.get("JUDGE_MODEL", config.get("judge_model", "claude-haiku-4-5"))
WORKERS = int(os.environ.get("WORKERS", 8))
# The final answer is at the end of the reply, so only the tail is needed.
REPLY_CHARS = int(os.environ.get("REPLY_CHARS", 4000))

API_KEY = os.environ.get("ANTHROPIC_API_KEY")
if not API_KEY:
    raise SystemExit("ANTHROPIC_API_KEY is not set")

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
PREDICTIONS = sys.argv[1]
OUT = PREDICTIONS.replace(".jsonl", "_judged.jsonl")

with open(PREDICTIONS) as f:
    records = [json.loads(line) for line in f]
print(f"{len(records)} records from {os.path.basename(PREDICTIONS)}, model {MODEL}")

SYSTEM = (
    "You extract the final answer from a transcript reply. You are given a "
    "question that was asked about a video and the reply that was produced. "
    "Report only what the reply concluded -- never solve the question "
    "yourself, and never judge whether the reply is right or wrong.\n\n"
    "Respond in exactly this form, two lines, nothing else:\n"
    "ANSWER: <the final answer, bare>\n"
    "CONFIDENCE: <high|low>\n\n"
    "Rules for ANSWER:\n"
    "- For a multiple-choice question, give the single letter A, B, C or D.\n"
    "- For a numeric question, give digits only, with a leading minus if "
    "negative. No words, units, commas or trailing period.\n"
    "- If the reply states no final answer at all, write NONE.\n"
    "Use CONFIDENCE: low when the reply is ambiguous, self-contradictory, or "
    "you had to guess which of several numbers was the final answer."
)

EXTRACT = re.compile(r"^ANSWER:\s*(.+?)\s*$", re.M)
CONFIDENCE = re.compile(r"^CONFIDENCE:\s*(high|low)\s*$", re.M | re.I)

lock = threading.Lock()
counter = {"n": 0, "spend_tokens": [0, 0]}


def ask_judge(record):
    """One extraction call. Retries on rate limits and transient 5xx; a request
    that still fails leaves the original prediction untouched rather than
    silently scoring the row as wrong."""
    question = record["key"].partition("::")[2] or record.get("question", "")
    reply = (record.get("raw_response") or record.get("prediction") or "")[-REPLY_CHARS:]
    kind = "multiple-choice" if record.get("answer_type") == "mcq" else "numeric"
    choices = record.get("choices") or []
    options = ("\nOptions: " + "; ".join(
        f"({chr(65 + i)}) {c}" for i, c in enumerate(choices))) if choices else ""

    body = {
        "model": MODEL,
        "max_tokens": 64,
        # Greedy: the same reply must always normalise to the same answer, or
        # re-running the grader would move the score.
        "temperature": 0,
        "system": SYSTEM,
        "messages": [{
            "role": "user",
            "content": (f"Question ({kind}):{options}\n{question}\n\n"
                        f"--- reply ---\n{reply}\n--- end reply ---"),
        }],
    }

    for attempt in range(5):
        try:
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": API_KEY,
                         "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json=body, timeout=60,
            )
            if resp.status_code in (429, 500, 502, 503, 529):
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            payload = resp.json()
            text = "".join(b.get("text", "") for b in payload.get("content", []))
            usage = payload.get("usage", {})
            return text, usage
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("exhausted retries")


def normalise(record):
    # Technical failures and explicit abstentions are not rescued from raw text.
    if record.get("evidence_unresolved") or record.get("sam3_wait_incomplete"):
        record.update(prediction_original=record.get("prediction"), prediction="",
                      judge_raw="", judge_confidence=None, judge_error=None,
                      judge_extracted=False, judge_skipped="unresolved_tool_evidence")
        with lock:
            counter["n"] += 1
        return record
    gate = record.get("evidence_gate", {})
    if (gate.get("status") == "accepted_with_uncertainty" and record.get("prediction")
            and record["prediction"] == gate.get("answer")
            and record["prediction"] != "INSUFFICIENT_EVIDENCE"):
        record.update(prediction_original=record["prediction"], judge_raw="",
                      judge_confidence=None, judge_error=None, judge_extracted=False,
                      judge_skipped="explicit_answer_with_uncertainty")
        with lock:
            counter["n"] += 1
        return record
    try:
        text, usage = ask_judge(record)
        error = None
    except Exception as e:
        text, usage, error = "", {}, f"{type(e).__name__}: {e}"

    extracted = EXTRACT.search(text)
    confidence = CONFIDENCE.search(text)
    value = extracted.group(1).strip() if extracted else None

    record["prediction_original"] = record.get("prediction")
    record["judge_raw"] = text
    record["judge_confidence"] = confidence.group(1).lower() if confidence else None
    record["judge_error"] = error

    if value and value.upper() != "NONE":
        record["prediction"] = value
        record["judge_extracted"] = True
    else:
        # NONE means the reply really had no answer; keep it empty so the
        # scorer records a miss. A failed call keeps the original string so a
        # judge outage cannot quietly zero out a row.
        record["prediction"] = "" if value else record.get("prediction", "")
        record["judge_extracted"] = False

    with lock:
        counter["n"] += 1
        counter["spend_tokens"][0] += usage.get("input_tokens", 0)
        counter["spend_tokens"][1] += usage.get("output_tokens", 0)
        if record["prediction"] != record["prediction_original"]:
            print(f"[{counter['n']}/{len(records)}] {record['video_path']}: "
                  f"{record['prediction_original']!r} -> {record['prediction']!r}",
                  flush=True)
    return record


with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
    judged = list(pool.map(normalise, records))

with open(OUT, "w") as f:
    for record in judged:
        f.write(json.dumps(record) + "\n")

changed = sum(1 for r in judged if r["prediction"] != r["prediction_original"])
low = sum(1 for r in judged if r.get("judge_confidence") == "low")
failed = sum(1 for r in judged if r.get("judge_error"))
tokens_in, tokens_out = counter["spend_tokens"]
print(f"\nrewrote {changed}/{len(judged)} predictions, {low} low-confidence, "
      f"{failed} judge errors")
print(f"judge spend: {tokens_in:,} in + {tokens_out:,} out "
      f"= ${tokens_in * 1e-6 + tokens_out * 5e-6:.4f}")
print(f"wrote {OUT}")
