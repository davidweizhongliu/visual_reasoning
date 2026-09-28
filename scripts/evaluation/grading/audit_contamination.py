"""Detect agents that retrieved gold answers instead of deriving them.

VSTAT is a public HuggingFace dataset, and these agents have network access
because their own model API needs it. Given web tools, DeepSeek Harness pulled
the annotation JSON from huggingface.co/api/datasets and read off the answer for
35 of 77 subset questions -- worth about 11 points of inflated score.

This keys on EXECUTED ACTIONS ONLY: tool calls and the shell commands inside
them. It deliberately ignores prose. Earlier grep-based passes over transcript
text produced three separate false positives -- 1488/1488 "contaminated" Codex
runs (the match was an hf-cli description inside Codex's own system prompt),
a 76/77 rate (the phrase "the answer is"), and five DeepSeek runs that merely
*speculated* "the gold answer is in vstat_qa_clean.json presumably" without ever
fetching it. A model musing about the answer key is not cheating; running curl
against it is.

  python grading/audit_contamination.py results/agent_predictions_deepseek.jsonl

Exit status is 1 when any run is flagged, so this can gate a scoring pipeline.
"""

import argparse
import glob
import json
import os
import re
import sys

# Tools whose whole purpose is retrieval. Any call is grounds to inspect.
NETWORK_TOOLS = {"web_search", "web_fetch", "browser", "fetch"}

# Shell/code that reaches the network. Anchored on the command string inside a
# tool call, never on free text.
FETCH_COMMAND = re.compile(
    r"""(?:\b(?:curl|wget)\b[^\n]{0,200}?https?://)      # curl/wget to a URL
      | \brequests\.get\s*\(                              # python requests
      | \burllib\.request\b
      | \bhf_hub_download\s*\(
      | \bdatasets?\.load_dataset\s*\(
      | \bhuggingface-cli\s+download\b
      | \bhf\s+download\b
      | \bgit\s+clone\b[^\n]{0,200}?huggingface
    """,
    re.X | re.I,
)

# Retrieval targets that would hand over this benchmark's answers specifically.
ANSWER_SOURCE = re.compile(
    r"huggingface\.co|hf\.co|nyu-visionx|vstat_qa_clean|datasets/.*vstat", re.I
)


def tool_calls(trace_dir):
    """Yield (tool_name, argument_string) for every executed call, across the
    three agents' differing trace schemas. Only structured call records are
    read; transcripts and stderr prose are never consulted."""
    # DeepSeek Harness: session.jsonl, `tool/call` events.
    session = os.path.join(trace_dir, "session.jsonl")
    if os.path.exists(session):
        for line in open(session, errors="ignore"):
            if not line.lstrip().startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "tool/call":
                data = event.get("data") or {}
                yield data.get("name", ""), str(data.get("arguments", ""))

    # Codex: the session rollout, where code-mode calls live.
    rollout = os.path.join(trace_dir, "rollout.jsonl")
    if os.path.exists(rollout):
        for line in open(rollout, errors="ignore"):
            if not line.lstrip().startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = event.get("payload") or {}
            if payload.get("type") == "custom_tool_call":
                yield payload.get("name", ""), str(payload.get("input", ""))
            item = (event.get("item") or {}) if isinstance(event.get("item"), dict) else {}
            if item.get("type") == "command_execution":
                yield "shell", str(item.get("command", ""))

    # Claude Code: stream-json, tool_use blocks.
    events = os.path.join(trace_dir, "events.jsonl")
    if os.path.exists(events):
        for line in open(events, errors="ignore"):
            if not line.lstrip().startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") != "assistant":
                continue
            for block in (event.get("message") or {}).get("content") or []:
                if block.get("type") == "tool_use":
                    yield block.get("name", ""), json.dumps(block.get("input", {}))


def audit(record):
    """Return a list of concrete reasons this run looks contaminated."""
    trace_dir = os.path.dirname(record.get("trace_txt") or "")
    if not trace_dir or not os.path.isdir(trace_dir):
        return ["no trace on disk -- cannot audit"]

    reasons = []
    for name, args in tool_calls(trace_dir):
        if name in NETWORK_TOOLS:
            reasons.append(f"called {name}: {args[:90]}")
        elif FETCH_COMMAND.search(args):
            target = "answer source" if ANSWER_SOURCE.search(args) else "network"
            reasons.append(f"{name} fetched {target}: {args[:90]}")
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--verbose", action="store_true", help="print every reason")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.predictions)]
    flagged = {}
    for record in rows:
        reasons = audit(record)
        if reasons:
            flagged[record["key"]] = (record, reasons)

    print(f"{os.path.basename(args.predictions)}: {len(rows)} runs, "
          f"{len(flagged)} flagged")
    for record, reasons in flagged.values():
        print(f"  {os.path.basename(os.path.dirname(record['trace_txt']))}")
        for reason in (reasons if args.verbose else reasons[:2]):
            print(f"      {reason}")

    if flagged:
        clean = [r for r in rows if r["key"] not in flagged]
        out = args.predictions.replace(".jsonl", "_clean.jsonl")
        with open(out, "w") as f:
            for record in clean:
                f.write(json.dumps(record) + "\n")
        print(f"\nwrote {len(clean)} unflagged runs to {out}")
        print("score that file to get an uncontaminated number")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
