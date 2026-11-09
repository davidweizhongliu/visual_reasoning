"""Evaluate coding agents, rather than bare models, on the VSTAT subset.

The other scripts here drive a model directly: we sample frames and hand them
over. This one hands an agent nothing but a video path and the question, and
lets it work the problem however it likes -- typically shelling out to ffmpeg,
extracting frames, and viewing them. Both agents can do that: Claude Code reads
images with its Read tool, Codex with its `view_image` tool.

That difference is the point. Neither underlying model accepts video input
(claude-fable-5-1 advertises only image_input/pdf_input; gpt-6-astra only
"text, image"), so *something* has to turn the mp4 into frames. Here the agent
decides how many frames, from where, and whether to go back for more -- so the
score reflects the shipped agent, harness included, not our sampling choices.

Both agents get a byte-identical prompt, the same answer contract, and an
equivalent no-prompt permission posture. Each runs in its own throwaway
directory holding a copy of just the one video under test. The copy matters: the
real dataset directory also contains vstat_qa_clean.json, and an agent that
wandered into it could read the gold answer -- the traces are complete enough to
audit for that.

Every run writes a full trace to <agent_trace_dir>/<agent>/: a verbatim .jsonl
event stream plus a rendered .txt transcript, with every reasoning block, tool
call, and command output kept at full length.

  AGENT=fable python inference/agent_evaluation.py
  AGENT=astra python inference/agent_evaluation.py

Env knobs: AGENT (required), WORKERS, LIMIT, VIDEO, TASKS, QGREP, TIMEOUT,
RESULTS_SUBDIR. Optional-tracking runs can also opt into DEEPSEEK_WASB_SOURCE_VIDEO,
DEEPSEEK_WASB_CSV, and DEEPSEEK_WASB_VIDEO.
"""

import concurrent.futures
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

import yaml
from pathlib import Path

import llm_route

# config.yaml sits in the evaluation/ dir, one level up from inference/, so
# this resolves from any working directory.
EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(EVAL_DIR, "config.yaml")) as f:
    config = yaml.safe_load(f)

# DATASET/TAG let one runner serve several corpora without their results
# colliding: the fable_test_data subset and the full VSTAT tree use different
# video_path conventions, so mixing them in one predictions file would produce a
# resume set spanning two key spaces.
#   DATASET=.../datasets/vstat TAG=full  ->  agent_predictions_astra_full.jsonl
DATASET = os.environ.get("DATASET", config["agent_dataset"])
VIDEO_TOOLS = os.environ.get("AGENT") == "deepseek" and os.environ.get("DEEPSEEK_VIDEO_TOOLS") == "1"
TAG = os.environ.get("TAG", "video_tools_autonomous" if VIDEO_TOOLS else "")
if VIDEO_TOOLS and not TAG:
    raise SystemExit("Set a nonempty TAG for video-tool evaluations to keep baseline results separate")
TMP_DIR = config["agent_tmp_dir"]
TIMEOUT = int(os.environ.get("TIMEOUT", config["agent_timeout"]))
WORKERS = int(os.environ.get("WORKERS", config["agent_workers"]))
SAM3_WAIT_SECONDS = int(os.environ.get("VR_SAM3_WAIT_SECONDS", "0")) if VIDEO_TOOLS else 0
EVIDENCE_MAX_REPAIRS = int(os.environ.get("VR_EVIDENCE_MAX_REPAIRS", "0")) if VIDEO_TOOLS else 0
if not 0 <= EVIDENCE_MAX_REPAIRS <= 20:
    raise SystemExit("VR_EVIDENCE_MAX_REPAIRS must be 0..20")
if not 0 <= SAM3_WAIT_SECONDS <= 86400:
    raise SystemExit("VR_SAM3_WAIT_SECONDS must be 0..86400")
if SAM3_WAIT_SECONDS and TIMEOUT < SAM3_WAIT_SECONDS + 300:
    raise SystemExit("TIMEOUT must exceed VR_SAM3_WAIT_SECONDS by at least 300 seconds; "
                     "use run_deepseek_motion.sh to budget time for all requests")

AGENT = os.environ.get("AGENT")
if AGENT not in config["agents"]:
    raise SystemExit(f"set AGENT to one of {sorted(config['agents'])}")
# VR_AGENT_CMD: another agent command (run_deepseek_bare_sample.sh sets the bare sandbox); default config.yaml.
CLI = os.environ.get("VR_AGENT_CMD") or config["agents"][AGENT]["cmd"]
MODEL = config["agents"][AGENT]["model"]

# One output file and one trace directory per agent (and per TAG), so the
# graders and the transcripts can be pointed at either.
SLUG = f"{AGENT}_{TAG}" if TAG else AGENT
RESULTS_SUBDIR = os.environ.get("RESULTS_SUBDIR", "").strip()
if RESULTS_SUBDIR:
    subdir = Path(RESULTS_SUBDIR)
    if subdir.is_absolute() or any(part in {"", ".", ".."} for part in subdir.parts):
        raise SystemExit("RESULTS_SUBDIR must be a safe relative path")
flat_out = config["agent_out"].replace(".jsonl", f"_{SLUG}.jsonl")
trace_root = config["agent_trace_dir"]
if RESULTS_SUBDIR:
    OUT = os.path.join(os.path.dirname(flat_out), RESULTS_SUBDIR, os.path.basename(flat_out))
    trace_root = os.path.join(os.path.dirname(trace_root), RESULTS_SUBDIR,
                              os.path.basename(trace_root))
else:
    OUT = flat_out
TRACE_DIR = os.path.join(trace_root, SLUG)

# Optional: restrict to one video (VIDEO=carousel-0003-pt2.mp4), a comma-separated
# set of source tasks (TASKS="book,lego"), questions containing a substring
# (QGREP="complete rounds"), or the first N, for smoke tests before committing to
# a full paid run.
VIDEO = os.environ.get("VIDEO")
TASKS_RAW = os.environ.get("TASKS", "")
TASKS = {name.strip() for name in TASKS_RAW.split(",") if name.strip()}
QGREP = os.environ.get("QGREP")
# Optional comma-separated 1-based dataset indices (INDICES=348,349), numbered like INDEX below.
INDICES = {int(i) for i in os.environ.get("INDICES", "").split(",") if i.strip()}
LIMIT = int(os.environ.get("LIMIT", 0))

# "detailed" asks gpt-6-astra for full reasoning summaries; "auto" and "none"
# are the other accepted values if a model rejects it.
CODEX_REASONING_SUMMARY = os.environ.get("CODEX_REASONING_SUMMARY", "detailed")

with open(os.path.join(DATASET, "vstat_qa_clean.json")) as f:
    dataset = json.load(f)

questions = [q for task in dataset["data"].values() for q in task]


# video_id is NOT unique across task folders, so key on the video path plus the
# question text -- same convention as the other scripts here.
def key(q):
    return f"{q['video_path']}::{q['question']}"


# A 1-based index over every question in the QA file, in file order, assigned
# BEFORE any filtering so it does not shift with VIDEO/QGREP/LIMIT or with which
# videos happen to be on disk. It gives trace directories a sort order matching
# the dataset (and so a predictions file sorted by `index`), and makes them
# unique without needing a hash.
INDEX = {key(q): i for i, q in enumerate(questions, 1)}

questions = [q for q in questions if os.path.exists(os.path.join(DATASET, q["video_path"]))]
if TASKS:
    known_tasks = {q["source_task"] for q in questions}
    unknown_tasks = sorted(TASKS - known_tasks)
    if unknown_tasks:
        raise SystemExit("TASKS contains unknown or unavailable source tasks: " + ", ".join(unknown_tasks))
    questions = [q for q in questions if q["source_task"] in TASKS]
if VIDEO:
    questions = [q for q in questions if q["video_path"] == VIDEO]
if QGREP:
    questions = [q for q in questions if QGREP.lower() in q["question"].lower()]
if INDICES:
    missing = sorted(INDICES - {INDEX[key(q)] for q in questions})
    if missing:
        raise SystemExit("INDICES not in the dataset or video missing: " + ", ".join(map(str, missing)))
    questions = [q for q in questions if INDEX[key(q)] in INDICES]
if LIMIT:
    questions = questions[:LIMIT]


def trace_stem(q):
    """Readable, ordered, collision-free directory name for one question.

    `<index>__<task>__<video>`, e.g. 0042__basketball__0001_pt1. The index
    leads so `ls` matches dataset order; the task is included because in the
    full VSTAT tree the identifying part of video_path is the directory
    (videos/youtube/basketball/0001_pt1.mp4) and the basename alone is a bare
    "0001_pt1" that recurs under many tasks. The index also guarantees
    uniqueness, so the question-text hash this used to carry is unnecessary.
    """
    video = os.path.splitext(os.path.basename(q["video_path"]))[0]
    return f"{INDEX[key(q)]:04d}__{q['source_task']}__{video}"


done = set()
if os.path.exists(OUT):
    with open(OUT) as f:
        done = {json.loads(line)["key"] for line in f}
    print(f"resuming, {len(done)} already done")

pending = [q for q in questions if key(q) not in done]
print(f"{AGENT} ({CLI}, {MODEL}): {len(pending)} of {len(questions)} questions to run, "
      f"{WORKERS} at a time, {TIMEOUT}s ceiling each")
print(f"traces -> {TRACE_DIR}")

os.makedirs(TMP_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
os.makedirs(TRACE_DIR, exist_ok=True)

# Trailing "ANSWER: x" line. Agents narrate their reasoning, and that prose
# frequently ends with an unrelated number -- one hand-run answer closed with
# "not any laps from a part 1", which a naive last-integer parse scores as 1.
# An explicit contract avoids marking correct answers wrong. findall + [-1]
# because the agent may quote the format line before honouring it.
ANSWER_LINE = re.compile(r"^[ \t>*-]*ANSWER:\s*(.+?)\s*$", re.M)


PROMPT_SUFFIX = (config["agents"][AGENT].get("prompt_suffix") or "").strip()
# VR_PROMPT_EXTRA_FILE names a text file whose contents go after the suffix and before the
# answer contract: an environment description (Video-Index toolbox) or an ablation prompt.
# Unset, the prompt is unchanged.
PROMPT_EXTRA = ""
if os.environ.get("VR_PROMPT_EXTRA_FILE"):
    with open(os.environ["VR_PROMPT_EXTRA_FILE"]) as f:
        PROMPT_EXTRA = f.read().strip()


def build_prompt(q, video_name):
    """Identical across agents apart from the video filename and an optional
    per-agent suffix. The suffix exists solely to counter behaviour an agent
    actually exhibited (see agents.<name>.prompt_suffix in config.yaml); any
    agent without one gets the original wording unchanged, so results produced
    before a suffix was added remain comparable for those agents."""
    question = q["question"]
    if q["answer_type"] == "mcq":
        # Most questions already embed the options, but some do not.
        if "(A)" not in question:
            options = "\n".join(
                f"({chr(65 + i)}) {c}" for i, c in enumerate(q["choices"])
            )
            question = f"{question}\n\n{options}"
        instruction = "Answer with the letter of the correct option."
    elif q["answer_type"] == "ordering":
        instruction = "Answer with all event labels from earliest to latest, separated by commas."
    elif q["answer_type"] == "count_bucket":
        instruction = "Answer with exactly one of the allowed count answers listed in the question."
    elif q["answer_type"] == "open":
        # Free-form questions (HSS); graded against a rubric by a judge that never sees the trace.
        instruction = "Answer in a few sentences, stating your conclusion and the visual evidence for it, all on the ANSWER line."
    else:
        instruction = "Answer with a single number."

    prompt = (
        f"The video file {video_name} is in your working directory.\n\n"
        f"Watch it and answer this question:\n\n{question}\n\n"
        f"{instruction}\n\n"
        "End your reply with a final line in exactly this form, nothing after it:\n"
        "ANSWER: <your answer>"
    )
    # Appended before the answer-format contract would be lost at the end, so
    # the required final line stays the last thing the model reads.
    if PROMPT_SUFFIX:
        prompt = (
            f"The video file {video_name} is in your working directory.\n\n"
            f"Watch it and answer this question:\n\n{question}\n\n"
            f"{instruction}\n\n{PROMPT_SUFFIX}\n\n"
            "End your reply with a final line in exactly this form, nothing after it:\n"
            "ANSWER: <your answer>"
        )
    if PROMPT_EXTRA:
        marker = "End your reply with a final line in exactly this form, nothing after it:"
        prompt = prompt.replace(marker, f"{PROMPT_EXTRA}\n\n{marker}", 1)
    return prompt


def stream_cli(cmd, cwd, trace_path):
    """Run cmd and tee its JSONL stdout into trace_path as each line arrives.

    Streaming rather than buffering means a run that times out or dies still
    leaves a usable partial trace on disk, which is where the interesting
    failures live. A watchdog timer does the killing, so a silently hung agent
    is caught even though no further lines arrive to check a deadline against.
    """
    events = []
    with open(trace_path, "w") as trace:
        proc = subprocess.Popen(
            # stdin must be closed: `codex exec` treats a piped stdin as extra
            # instructions and blocks indefinitely waiting for EOF, which looks
            # exactly like a hung model (no output, no CPU).
            cmd, cwd=cwd, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        timer = threading.Timer(TIMEOUT, proc.kill)
        timer.start()
        try:
            for line in proc.stdout:
                trace.write(line)
                trace.flush()
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    events.append(json.loads(stripped))
                except json.JSONDecodeError:
                    # Keep non-JSON chatter rather than dropping it.
                    events.append({"_unparsed": stripped})
            proc.wait()
        finally:
            timer.cancel()
        stderr = proc.stderr.read()

    if proc.returncode is not None and proc.returncode < 0:
        raise TimeoutError(f"killed after {TIMEOUT}s")
    if proc.returncode != 0:
        raise RuntimeError(f"exit {proc.returncode}: {stderr.strip()[:400]}")
    return events


def blocks_to_text(content):
    """Render one assistant/user message's content blocks. Nothing is truncated:
    the whole point of the trace is to keep every thought and every command."""
    lines = []
    for block in content if isinstance(content, list) else []:
        kind = block.get("type")
        if kind == "text":
            lines.append(f"[text]\n{block.get('text', '')}")
        elif kind == "thinking":
            # Fable 5.1 never returns its raw chain of thought -- only a
            # summary, and only when display is "summarized". Blocks that come
            # back empty are labelled rather than rendered as a blank heading,
            # so an empty block is visibly "the API withheld this", not "the
            # agent thought nothing".
            thought = block.get("thinking", "")
            lines.append(f"[thinking]\n{thought}" if thought
                         else "[thinking: withheld by API - no summary returned]")
        elif kind == "tool_use":
            args = json.dumps(block.get("input", {}), indent=2)
            lines.append(f"[tool_use: {block.get('name')}]\n{args}")
        elif kind == "tool_result":
            body = block.get("content")
            if not isinstance(body, str):
                body = json.dumps(body, indent=2)
            lines.append(f"[tool_result]\n{body}")
        else:
            lines.append(f"[{kind}]\n{json.dumps(block, indent=2)}")
    return lines


# Frames the agent viewed come back as base64 and accounted for 97% of the
# first trace we rendered -- 2MB of payload around 60KB of reasoning. The .jsonl
# keeps them verbatim (they are the evidence of what the agent actually saw);
# the .txt swaps them for a size marker so the transcript is readable.
BASE64_BLOB = re.compile(r"[A-Za-z0-9+/]{256,}={0,2}")


def elide_base64(text):
    return BASE64_BLOB.sub(
        lambda m: f"<base64 payload: {len(m.group()):,} chars elided>", text
    )


# Codex writes the authoritative transcript here. `codex exec --json` is only a
# partial view: it omits custom_tool_call items, which is where code-mode tool
# calls (`tools.view_image(...)`) live -- so an agent can look at an image
# without the event stream showing anything at all.
CODEX_HOME = os.path.expanduser(os.environ.get("CODEX_HOME", "~/.codex"))


def find_codex_rollout(thread_id):
    """Rollouts are named rollout-<timestamp>-<thread_id>.jsonl. Matching on
    thread_id rather than picking the newest file matters: with WORKERS > 1
    several sessions are open at once and finish interleaved."""
    if not thread_id:
        return None
    hits = glob.glob(
        os.path.join(CODEX_HOME, "sessions", "**", f"*{thread_id}*.jsonl"),
        recursive=True,
    )
    return hits[0] if hits else None


def count_images_viewed(node):
    """Images that actually reached the model. Claude returns them as `image`
    blocks inside tool results; Codex code-mode returns them as `input_image`
    blocks in custom_tool_call_output. A structural walk, deliberately not a
    grep for a tool name -- the tool name is precisely what Codex's --json
    stream leaves out, which is how an earlier version of this script concluded
    the agent never looked at anything."""
    if isinstance(node, dict):
        hit = 1 if node.get("type") in ("image", "input_image") else 0
        return hit + sum(count_images_viewed(v) for v in node.values())
    if isinstance(node, list):
        return sum(count_images_viewed(v) for v in node)
    return 0


def render_trace(events, header):
    """Human-readable transcript. Unrecognised events are pretty-printed whole
    rather than skipped, so the .txt stays a faithful view of the .jsonl even
    when a CLI changes its event schema."""
    lines = [header, "=" * len(header), ""]
    for event in events:
        kind = event.get("type", "?")

        # Claude Code stream-json: assistant/user turns carry content blocks.
        if kind in ("assistant", "user") and isinstance(event.get("message"), dict):
            for rendered in blocks_to_text(event["message"].get("content")):
                lines.append(f"--- {kind} {rendered}")
            continue

        # DeepSeek Harness session log: reasoning and tool calls hang off
        # data.message.content; tool results carry an `image` block per frame
        # the agent actually viewed.
        if kind in ("assistant/message", "tool/result", "user/message"):
            data = event.get("data") or {}
            message = data.get("message") or {}
            for block in message.get("content") or []:
                btype = block.get("type")
                if btype == "reasoning":
                    lines.append(f"--- reasoning\n{block.get('text', '')}")
                elif btype == "tool-call":
                    lines.append(f"--- tool-call: {block.get('name')}\n"
                                 f"{block.get('arguments', '')}")
                elif btype == "tool-result":
                    body = json.dumps(block.get("content"), indent=2)
                    lines.append(f"--- tool-result"
                                 f"{' (ERROR)' if block.get('isError') else ''}\n{body}")
                elif btype == "text":
                    lines.append(f"--- {message.get('role', kind)}\n{block.get('text', '')}")
                else:
                    lines.append(f"--- {btype}\n{json.dumps(block, indent=2)}")
            continue
        if kind == "tool/call":
            d = event.get("data") or {}
            lines.append(f"--- tool/call: {d.get('name')}\n{d.get('arguments', '')}")
            continue

        # Codex session rollout: the real content hangs off "payload". This is
        # the only place code-mode tool calls and viewed images appear.
        payload = event.get("payload")
        if isinstance(payload, dict):
            ptype = payload.get("type", "?")
            if ptype == "custom_tool_call":
                lines.append(f"--- {ptype}: {payload.get('name')}\n"
                             f"{payload.get('input', '')}")
            elif ptype == "custom_tool_call_output":
                body = payload.get("output")
                lines.append(f"--- {ptype}\n"
                             f"{body if isinstance(body, str) else json.dumps(body, indent=2)}")
            elif ptype == "reasoning":
                lines.append(f"--- reasoning\n{payload.get('text', '')}")
            else:
                lines.append(f"--- {kind} [{ptype}]\n{json.dumps(payload, indent=2)}")
            continue

        # Codex --json: the payload of interest hangs off "item".
        item = event.get("item")
        if isinstance(item, dict):
            lines.append(f"--- {kind} [{item.get('type', '?')}]\n"
                         f"{json.dumps(item, indent=2)}")
            continue

        lines.append(f"--- {kind}\n{json.dumps(event, indent=2)}")
    return elide_base64("\n\n".join(lines)) + "\n"


def run_claude(prompt, workdir, trace_path):
    """--bare keeps this machine's CLAUDE.md, hooks, memory and keychain out of
    the run, so the score isn't a function of the operator's local config.
    bypassPermissions is what makes it answer without ever asking.

    --thinking-display summarized asks the API for reasoning summaries. Without
    it the CLI's default leaves most thinking blocks empty (8 of 15 on the first
    carousel run) -- the tokens are spent and billed either way, display only
    controls what comes back, so this changes the trace and not the behaviour.
    """
    events = stream_cli(
        [
            CLI, "-p", prompt,
            "--model", MODEL,
            "--output-format", "stream-json",
            "--verbose",
            "--permission-mode", "bypassPermissions",
            "--thinking-display", "summarized",
            "--bare",
        ],
        workdir, trace_path,
    )

    final = next((e for e in reversed(events) if e.get("type") == "result"), {})
    usage = final.get("usage") or {}
    return events, final.get("result", ""), {
        "cost_usd": final.get("total_cost_usd"),
        "num_turns": final.get("num_turns"),
        "duration_ms": final.get("duration_ms"),
        "usage": usage,
        "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("thinking_tokens"),
        "images_viewed": count_images_viewed(events),
        # stream-json carries the whole conversation, so unlike Codex there is
        # no second, more complete source to reconcile against.
        "trace_complete": True,
    }


def run_codex(prompt, workdir, trace_path):
    """--ignore-user-config is the counterpart to Claude's --bare (auth still
    comes from CODEX_HOME, so the sidebar's API key is picked up).
    --dangerously-bypass-approvals-and-sandbox is the counterpart to
    bypassPermissions: never prompts, and leaves both agents equally
    unrestricted rather than handicapping one with a sandbox the other lacks.
    Each run is confined to a throwaway workdir regardless.

    Deliberately NOT --ephemeral: that suppresses the session rollout, which is
    the only complete transcript. The rollout is copied next to the trace and is
    what gets rendered, because --json alone hides every image the agent viewed.
    """
    last_message = os.path.join(workdir, "_final.txt")
    events = stream_cli(
        [
            CLI, "exec", prompt,
            "-m", MODEL,
            "-C", workdir,
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--json",
            # Counterpart to Claude's --thinking-display summarized: ask for
            # reasoning summaries in the event stream. Logging only -- effort is
            # deliberately left at the shipped default so this doesn't change
            # how hard the agent works.
            "-c", f"model_reasoning_summary={CODEX_REASONING_SUMMARY}",
            "-o", last_message,
        ],
        workdir, trace_path,
    )

    # Codex reports tokens but not dollars, so cost is derived from the
    # published gpt-6-astra rates ($10/MTok in, $50/MTok out, $1/MTok cached)
    # and flagged estimated -- Claude Code returns a real total_cost_usd.
    usage = next(
        (e["usage"] for e in reversed(events)
         if e.get("type") == "turn.completed" and isinstance(e.get("usage"), dict)),
        {},
    )
    meta = {"usage": usage} if usage else {}
    if usage:
        cached = usage.get("cached_input_tokens", 0)
        uncached = max(usage.get("input_tokens", 0) - cached, 0)
        meta["cost_usd_estimated"] = round(
            uncached * 10e-6 + cached * 1e-6 + usage.get("output_tokens", 0) * 50e-6, 6
        )
        meta["reasoning_tokens"] = usage.get("reasoning_output_tokens")

    # Pull the authoritative transcript across from CODEX_HOME and render that
    # instead of the --json stream.
    thread_id = next(
        (e.get("thread_id") for e in events if e.get("type") == "thread.started"), None
    )
    rollout = find_codex_rollout(thread_id)
    render_events = events
    if rollout:
        local = os.path.join(os.path.dirname(trace_path), "rollout.jsonl")
        shutil.copy2(rollout, local)
        with open(local) as f:
            render_events = [json.loads(l) for l in f if l.strip().startswith("{")]
        meta["trace_rollout"] = local
    meta["images_viewed"] = count_images_viewed(render_events)
    meta["trace_complete"] = bool(rollout)

    if os.path.exists(last_message):
        with open(last_message) as f:
            return render_events, f.read().strip(), meta

    # Fall back to the last message-ish event if the file never appeared.
    for event in reversed(events):
        item = event.get("item") or {}
        if item.get("type") in ("agent_message", "assistant_message"):
            return render_events, str(item.get("text") or item.get("content") or "").strip(), meta
    return render_events, "", meta


DSH_PACKAGE = os.environ.get("DSH_PACKAGE", config.get("deepseek_package", "@deepseek-ai/dsh"))
DSH_PATCH = config.get("deepseek_patch")
DSH_HOME = config.get("deepseek_dsh_home")
DSH_VIDEO_TOOL_DIR = os.path.abspath(os.environ.get(
    "DEEPSEEK_VIDEO_TOOL_DIR", os.path.join(EVAL_DIR, "../../tools/video_mcp")))
if VIDEO_TOOLS:
    sys.path.insert(0, DSH_VIDEO_TOOL_DIR)
STAGE_SAM3 = VIDEO_TOOLS and os.environ.get("DEEPSEEK_STAGE_SAM3", "0") == "1"
SAM3_RESULTS_DIR = os.environ.get(
    "DEEPSEEK_SAM3_RESULTS_DIR", os.path.join(DSH_VIDEO_TOOL_DIR, "sam3_outputs")
)
SAM3_INDEX = None
if STAGE_SAM3 and not os.path.isdir(SAM3_RESULTS_DIR):
    if "DEEPSEEK_SAM3_RESULTS_DIR" in os.environ:
        raise SystemExit(f"SAM3 results directory does not exist: {SAM3_RESULTS_DIR}")
    print(f"SAM3 staging disabled: default results directory does not exist: {SAM3_RESULTS_DIR}")
    STAGE_SAM3 = False
if STAGE_SAM3:
    sys.path.insert(0, DSH_VIDEO_TOOL_DIR)
    from sam3_stage import Sam3ResultIndex
    SAM3_INDEX = Sam3ResultIndex(Path(SAM3_RESULTS_DIR))
    print(f"indexed {sum(map(len, SAM3_INDEX.by_hash.values()))} completed SAM3 result(s) "
          f"from {SAM3_RESULTS_DIR}")
    for warning in SAM3_INDEX.skipped:
        print(f"skipping unsafe/invalid SAM3 result: {warning}")


# Explicit opt-in supplemental inputs; the optional-tracking variant owns validation.
WASB_INPUTS = None
if any(os.environ.get(name) for name in
       ("DEEPSEEK_WASB_SOURCE_VIDEO", "DEEPSEEK_WASB_CSV", "DEEPSEEK_WASB_VIDEO")):
    if not VIDEO_TOOLS or Path(DSH_VIDEO_TOOL_DIR).name != "video_mcp_optional_tracking":
        raise SystemExit("WASB inputs require the video_mcp_optional_tracking launcher")
    from wasb_stage import WasbInputs, add_wasb_prompt
    WASB_INPUTS = WasbInputs.from_environment(os.environ)
    # Fail before model calls if a selected question belongs to a different video.
    for selected_video in {q["video_path"] for q in questions}:
        if hashlib.sha256(Path(DATASET, selected_video).read_bytes()).hexdigest() != WASB_INPUTS.source_sha256:
            raise SystemExit("WASB inputs must match every selected evaluation video; set VIDEO")


def add_video_tools_prompt(prompt):
    import tracking_workflow

    evidence = (
        "Video inspection and on-demand tracking tools are available. Decide which objects "
        "need tracking from the question and frames. Use mcp__video__sam3_submit with your "
        "chosen text prompts, or a point_xy and prompt_frame selected from original frames "
        "or a candidate you selected with video_motion_candidates and reviewed with "
        "mcp__video__video_motion_inspect (submit motion_report_id and candidate_id). "
        "Submission starts or reuses a Slurm GPU job. Await the tool response; blocking mode "
        "can hold it through a long queue. If it returns pending, use mcp__video__sam3_status "
        "and wait for completion. Do not finalize while a requested job is unresolved. Then use "
        "mcp__video__sam3_tracks with the completed results_path. Never treat a pending "
        "request as tracking evidence. Tracks may drift; verify against original frames.\n\n"
    )
    # A replica may supply its own introduction; existing harnesses retain theirs.
    evidence = getattr(tracking_workflow, "VIDEO_TOOLS_INTRO", evidence) + tracking_workflow.TRACKING_GUIDANCE
    marker = "End your reply with a final line in exactly this form, nothing after it:"
    if marker not in prompt:
        raise ValueError("answer contract marker missing from prompt")
    return prompt.replace(marker, f"{evidence}\n\n{marker}", 1)


def add_staged_results_prompt(prompt, staged):
    if not staged:
        return prompt
    paths = "\n".join(f"- {path}" for path in staged)
    evidence = (
        "Precomputed SAM3 tracking results for this exact video are available:\n"
        f"{paths}\n"
        "Use mcp__video__sam3_tracks with one of these result paths when identity or "
        "mask evidence could help. Track labels and motion seeds are hypotheses, may "
        "drift or be incorrect, and do not by themselves establish an event. Compare "
        "them with the original video frames."
    )
    marker = "End your reply with a final line in exactly this form, nothing after it:"
    if marker not in prompt:
        raise ValueError("answer contract marker missing from prompt")
    return prompt.replace(marker, f"{evidence}\n\n{marker}", 1)


def find_dsh_session(workdir):
    """Select the parent session; delegated agents share its workspace directory."""
    if not DSH_HOME:
        return None
    mangled = "--" + workdir.strip("/").replace("/", "-") + "--"
    # v4 is used by current published builds; prefer it over an older file for
    # the same session after migration. Never select a delegated child.
    by_directory = {}
    for version in (3, 4):
        for path in glob.glob(os.path.join(DSH_HOME, "sessions", mangled, "*",
                                          f"session.v{version}.jsonl.zstd")):
            by_directory[os.path.dirname(path)] = path
    hits = list(by_directory.values())
    roots = []
    for path in hits:
        raw = subprocess.run(["zstd", "-dc", path], capture_output=True,
                             check=True, timeout=30).stdout
        header = json.loads(raw.splitlines()[0])
        if (header.get("type") == "session" and not header.get("parentSession")
                and not header.get("delegationDepth", 0)):
            roots.append(path)
    if len(roots) > 1 or (hits and not roots):
        raise RuntimeError("Cannot uniquely identify the parent DeepSeek session")
    return roots[0] if roots else None


def unresolved_sam3_requests(meta):
    """Audit whether the model received terminal results for all requested jobs."""
    terminal = {"complete", "failed", "submission_failed"}
    return [r.get("request_id", "unknown") for r in meta.get("sam3_requests", [])
            if r.get("status") not in terminal]


def stop_deepseek_process(proc):
    """Stop the isolated local harness group; submitted Slurm jobs live separately."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_deepseek(prompt, workdir, trace_path, video_name=None):
    """DeepSeek Harness headless. stdout is the final message and stderr is
    diagnostics, but neither is the real record: the authoritative transcript is
    a zstd-compressed JSONL session log under DSH_HOME, carrying every reasoning
    block, tool call, tool result, per-step usage, and -- unlike Codex -- the
    provider/model that actually served each message.

    The full durable session log is decompressed next to the trace. Unlike
    bounded --json projections, it preserves complete tool payloads and reasoning.
    """
    env = dict(os.environ)
    if DSH_HOME:
        env["DSH_HOME"] = DSH_HOME

    # These agents write their own numpy to analyse frames, and numpy's BLAS
    # spawns one thread per core: a single question was observed at 1104% CPU
    # and 37.9GB RSS, and three of those concurrently would exceed the ~108GB
    # cgroup memory cap and OOM the runner itself. Capping the thread pools
    # bounds the blast radius without constraining what the agent may compute.
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    })

    cmd = [CLI, "-y", DSH_PACKAGE, "--profile", "headless"]
    if DSH_PATCH:
        cmd += ["--patch", DSH_PATCH]
    if VIDEO_TOOLS:
        python = os.environ.get("VR_VIDEO_PYTHON", os.path.join(DSH_VIDEO_TOOL_DIR, ".venv/bin/python"))
        if not os.path.isfile(python):
            raise RuntimeError("Video MCP environment is missing; see tools/video_mcp/README.md")
        env["VR_VIDEO_TOOL_DIR"] = DSH_VIDEO_TOOL_DIR
        env["VR_VIDEO_PYTHON"] = python
        cmd += ["--patch", os.path.join(DSH_VIDEO_TOOL_DIR, "deepseek.patch.yml")]
    # OpenRouter route (llm_route.py): its patch goes last so it sets the model.
    cmd += llm_route.dsh_patch_args(env)
    trace_dir = os.path.dirname(trace_path)
    stdout_path = os.path.join(trace_dir, "stdout.txt")
    stderr_path = os.path.join(trace_dir, "stderr.txt")
    if VIDEO_TOOLS:
        from evidence_repair import run_repair_loop
        if video_name is None:
            raise ValueError("Evidence repair requires the copied source video name")
        raw, meta = run_repair_loop(cmd, prompt, workdir, trace_dir, env, TIMEOUT, video_name,
                                    find_dsh_session, stop_deepseek_process, EVIDENCE_MAX_REPAIRS)
    else:
        cmd.append(prompt)

        # stdout is the final message and only appears at the end, but stderr
        # carries progress. It is pointed straight at a file so the OS writes it
        # live: a long run stays observable, and a killed one still leaves partial
        # evidence on disk. Buffering both in memory would make a slow run
        # indistinguishable from a hang, which is the mistake this replaces.
        meta = {}
        with open(stderr_path, "w") as errfile:
            proc = subprocess.Popen(
                cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=errfile, text=True, start_new_session=True,
            )
            # Watchdog rather than a deadline checked on output: a silently hung
            # run produces nothing to check against.
            timer = threading.Timer(TIMEOUT, stop_deepseek_process, args=(proc,))
            timer.start()
            try:
                stdout, _ = proc.communicate()
            finally:
                timer.cancel()

        with open(stdout_path, "w") as f:
            f.write(stdout or "")

        # Timeout stops npx, Node, and the local MCP server together so inherited
        # stdout pipes cannot keep communicate() blocked. Preserve any final answer
        # already emitted, mark the timeout, and apply the unresolved-SAM3 guard below.
        killed = proc.returncode is not None and proc.returncode < 0
        if killed and not ANSWER_LINE.search(stdout or ""):
            raise TimeoutError(f"killed after {TIMEOUT}s, no answer on stdout")
        if killed:
            meta["timed_out"] = True
        # A killed process exits non-zero (-9), so the generic failure check below
        # must not also fire on it -- otherwise the answer just rescued above is
        # discarded a second time, which is exactly what happened on the first
        # clean run: 5 of 6 "failures" had a complete answer sitting in stdout.
        elif proc.returncode != 0:
            with open(stderr_path) as f:
                tail = f.read()[-400:]
            raise RuntimeError(f"exit {proc.returncode}: {tail.strip()}")
        raw = (stdout or "").strip()

    session = find_dsh_session(workdir)
    events = []
    if session:
        local = os.path.join(os.path.dirname(trace_path), "session.jsonl")
        with open(local, "wb") as out:
            subprocess.run(["zstd", "-dc", session], stdout=out, check=True)
        with open(local) as f:
            events = [json.loads(l) for l in f if l.strip().startswith("{")]
        meta["trace_session"] = local

    usage = {"inputTokens": 0, "outputTokens": 0, "cacheReadTokens": 0}
    models, steps = set(), 0
    for event in events:
        if event.get("type") != "assistant/message":
            continue
        steps += 1
        for field, value in (event["data"].get("usage") or {}).items():
            if field in usage:
                usage[field] += value
        source = (event["data"].get("message") or {}).get("source") or {}
        if source.get("model"):
            models.add(source["model"])

    meta.update({
        "usage": usage,
        "num_turns": steps,
        "images_viewed": count_images_viewed(events),
        "reasoning_tokens": None,  # dsh reports no separate reasoning count
        # Attested by the transcript rather than by what we asked for.
        "model_served": sorted(models) or None,
        "harness_package": DSH_PACKAGE,
        "external_video_tools": VIDEO_TOOLS,
        "trace_complete": bool(session),
    })
    # Flash-series rates from config, not Astra's. Cache hits are ~50x cheaper
    # than misses and dominate the token count on long agentic runs, so that one
    # rate drives almost the whole figure. Peak hours bill at double, and the
    # peak windows are not pinned down here, so both bounds are recorded and the
    # true cost lies between them.
    rates = config.get("deepseek_rates_per_mtok") or {}
    offpeak = (
        usage["cacheReadTokens"] * rates.get("cache_hit", 0) / 1e6
        + max(usage["inputTokens"], 0) * rates.get("cache_miss", 0) / 1e6
        + usage["outputTokens"] * rates.get("output", 0) / 1e6
    )
    meta["cost_usd_offpeak"] = round(offpeak, 6)
    meta["cost_usd_peak"] = round(offpeak * config.get("deepseek_peak_multiplier", 2), 6)
    return events, raw, meta


RUNNERS = {"fable": run_claude, "astra": run_codex, "deepseek": run_deepseek}

write_lock = threading.Lock()
out_file = open(OUT, "a")
counter = {"n": 0}


def evaluate(q):
    video_name = os.path.basename(q["video_path"])
    # One directory per question rather than a flat pile: a video carries
    # several questions and each produces two or three files, so the flat
    # layout interleaved unrelated runs.
    trace_dir = os.path.join(TRACE_DIR, trace_stem(q))
    os.makedirs(trace_dir, exist_ok=True)
    trace_jsonl = os.path.join(trace_dir, "events.jsonl")
    trace_txt = os.path.join(trace_dir, "transcript.txt")
    workdir = os.path.join(TMP_DIR, f"{AGENT}_{uuid.uuid4().hex}")
    os.makedirs(workdir, exist_ok=True)

    started = time.monotonic()
    events, raw, meta, error = [], "", {}, None
    try:
        # Copy rather than symlink: a symlink leaks the dataset directory, which
        # holds the answer key, to anything that calls readlink.
        source_video = os.path.join(DATASET, q["video_path"])
        shutil.copy2(source_video, os.path.join(workdir, video_name))
        staged = SAM3_INDEX.stage(Path(source_video), Path(workdir)) if SAM3_INDEX else []
        prompt = add_staged_results_prompt(build_prompt(q, video_name), staged)
        if VIDEO_TOOLS:
            prompt = add_video_tools_prompt(prompt)
        wasb_manifest = None
        if WASB_INPUTS is not None:
            wasb_manifest = WASB_INPUTS.stage(Path(workdir) / video_name, Path(workdir), Path(trace_dir))
            prompt = add_wasb_prompt(prompt, wasb_manifest)
            meta["wasb_inputs"] = wasb_manifest
            (Path(trace_dir) / "initial_prompt.txt").write_text(prompt + "\n")
        if VIDEO_TOOLS:
            events, raw, run_meta = run_deepseek(prompt, workdir, trace_jsonl, video_name)
            meta.update(run_meta)
        else:
            events, raw, meta = RUNNERS[AGENT](prompt, workdir, trace_jsonl)
        if staged:
            meta["sam3_results"] = staged
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        # stream_cli already flushed whatever arrived before the failure.
        if os.path.exists(trace_jsonl):
            with open(trace_jsonl) as f:
                events = [json.loads(l) for l in f if l.strip().startswith("{")]
    finally:
        request_log = Path(workdir) / "sam3_requests.json"
        if request_log.is_file() and not request_log.is_symlink():
            try:
                meta["sam3_requests"] = json.loads(request_log.read_text())["requests"]
                shutil.copy2(request_log, Path(trace_dir) / "sam3_requests.json")
            except (OSError, ValueError, KeyError) as exc:
                meta["sam3_request_log_error"] = str(exc)
        d4rt_log = Path(workdir) / "d4rt_requests.json"
        if d4rt_log.is_file() and not d4rt_log.is_symlink():
            try:
                meta["d4rt_requests"] = json.loads(d4rt_log.read_text())["requests"]
                shutil.copy2(d4rt_log, Path(trace_dir) / "d4rt_requests.json")
                # D4RT arrays are compact; retain their exact staged copies in the trace.
                from video_evidence import artifact_path
                for request in meta["d4rt_requests"]:
                    relative = request.get("results_path")
                    if relative and request.get("status") == "complete":
                        if not re.fullmatch(r"[0-9a-f]{64}", request["request_id"]):
                            raise ValueError("Invalid D4RT request ID")
                        root = artifact_path(Path(workdir), relative)
                        for name in ("manifest.json", "tracks.npz"):
                            source = artifact_path(Path(workdir), root / name)
                            destination = Path(trace_dir) / "d4rt_results" / request["request_id"] / name
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(source, destination)
            except (OSError, ValueError, KeyError) as exc:
                meta["video_evidence_log_error"] = "D4RT preservation failed: " + str(exc)
        motion_log = Path(workdir) / "motion_requests.json"
        if motion_log.is_file() and not motion_log.is_symlink():
            try:
                motion_audit = json.loads(motion_log.read_text())
                meta["motion_events"] = motion_audit["events"]
                shutil.copy2(motion_log, Path(trace_dir) / "motion_requests.json")
            except (OSError, ValueError, KeyError) as exc:
                meta["motion_request_log_error"] = str(exc)
        if VIDEO_TOOLS:
            try:
                from video_evidence import preserve_evidence
                evidence_summary = preserve_evidence(workdir, trace_dir)
                if evidence_summary is not None:
                    meta["video_evidence"] = evidence_summary
            except (OSError, ValueError, KeyError) as exc:
                meta["video_evidence_log_error"] = str(exc)
        shutil.rmtree(workdir, ignore_errors=True)

    if SAM3_WAIT_SECONDS:
        unresolved = unresolved_sam3_requests(meta)
        if unresolved or meta.get("sam3_request_log_error"):
            meta["sam3_wait_incomplete"] = True
            meta["unresolved_sam3_requests"] = unresolved
            error = error or ("SAM3PendingError: no terminal result received for requested SAM3 jobs: "
                              + ", ".join(unresolved) if unresolved else
                              "SAM3AuditError: unable to verify the SAM3 request audit")

    if VIDEO_TOOLS and (meta.get("evidence_gate", {}).get("status") not in {"accepted", "accepted_with_uncertainty"}
                        or meta.get("video_evidence_log_error")):
        meta["evidence_unresolved"] = True
        error = error or ("EvidenceUnresolved: " + json.dumps(meta.get("evidence_gate", {})))

    if VIDEO_TOOLS:
        meta["evidence_rating"] = meta.get("evidence_gate", {}).get("evidence_rating", "invalid")
        meta["answer_uncertain"] = meta.get("evidence_gate", {}).get("status") == "accepted_with_uncertainty"

    header = (f"{AGENT} / {MODEL} | {video_name} | {q['source_task']}\n"
              f"Q: {q['question']}\n"
              f"gold: {q['answer']!r}"
              + (f"\nERROR: {error}" if error else ""))
    with open(trace_txt, "w") as f:
        f.write(render_trace(events, header))

    matches = ANSWER_LINE.findall(raw)
    # Keep the full reply as the prediction when the contract was ignored, so
    # the graders' own extractors still have something to work with.
    prediction = matches[-1].strip() if matches else raw
    if meta.get("sam3_wait_incomplete") or meta.get("evidence_unresolved"):
        prediction = ""  # Keep raw_response for diagnosis, but do not score a premature guess.

    record = {
        # Dataset-order position, mirrored in the trace directory name. Rows are
        # appended in completion order, which under WORKERS>1 is not dataset
        # order -- sort by this to line the file up with `ls` of the traces.
        "index": INDEX[key(q)],
        "key": key(q),
        "agent": AGENT,
        "model": MODEL,
        "video_id": q["video_id"],
        "video_path": q["video_path"],
        "video_source": q["video_source"],
        "source_task": q["source_task"],
        "answer_type": q["answer_type"],
        "answer": q["answer"],
        "prediction": prediction,
        "answer_line_found": bool(matches),
        "raw_response": raw,
        "wall_seconds": round(time.monotonic() - started, 1),
        "trace_jsonl": trace_jsonl,
        "trace_txt": trace_txt,
        "error": error,
        **meta,
    }

    with write_lock:
        out_file.write(json.dumps(record) + "\n")
        out_file.flush()
        counter["n"] += 1
        status = error or f"{prediction!r} (gold {q['answer']!r})"
        print(f"[{counter['n']}/{len(pending)}] {video_name} "
              f"{record['wall_seconds']}s: {status}", flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
    list(pool.map(evaluate, pending))

out_file.close()
print(f"\nwrote {OUT}")
