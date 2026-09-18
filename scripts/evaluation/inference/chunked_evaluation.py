"""Evaluate by splitting each video into contiguous chunks of consecutive
frames and summing the per-chunk answers.

The regular evaluation samples num_frames frames spread across the whole
video, so events between samples are never seen. Here every frame is fed to
the model exactly once, which separates "missed the event" from "saw it and
counted wrong".

Only valid for additive count questions: summing "how many *different*
players" would double-count anyone appearing in two chunks.
"""

import json
import os
import re

import torch
import yaml
from decord import VideoReader
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# config.yaml sits in the evaluation/ dir, one level up from inference/, so
# this resolves from any working directory.
EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(EVAL_DIR, "config.yaml")) as f:
    config = yaml.safe_load(f)

MODEL = config["model"]
DATASET = config["dataset"]
MAX_PIXELS = config["max_pixels"]
MAX_NEW_TOKENS = config["max_new_tokens"]

# 448 frames at max_pixels=1605632 peaks at 60GiB of an 80GiB card; 384 leaves
# headroom. OVERLAP re-shows the last N frames of the previous chunk so an
# event straddling a boundary is not lost -- it can also cause double counting,
# so 0 is the conservative default.
CHUNK_FRAMES = int(os.environ.get("CHUNK_FRAMES", 384))
OVERLAP = int(os.environ.get("OVERLAP", 0))
TASK = os.environ.get("TASK", "basketball")
# Optional: restrict to one video, e.g. VIDEO=basketball/0001_pt3.mp4
VIDEO = os.environ.get("VIDEO")
name = f"chunked_{TASK}_{CHUNK_FRAMES}f"
if VIDEO:
    name += "_" + os.path.basename(VIDEO).replace(".mp4", "")
OUT = os.path.join(EVAL_DIR, "results", name + ".jsonl")

with open(os.path.join(DATASET, "vstat_qa_clean.json")) as f:
    dataset = json.load(f)

# Additive counts only: exclude set-valued ("different"/"distinct") and
# extremum ("maximum") questions, which do not sum across chunks.
questions = [
    q
    for q in dataset["data"][TASK]
    if q["answer_type"] == "numeric"
    and not re.search(r"different|distinct|maximum", q["question"], re.I)
    and os.path.exists(os.path.join(DATASET, q["video_path"]))
    and (VIDEO is None or q["video_path"].endswith(VIDEO))
]
print(f"{TASK}{'/' + VIDEO if VIDEO else ''}: {len(questions)} additive questions, "
      f"chunk={CHUNK_FRAMES} overlap={OVERLAP}")

done = set()
if os.path.exists(OUT):
    with open(OUT) as f:
        done = {json.loads(line)["key"] for line in f}
    print(f"resuming, {len(done)} already done")

model = AutoModelForImageTextToText.from_pretrained(
    MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
processor.video_processor.max_pixels = MAX_PIXELS
tokenizer = processor.tokenizer


def ask(frames, question):
    """Run one chunk of consecutive frames and return the raw answer."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": f"{question}\n\nAnswer with a single number only."},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    # Passing a path would let the processor resample; passing a list of frames
    # as one "video" keeps our exact chunk. It must go through the main
    # processor so the <video> placeholder is expanded to match the features.
    inputs = processor(text=[text], videos=[frames], return_tensors="pt", padding=True)
    inputs = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(
        output[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True
    )[0].strip()


def as_number(text):
    match = re.search(r"-?\d+", text)
    return int(match.group()) if match else None


with open(OUT, "a") as out:
    for i, q in enumerate(questions, 1):
        key = f"{q['video_path']}::{q['question']}"
        if key in done:
            continue

        reader = VideoReader(os.path.join(DATASET, q["video_path"]))
        total = len(reader)
        step = max(1, CHUNK_FRAMES - OVERLAP)
        starts = list(range(0, total, step))

        try:
            per_chunk = []
            for start in starts:
                indices = list(range(start, min(start + CHUNK_FRAMES, total)))
                frames = [
                    Image.fromarray(f).convert("RGB")
                    for f in reader.get_batch(indices).asnumpy()
                ]
                per_chunk.append(ask(frames, q["question"]))
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[{i}/{len(questions)}] {q['video_path']} FAILED: {type(e).__name__}: {e}", flush=True)
            torch.cuda.empty_cache()
            continue

        numbers = [as_number(p) for p in per_chunk]
        summed = sum(n for n in numbers if n is not None)

        out.write(json.dumps({
            "key": key,
            "video_id": q["video_id"],
            "video_path": q["video_path"],
            "source_task": q["source_task"],
            "answer": q["answer"],
            "total_frames": total,
            "chunks": len(starts),
            "chunk_predictions": per_chunk,
            "prediction": str(summed),
        }) + "\n")
        out.flush()
        print(f"[{i}/{len(questions)}] {q['video_id']}: {numbers} -> {summed} (gold {q['answer']})", flush=True)
