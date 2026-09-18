import json
import os

import torch
import yaml
from transformers import AutoModelForImageTextToText, AutoProcessor

# config.yaml sits in the evaluation/ dir, one level up from inference/, so
# this resolves from any working directory.
EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(EVAL_DIR, "config.yaml")) as f:
    config = yaml.safe_load(f)

MODEL = config["model"]
DATASET = config["dataset"]
OUT = config["out"]
NUM_FRAMES = config["num_frames"]
MAX_PIXELS = config["max_pixels"]
MAX_NEW_TOKENS = config["max_new_tokens"]

with open(os.path.join(DATASET, "vstat_qa_clean.json")) as f:
    dataset = json.load(f)

# video_path is relative to the dataset root; skip questions whose video
# has not been downloaded yet.
questions = [q for task in dataset["data"].values() for q in task]
questions = [q for q in questions if os.path.exists(os.path.join(DATASET, q["video_path"]))]

# Optional sharding for parallel jobs: SHARD=i of NUM_SHARDS=n takes every nth
# question. Striding rather than slicing keeps the per-shard mix of tasks and
# video lengths even, so the shards finish at roughly the same time.
SHARD = int(os.environ.get("SHARD", 0))
NUM_SHARDS = int(os.environ.get("NUM_SHARDS", 1))
if NUM_SHARDS > 1:
    questions = questions[SHARD::NUM_SHARDS]
    OUT = OUT.replace(".jsonl", f"_shard{SHARD}.jsonl")
print(f"shard {SHARD}/{NUM_SHARDS}: {len(questions)} questions with a local video")

# video_id is NOT unique -- the same id (e.g. 0001_pt1_q1) is reused across
# task folders, so 1500 questions share only 649 ids. Key on the video path
# plus the question text, which is unique.
def key(q):
    return f"{q['video_path']}::{q['question']}"


# Resume: skip anything already written to the output file.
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

with open(OUT, "a") as out:
    for i, q in enumerate(questions, 1):
        if key(q) in done:
            continue

        question = q["question"]
        if q["answer_type"] == "mcq":
            # Most questions already embed the options, but 21 do not.
            if "(A)" not in question:
                options = "\n".join(
                    f"({chr(65 + i)}) {c}" for i, c in enumerate(q["choices"])
                )
                question = f"{question}\n\n{options}"
            instruction = "Answer with the letter of the correct option only."
        else:
            instruction = "Answer with a single number only."
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": f"{question}\n\n{instruction}"},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        # A corrupt video or a long question shouldn't kill a multi-hour run.
        try:
            inputs = processor(
                text=[text],
                videos=[os.path.join(DATASET, q["video_path"])],
                return_tensors="pt",
                padding=True,
                num_frames=NUM_FRAMES,
            )
            inputs = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            prediction = tokenizer.batch_decode(
                output[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True
            )[0].strip()
        except Exception as e:
            print(f"[{i}/{len(questions)}] {q['video_path']} FAILED: {type(e).__name__}: {e}", flush=True)
            torch.cuda.empty_cache()
            continue

        out.write(json.dumps({
            "key": key(q),
            "video_id": q["video_id"],
            "video_path": q["video_path"],
            "video_source": q["video_source"],
            "source_task": q["source_task"],
            "answer_type": q["answer_type"],
            "answer": q["answer"],
            "prediction": prediction,
        }) + "\n")
        out.flush()
        print(f"[{i}/{len(questions)}] {q['video_id']}: {prediction!r} (gold {q['answer']!r})", flush=True)
