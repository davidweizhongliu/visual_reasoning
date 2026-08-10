import json
import os

import torch
import yaml
from transformers import AutoModelForImageTextToText, AutoProcessor

# Config sits next to this script, so it resolves from any working directory.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")) as f:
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
print(f"{len(questions)} questions with a local video")

# Resume: skip anything already written to the output file.
done = set()
if os.path.exists(OUT):
    with open(OUT) as f:
        done = {json.loads(line)["video_id"] for line in f}
    print(f"resuming, {len(done)} already done")

model = AutoModelForImageTextToText.from_pretrained(
    MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
processor.video_processor.max_pixels = MAX_PIXELS
tokenizer = processor.tokenizer

with open(OUT, "a") as out:
    for i, q in enumerate(questions, 1):
        if q["video_id"] in done:
            continue

        if q["answer_type"] == "mcq":
            instruction = "Answer with the letter of the correct option only."
        else:
            instruction = "Answer with a single number only."
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": f"{q['question']}\n\n{instruction}"},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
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

        out.write(json.dumps({
            "video_id": q["video_id"],
            "answer_type": q["answer_type"],
            "answer": q["answer"],
            "prediction": prediction,
        }) + "\n")
        out.flush()
        print(f"[{i}/{len(questions)}] {q['video_id']}: {prediction!r} (gold {q['answer']!r})", flush=True)
