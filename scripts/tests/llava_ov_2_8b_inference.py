import argparse

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from media_utils import DEFAULT_IMAGE, load_image

DEFAULT_MODEL = "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct"

# The video processor's own default (~1267^2). Note 200704 (448*448), which the
# model's demo suggests for smaller GPUs, is actually the processor's
# *min_pixels* -- using it pins every frame to the bottom of the supported
# range. On an 80GB card the default is fine: 64 frames peaks at ~22GiB.
DEFAULT_MAX_PIXELS = 1605632

parser = argparse.ArgumentParser(description="Run LLaVA-OneVision-2 on images or a video.")
parser.add_argument(
    "images",
    nargs="*",
    default=[DEFAULT_IMAGE],
    help="local image paths and/or URLs (defaults to the sample cat image)",
)
parser.add_argument("--video", help="local video file; decoded by the processor itself")
parser.add_argument("--num-frames", type=int, default=64, help="frames sampled from --video")
parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS,
                    help="per-frame pixel budget for video; lower to fit memory")
parser.add_argument("--prompt", default=None)
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--max-new-tokens", type=int, default=500)
parser.add_argument("--temperature", type=float, default=0.9,
                    help="0 selects greedy decoding (reproducible output)")
args = parser.parse_args()

# argparse gives `images` its default even when --video is used, so an explicit
# check is needed; otherwise the images would be silently dropped.
if args.video and args.images != [DEFAULT_IMAGE]:
    parser.error("pass either --video or image paths, not both")

print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

if args.video:
    # Unlike Aria, this model has a real video pathway: the processor decodes
    # the file itself, so no frames are pre-loaded here.
    prompt = args.prompt or "Describe what happens in this video in detail."
    content = [{"type": "video"}]
    print(f"video: {args.video} ({args.num_frames} frames, max_pixels={args.max_pixels})")
else:
    images = [load_image(p) for p in args.images]
    for path, image in zip(args.images, images):
        print(f"loaded {path} {image.size}")
    prompt = args.prompt or "Describe this image in detail."
    content = [{"type": "image"} for _ in images]

model = AutoModelForImageTextToText.from_pretrained(
    args.model,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map="auto",
)

processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

messages = [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]

# transformers 5.x returns token ids from apply_chat_template by default;
# tokenize=False gives back the prompt string the processor expects.
text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

if args.video:
    processor.video_processor.max_pixels = args.max_pixels
    inputs = processor(
        text=[text],
        videos=[args.video],
        return_tensors="pt",
        padding=True,
        num_frames=args.num_frames,
    )
else:
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)

inputs = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

# temperature=0 is invalid for sampling; transformers wants do_sample=False instead.
sampling = {"do_sample": False, "num_beams": 1} if args.temperature == 0 else {
    "do_sample": True, "temperature": args.temperature
}

tokenizer = processor.tokenizer
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        **sampling,
    )
    output_ids = output[:, inputs["input_ids"].shape[-1]:]
    result = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

print(result)
