import argparse

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from media_utils import DEFAULT_IMAGE, load_image, load_video


def build_content(n_images, timestamps=None):
    """One image placeholder per image; for video, prefix each with its [MM:SS].

    The placeholder count must match the number of images passed to the
    processor or generation fails on a token-count mismatch.
    """
    if timestamps is None:
        return [{"text": None, "type": "image"} for _ in range(n_images)]

    content = []
    for ts in timestamps:
        content.extend(
            [
                {"text": f"[{int(ts) // 60:02d}:{int(ts) % 60:02d}]", "type": "text"},
                {"text": None, "type": "image"},
                {"text": "\n", "type": "text"},
            ]
        )
    return content


parser = argparse.ArgumentParser(description="Run Aria on images or a video.")
parser.add_argument(
    "images",
    nargs="*",
    default=[DEFAULT_IMAGE],
    help="local image paths and/or URLs (defaults to the sample cat image)",
)
parser.add_argument("--video", help="local video file; sampled into --num-frames frames")
parser.add_argument("--num-frames", type=int, default=32, help="frames to sample from --video")
parser.add_argument(
    "--max-image-size",
    type=int,
    default=None,
    choices=[490, 980],
    help="per-image resolution; defaults to 980 for images, 490 for video",
)
parser.add_argument("--prompt", default=None)
parser.add_argument("--model", default="rhymes-ai/Aria")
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
    images, timestamps = load_video(args.video, args.num_frames)
    print(f"loaded {args.video}: {len(images)} frames, {images[0].size}, "
          f"{timestamps[0]:.1f}s-{timestamps[-1]:.1f}s")
    prompt = args.prompt or "Describe what happens in this video."
    # 128 frames at 980px would blow up the sequence length; the official
    # video notebook halves the per-frame resolution instead.
    max_image_size = args.max_image_size or 490
else:
    images, timestamps = [load_image(p) for p in args.images], None
    for path, image in zip(args.images, images):
        print(f"loaded {path} {image.size}")
    prompt = args.prompt or "what is the image?"
    max_image_size = args.max_image_size or 980

model = AutoModelForImageTextToText.from_pretrained(args.model, device_map="auto", torch_dtype=torch.bfloat16)

processor = AutoProcessor.from_pretrained(args.model)

messages = [
    {
        "role": "user",
        "content": build_content(len(images), timestamps) + [{"text": prompt, "type": "text"}],
    }
]

text = processor.apply_chat_template(messages, add_generation_prompt=True)
# max_image_size must go through images_kwargs -- passed as a top-level kwarg
# it is silently dropped ("not a valid argument for this processor").
inputs = processor(
    text=text,
    images=images,
    return_tensors="pt",
    images_kwargs={"max_image_size": max_image_size},
)
inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
inputs = {k: v.to(model.device) for k, v in inputs.items()}

# temperature=0 is invalid for sampling; transformers wants do_sample=False instead.
sampling = {"do_sample": False} if args.temperature == 0 else {
    "do_sample": True, "temperature": args.temperature
}

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        stop_strings=["<|im_end|>"],
        tokenizer=processor.tokenizer,
        **sampling,
    )
    output_ids = output[0][inputs["input_ids"].shape[1]:]
    result = processor.decode(output_ids, skip_special_tokens=True)

print(result)
