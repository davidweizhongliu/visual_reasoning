# vstat_code

Working directory for vision/multimodal model experiments on Della (Princeton RC).

```
vstat_code/
├── models/
│   └── aria/                     # clone of github.com/rhymes-ai/aria (fine-tuning codebase)
└── scripts/
    ├── tests/
    │   └── aria_inference.py     # smoke test: run Aria on one or more images
    └── visualizations/           # (empty)
```

## Environment

Conda env `vstat`, created from the cluster-maintained anaconda module:

```bash
module load anaconda3/2026.7
conda activate vstat
```

| package | version | notes |
|---|---|---|
| python | 3.12.13 | |
| torch | 2.5.1+cu124 | |
| transformers | 4.48.3 | 4.48.0 is the first release with native Aria support |
| flash-attn | 2.8.3.post1 | prebuilt wheel, works on any arch |
| grouped_gemm | 0.3.0 | built from source for **sm_90 only** (H100) |
| decord | 0.6.0 | video frame decoding |

### Caches live on scratch, not home

Home has a 50 GB quota; Aria alone is ~48 GB. `~/.bashrc.d/huggingface.sh` sets
`HF_HOME`, `HF_HUB_CACHE`, `HF_XET_CACHE`, and `PIP_CACHE_DIR` to scratch, and
`~/.cache/huggingface` and `~/.cache/pip` are symlinked there as a fallback for
processes that ignore the env vars.

Model weights: `/scratch/gpfs/KARTHIKN/dl3533/hf_cache/hub/`

Check usage with `checkquota`.

---

## scripts/tests/aria_inference.py

Smoke test for [Aria](https://huggingface.co/rhymes-ai/Aria), a 25.3B-parameter
multimodal MoE model (3.9B active per token). Verifies that the env, GPU, and
cached weights all work end to end by captioning images or a video.

### Usage

```bash
# default sample image (downloads a cat photo over HTTP)
python aria_inference.py

# a local image
python aria_inference.py path/to/image.png

# several images at once, with a custom prompt
python aria_inference.py a.png b.jpg --prompt "Compare these two images."

# URLs still work, and can be mixed with local paths
python aria_inference.py local.png https://example.com/remote.jpg

# video: sampled into evenly spaced frames
python aria_inference.py --video clip.mp4
python aria_inference.py --video clip.mp4 --num-frames 16 --prompt "Summarize this."

# reproducible output (greedy decoding)
python aria_inference.py cat.png --temperature 0
```

| flag | default | meaning |
|---|---|---|
| `images` (positional) | sample cat URL | local paths and/or `http(s)` URLs |
| `--video` | – | local video file; mutually exclusive with positional images |
| `--num-frames` | `8` | frames sampled from `--video` |
| `--max-image-size` | `980` images / `490` video | per-frame resolution (`490` or `980`) |
| `--prompt` | varies by mode | text prompt |
| `--model` | `rhymes-ai/Aria` | any Aria-compatible checkpoint |
| `--max-new-tokens` | `500` | generation length cap |
| `--temperature` | `0.9` | `0` switches to greedy decoding (reproducible) |

### Notes

- **`Loading checkpoint shards` on every run is normal** — that is reading the
  48 GB from scratch onto the GPU (~35 s), not re-downloading. A
  `Downloading shards` bar means the cache was missed.
- Memory: ~48 GB of weights fits on one 80 GB H100, leaving ~30 GB for
  activations — which is what the video settings below are budgeting against.
- The script builds one `{"type": "image"}` placeholder per image or frame.
  That count must match the number of images passed or generation fails.
- Input images are converted to RGB, so alpha/grayscale sources are safe.
- Default sampling is stochastic; the same input yields differently worded
  output across runs. Use `--temperature 0` for greedy, reproducible decoding.
- The image itself is never cached — it is streamed into PIL in memory on every
  run. Only model weights live in the HF cache, so a compute node without
  outbound network will fail on a URL input even though the weights are local.

### Video

`--video` decodes the file with `decord`, samples `--num-frames` evenly spaced
frames, and feeds them as a list of images. Each frame is preceded by a
`[MM:SS]` timestamp marker so the model can reason about *when* things happen
(same layout as `get_placeholders_for_videos` in the repo's
`inference/notebooks/04_video_understanding.ipynb`).

Three things about this were non-obvious enough to be worth recording:

- **Never pass `videos=` to the processor.** Aria has no video pathway of its
  own. `AriaProcessor.__call__` accepts a `videos=` argument and **silently
  ignores it** — no `pixel_values` are produced and the model answers from the
  text prompt alone, with no error and no warning. Frames must go through
  `images=`.
- **`max_image_size` only works via `images_kwargs`.** Passed as a top-level
  kwarg (as the official notebook does it) transformers 4.48.3 drops it with
  `"not a valid argument for this processor"` and silently keeps 980x980.
  Correct form: `processor(..., images_kwargs={"max_image_size": 490})`.
  For 6 frames that is the difference between 1550 and 782 input tokens.
- **Attention is stuck on eager.** In 4.48.3
  `AriaForConditionalGeneration` declares `_supports_sdpa=False` and
  `_supports_flash_attn_2=False`, so passing
  `attn_implementation="flash_attention_2"` raises outright — the installed
  flash-attn cannot be used here. Eager attention materializes the full
  attention matrix, so 6 frames at 980px OOMs an 80 GB H100 on a single 8.6 GiB
  softmax. Hence the 490px default for video; raise `--num-frames` before
  raising `--max-image-size`.

Verified end to end on a synthetic 3 s clip (digits 1-6 over red/green/blue):
the model returned the digits in order with the correct colour for each, and
answered "6" for distinct-number count at 12 frames.

---

## models/aria

Clone of the official [rhymes-ai/aria](https://github.com/rhymes-ai/aria) repo,
installed editable (`pip install -e .`). It exists for **fine-tuning**
(`aria/train.py`, `recipes/config_{full,lora}.yaml`, `examples/`), plus a fast
inference implementation under `gptfast/`.

`aria_inference.py` does **not** use this code — it goes through `transformers`'
native Aria support. Edits here will not affect that script.

### Version conflict, deliberate

```
aria 0.1.0 requires transformers==4.46.3, but you have transformers 4.48.3
```

This is expected and harmless for inference, since nothing imports `aria`.
But it matters if you fine-tune: the repo README states training needs
**transformers 4.45.0** and model revision `4844f0b5ff678e768236889df5accbe4967ec845`,
because Aria's integration into transformers changed the weight mapping.
Inference needs >=4.48. These cannot coexist — create a **separate conda env**
for fine-tuning rather than downgrading `vstat`.

`pip check` also reports `decord 0.6.0 is not supported on this platform`. That
is a wheel metadata tag issue only; `import decord` and `VideoReader` both work.

---

## Rebuilding on a different GPU

`grouped_gemm` was compiled for sm_90 (H100). On A100 (sm_80) nodes it needs a
rebuild:

```bash
module load cudatoolkit/12.6          # NOT the default 13.3 — major version must match torch's cu12x
export TORCH_CUDA_ARCH_LIST="8.0;9.0"
pip install --no-build-isolation --force-reinstall --no-cache-dir grouped_gemm
```

The default `/usr/local/cuda` symlink points at 13.3, which fails against a
cu124 torch build; minor mismatches within CUDA 12.x are only a warning.

`flash-attn` is a prebuilt multi-arch wheel and needs no rebuild. If you ever do
reinstall it, install the release wheel URL directly — its `setup.py` crashes
with `Invalid cross-device link` when the CWD and the pip cache are on different
filesystems (e.g. running from scratch with the cache on home).
