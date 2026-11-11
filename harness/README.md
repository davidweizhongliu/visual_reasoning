# vt harness: measurement tools for a video-QA agent

The agent is DeepSeek's own CLI (`dsh` 0.2.1-rc.2, headless, web tools off) running DeepSeek V4.1 Flash (the 1017
snapshot, served by DeepSeek's API as `deepseek-flash`) in a bubblewrap sandbox with a shell. The model and the agent
are unchanged. The harness adds three things:

1. **`vt`**, a command in the agent's shell that measures instead of describing: SAM3 outlines and tracking, SigLIP 2
   search, MoGe-3 metric 3D and Depth Anything, ViTPose body pose, OCR (PP-OCRv5 detector, GLM-OCR reader), a
   Whisper transcript, motion maps with camera motion removed, follow crops, hand close-ups, replay and origin
   detection. Model-backed commands run on GPU tool servers outside the sandbox (`vtools/server.py`).
2. **An overview prepared before the agent starts** (`./overview/` in its workspace): a question plan (one text-only
   DeepSeek call on the question, never the answer), sweep pages, camera motion, a change timeline, a people and
   posture pass, replays, origins, dense event windows around the moment the question hinges on (5 s before to 2 s
   after, with follow crops, motion and pose), plus tracking, hands, reading and motion maps where the plan calls for
   them, and a speech transcript.
3. **A check turn** after the first answer, in the same session: the agent reconciles its answer with every
   measurement it made and is shown the evidence it produced but never opened.

This is v5: HSS-44 16/44, Video-Index 38/144. The earlier v2 (HSS-44 14/44, Video-Index 35/144) is `harness_v03/` in
the git history at 98bb6a7.

## Reproduce the Video-Index result (three commands)

```bash
bash harness/install.sh                                         # 1. environments, locked versions, pinned agent CLI
bash harness/download.sh                                        # 2. models and datasets from Hugging Face, pinned
DEEPSEEK_API_KEY=sk-... bash harness/reproduce_videoindex.sh    # 3. run v5 on all 144 questions, then score
```

- **Before step 1:** `ffmpeg`, `bubblewrap`, `uv`, `node`/`npx` and `git` on PATH, and an NVIDIA driver with
  CUDA 12.8 (Ubuntu: `sudo apt install ffmpeg bubblewrap nodejs npm git`, and uv from astral.sh).
- **Before step 2:** a Hugging Face login (`harness/.venv/bin/hf auth login`) with access to the gated
  `facebook/sam3` model and the `Video-Index/Video-Index-v1-1` and `ScaleAI/HSS` datasets. About 18 GB of models and
  34 GB of Video-Index (HSS adds 11 GB; `SKIP_HSS=1` leaves it out).
- **Step 3** needs at least one GPU (one tool server per visible GPU, 20 to 36 GB of host memory each). With 12
  agents at a time on 2 GPUs the reported run took several hours. It resumes if restarted under the same `NAME`, and
  `--index N` runs a subset.

What is pinned: Python packages (`requirements-vt.txt`, `requirements-agent.txt`, torch 2.11 cu128, MoGe from git at
a fixed commit), the agent CLI version, every model revision (`models.json`), both dataset revisions, and the question
plans the reported runs used (`question_plans.json`, seeded into the runner's cache so the overviews match). What is
not: the model behind DeepSeek's `deepseek-flash` alias, and the sampling. Two bare runs of the same setup disagreed
on 23 of 144 questions, so a rerun lands near 38, not exactly on it.

**Scoring** (`score.py RUN_DIR`): multiple choice against the answer key, with the one-hour rule (a right answer that
finishes after 3600 s counts as wrong). The runner's own count, which includes those, is printed too.

## The reported runs

All traces and logs are on Hugging Face at `dl3533/vt-harness-runs` (gated). Each run's `run.json` records its
configuration and code commit.

| Run | Code | Flags |
|---|---|---|
| Video-Index v5, 38/144 | `harness/` at 992bba5 | `reproduce_videoindex.sh`: `--vtools --overview --origins --reconcile --speech-overview --workers 12 --all` |
| Video-Index v2, 35/144 | `harness_v03/` at 98bb6a7 (git history) | the same flags, with `harness_v03/run_eval.py` |
| HSS-44 v5, 16/44 | `harness/` at 4faaef6 | `--vtools --overview --origins --reconcile` on the 44 indices in `scripts/evaluation/frozen_samples/hss_video44.json` (no speech overview: HSS videos are silent) |

HSS-44 answers are free text and were graded by hand.

## Layout

| File | What |
|---|---|
| `run_eval.py` | the runner: sandbox, tool servers, overview, agent turn, check turn |
| `vtools/` | the `vt` commands (`vt --help` is what the agent reads) and the GPU server |
| `prompt_vtools.txt`, `agent/` | the tools paragraph added to the agent's prompt; sandbox and agent configuration |
| `install.sh`, `download.sh`, `reproduce_videoindex.sh`, `score.py` | the reproduction steps |
| `requirements-*.txt`, `models.json`, `question_plans.json` | what those steps pin |

## Integrity

The agent never sees gold answers. Its sandbox hides the datasets, all run folders except its own workspace,
`~/.secrets`, Hugging Face tokens and dataset caches. Prompts contain the question and options only, and the question
plan is made from the question text alone. A leakage audit of both Video-Index runs (every agent session) found no
network commands and no access to any file holding answers.
