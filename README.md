# vt harness: measurement tools for a video-QA agent

The agent is DeepSeek's own CLI (`dsh` 0.2.1-rc.2, headless, web tools off) running DeepSeek V4.1 Flash (the 1017
snapshot, served by DeepSeek's API as `deepseek-flash`) in a bubblewrap sandbox with a shell. The model and the agent
are unchanged. The harness adds three things:

1. **`vt`**, a command in the agent's shell that measures instead of describing: SAM3 outlines and tracking, SigLIP 2
   search, MoGe-3 metric 3D and Depth Anything, ViTPose body pose, OCR (PP-OCRv5 detector, GLM-OCR reader), a
   Whisper transcript, motion maps with camera motion removed, follow crops, hand close-ups, replay and origin
   detection. Model-backed commands run on GPU tool servers outside the sandbox (`harness/vtools/server.py`).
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

From the repository root:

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
- **Before step 3:** the DeepSeek API key in `DEEPSEEK_API_KEY`, either inline as above or exported. To keep it out of
  shell history and away from the agents, put it in a file the sandbox hides and source that file in each shell:
  ```bash
  mkdir -p ~/.secrets && chmod 700 ~/.secrets
  printf 'export DEEPSEEK_API_KEY=%s\n' 'sk-...' > ~/.secrets/deepseek.env && chmod 600 ~/.secrets/deepseek.env
  source ~/.secrets/deepseek.env && bash harness/reproduce_videoindex.sh
  ```
  The agent CLI itself needs the key to call DeepSeek, so it is in the agent's environment; use a key for these runs only.
- **Step 3** needs at least one GPU (one tool server per visible GPU, 20 to 36 GB of host memory each). With 12
  agents at a time on 2 GPUs the reported run took several hours. It resumes if restarted under the same `NAME`, and
  `--index N` runs a subset.

What is pinned: Python packages (`harness/requirements-vt.txt`, `harness/requirements-agent.txt`, torch 2.11 cu128,
MoGe from git at a fixed commit), the agent CLI version, every model revision (`harness/models.json`), both dataset
revisions, and the question plans the reported runs used (`harness/question_plans.json`, see below). What is not: the
model behind DeepSeek's `deepseek-flash` alias, and the sampling. Two bare runs of the same setup disagreed on 23 of 144
questions, so a rerun lands near 38, not exactly on it.

**Question plans are included as a cache.** Before each agent starts, the runner makes one text-only DeepSeek call on
the question (never the video or the answer) to decide which overview passes to prepare: which objects to track, where
the event windows go, whether to read text or map motion. `harness/question_plans.json` holds those plans for every
question in the reported runs, and `reproduce_videoindex.sh` copies them into the runner's cache
(`runs/_cache/question_plan.json`) before it starts, so a reproduction uses them instead of calling DeepSeek again. A
plan depends only on the question, so one saved plan per question serves every run: the cache saves an API call and its
wait per question, and gives the same overview passes as the reported run (a fresh call could word the plan slightly
differently). Variation between reruns then comes from the agent alone. A question with no cached plan (or a changed
planning prompt) gets a fresh plan.

**Scoring** (`harness/score.py RUN_DIR`): multiple choice against the answer key, with the one-hour rule (a right
answer that finishes after 3600 s counts as wrong). The runner's own count, which includes those, is printed too.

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

| Path | What |
|---|---|
| `harness/run_eval.py` | the runner: sandbox, tool servers, overview, agent turn, check turn |
| `harness/vtools/`, `harness/bin/vt` | the `vt` commands (`vt --help` is what the agent reads) and the GPU server |
| `harness/prompt_vtools.txt`, `harness/agent/` | the tools paragraph added to the agent's prompt; sandbox and agent configuration |
| `harness/install.sh`, `download.sh`, `reproduce_videoindex.sh`, `score.py` | the reproduction steps |
| `harness/requirements-*.txt`, `models.json`, `question_plans.json` | what those steps pin |
| `harness/aggregate_samples.py` | majority vote over a `--samples N` run (not used by the reported runs) |
| `harness/tests/` | unit tests and an end-to-end smoke test of every `vt` command on a synthetic video |
| `scripts/evaluation/convert_video_index.py`, `prepare_hss.py` | convert the downloaded datasets to the runner's layout (called by `download.sh`) |
| `scripts/evaluation/frozen_samples/hss_video44.json` | the 44 HSS questions of the development set |

## Integrity

The agent never sees gold answers. Its sandbox hides the datasets, all run folders except its own workspace,
`~/.secrets`, Hugging Face tokens and dataset caches. Prompts contain the question and options only, and the question
plan is made from the question text alone. A leakage audit of both Video-Index runs (every agent session) found no
network commands and no access to any file holding answers.
