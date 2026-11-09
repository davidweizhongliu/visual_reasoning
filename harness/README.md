# harness: video tools for a bare VideoQA agent (`vt`)

The agent stays bare (same model, same prompt, its own shell) and gets one extra command, `vt`, for looking more
closely: dense frames of any window, a legible sweep of the whole clip, an enlarged fixed region, an every-frame change
timeline for brief or repeated events, line measurements and relative depth, and a transcript/scene index for long
videos. No research briefs, referees, gates or model summaries: the tools return raw evidence (frames, timestamps,
transcript lines, measurements) and the agent decides what it means.

Design notes (from the Video-Index / HSS experiments, 2026-11-08/09): passing one model's interpretation of a video to
another agent propagated misreadings (briefs, leads, referee, voting all failed to beat bare); the reproducible gains came
from more complete raw evidence (reading every sign across a clip, a full-clip sweep at legible resolution). The index
follows HAVEN (hierarchical transcript/scene search); the timeline follows TRACE/CoMET's coverage idea. See
`docs/agent_harness_papers_summary.md`.

## Setup (on the inference machine)

Needs `ffmpeg`/`ffprobe` on PATH, Python >= 3.10 and [uv](https://docs.astral.sh/uv/). A CUDA GPU makes the index
(Whisper large-v3) and depth fast; both fall back to CPU.

```bash
cd harness
uv venv && uv pip install -e '.[all]'          # or '.[index]' / '.[depth]' / no extra for the basic commands
bash tests/smoke_remote.sh                      # every command on a synthetic clip; VIDEO=clip.mp4 adds a real one
.venv/bin/python tests/test_vtools.py           # unit tests (no video needed)
```

Models download on first use (Systran/faster-whisper-large-v3, depth-anything/Depth-Anything-V2-Small-hf). For runs with
`HF_HUB_OFFLINE=1` (the bare runner sets it with `--whisper`), fetch them once beforehand:

```bash
.venv/bin/python -c "import faster_whisper; faster_whisper.WhisperModel('large-v3', device='cpu')"
.venv/bin/python -c "from transformers import AutoModelForDepthEstimation as M; M.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf')"
```

Settings: `VT_CACHE` (index cache; the runner uses `<root>/vt_cache`), `VT_WHISPER_MODEL` (default `large-v3`),
`VT_DEPTH_MODEL`, `VT_OUT` (image folder, default `./vt_out`).

## Commands

`vt --help` prints the full list (this is what the agent reads). Every command prints JSON and writes images to
`./vt_out/`.

| Command | Use |
|---|---|
| `vt info VIDEO` | size, fps, duration, audio |
| `vt frames VIDEO --start S --end E [--fps F \| --n N] [--roi x0,y0,x1,y1]` | a window at a chosen rate/crop (<= 120 frames) |
| `vt sweep VIDEO [--every S]` | whole clip at legible size, paged |
| `vt zoom VIDEO --box x0,y0,x1,y1 --start S --end E` | one region over a span, enlarged |
| `vt timeline VIDEO --start S --end E [--roi ...]` | change on every frame: spikes with strips, cuts, busiest seconds |
| `vt measure VIDEO --at T --line x0,y0,x1,y1,label ...` | line lengths and ratio; depth warning with the depth extra |
| `vt depth VIDEO --at T --box ... --point ...` | relative nearness of boxes/points |
| `vt index build\|search\|scene\|transcript\|overview VIDEO ...` | transcript + scene index for long videos |

## Running an evaluation (any machine: `run_eval.py`)

One-time machine setup (agent environment, Whisper and depth models, the pinned agent CLI, HSS and Video-Index):

```bash
bash harness/setup_remote.sh          # SKIP_DATA=1 to skip the dataset downloads
```

Then, with the DeepSeek key in `~/.secrets/deepseek.env` (mode 600):

```bash
source ~/.secrets/deepseek.env
cd harness
.venv/bin/python run_eval.py --dataset ../datasets/hss --name hss44_bare_01   --workers 8 --index 2 --index 3 ...
.venv/bin/python run_eval.py --dataset ../datasets/hss --name hss44_vtools_01 --workers 8 --vtools --index 2 --index 3 ...
```

`run_eval.py` reproduces the Della bare baseline exactly (prompt verified identical on 40 Video-Index questions; same
dsh 0.2.1-rc.2, headless profile, web tools off, 3600 s). `--vtools` adds only `vt` on PATH and
`prompt_vtools.txt`, and pre-builds the index for videos over 10 minutes. Each agent runs in bubblewrap with its own PID
namespace (no orphaned agents) and with the dataset, all run folders except its workspace, `~/.secrets` and Hugging
Face dataset caches hidden. Results: `runs/<name>/predictions.jsonl` (closed-form answers are scored; open HSS answers
need the rubric judge, `scripts/evaluation/grading/grade_hss.py`) and `runs/<name>/traces/q<N>/` (prompt, stdout,
stderr, full session log, any vt images). Rerunning a name resumes. Frozen HSS-44 indices:
`scripts/evaluation/frozen_samples/hss_video44.json`.

## Running on Della (old runner)

Bare vs bare + tools differ only in `--vtools` (same model, prompt and sandbox; the tools paragraph is
`prompt_vtools.txt`):

```bash
source <api key env>
bash scripts/evaluation/run_deepseek_bare_sample.sh --dataset datasets/<set> --base <name>_bare_01   --workers 10 --whisper --index ...
bash scripts/evaluation/run_deepseek_bare_sample.sh --dataset datasets/<set> --base <name>_vtools_01 --workers 10 --whisper --vtools --index ...
```

With `--vtools` the runner builds the index for every video longer than 10 minutes before the agents start. The runner
expects the Della layout under `VR_ROOT` (default: the folder holding the repository): `conda/envs/dsh` (agent CLI),
`pylibs/whisper` and `hf_cache`; override `VR_ROOT`, `DSH_BIN_DIR`, `VR_WHISPER_PYLIB` or `HF_HOME` on another machine.
Develop on dev sets (HSS; long-video dev items from ALLVB / Video-MME / Video-Holmes not in Video-Index) and evaluate
on Video-Index once, with at least two runs per arm.
