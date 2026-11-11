# vt harness

Measurement tools, a prepared overview and a check turn for an unchanged video-QA agent: DeepSeek's `dsh` CLI running
DeepSeek V4.1 Flash (1017) in a sandbox with a shell. Everything is in [`harness/`](harness/README.md); its README has
the three-command reproduction (install, download, run) and the reported results (Video-Index 38/144, HSS-44 16/44).

| Path | What |
|---|---|
| `harness/` | the runner, the `vt` tools and GPU servers, prompts, sandbox config, install/download/reproduce scripts |
| `scripts/evaluation/convert_video_index.py`, `prepare_hss.py` | convert the downloaded datasets to the runner's layout (called by `harness/download.sh`) |
| `scripts/evaluation/frozen_samples/hss_video44.json` | the 44 HSS questions of the development set |

Run traces and logs are not in git; they are on Hugging Face at `dl3533/vt-harness-runs`.
