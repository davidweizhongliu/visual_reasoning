# archive/

Kept for provenance; nothing here is needed to install, configure, run or reproduce (see the main README).

| Path | What |
|---|---|
| `runs/` | the queue and launch scripts the reported runs were started with (machine-specific paths), the run plan and log, and the Hugging Face upload scripts |
| `vm/` | setup scripts of the cloud machines the runs used |
| `VM2_DEEPSEEK_ABLATIONS.md` | the brief for the second machine that ran the DeepSeek ablations |
| `reproduce_videoindex.sh` | the earlier one-command DeepSeek Video-Index script, superseded by `./vt-eval run` |
| `evaluation/` | unused dataset prep (VLM4D), development-run samples (VSTAT MCQ-50, YouTube-86, HSS held-out 50) and `sample_args.py`, superseded by `./vt-eval run` |
| `runs/_vertex_relay.py`, `runs/_vertex_token.py` | the local Gemini API -> Vertex AI relay that Argon's runs used from 2026-12-05 (`routes.gemini: vertex` in `config.yaml`); the one file here a rerun can need. Start it with `VERTEX_SA_FILE=<service-account key> python3 archive/runs/_vertex_relay.py 47900` |
| `CLAUDE.md` | standing rules for Claude Code sessions on this project. Claude Code reads `CLAUDE.md` only at the repository root. Do not move it back there while runs use this checkout: DeepSeek's dsh also loads a root `CLAUDE.md` into its agents (see `docs/REBUTTAL_RESULTS_20261207.md`, "Corrections and disclosures"). |
