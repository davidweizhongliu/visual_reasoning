# Run plan (the user, 2026-11-14)

Sets = everything DeepSeek v5 ran on, except MCQ-50 and HSS-44 (development set, tuned on): Video-Index 144,
VSTAT YouTube numeric 100, VSTAT YouTube MCQ 100, VSTAT self-recorded 100.

Queue: `runs/_queue_kaggle3.py` reads `runs/_queue_plan.json` before every pick (edit the JSON to change the order),
2 lanes x 8 agents, key guard (waits for a new key, resumes the same run), finished runs in `runs/_queue_done.txt`,
then `runs/_queue_deepseek_ablations.sh`. Order: Video-Index first, then YouTube numeric (primary), self-recorded,
YouTube MCQ; per set, models in the order Sol, Argon, 3.8 Flash, Terra, Hydrogen, 3.6 Flash, bare then v5.

## DeepSeek ablations (overlays, flat model tools)

| Set | Status |
|---|---|
| Video-Index 144 | done (unsealed; bypass audit clean) |
| YouTube numeric 100 | done (sealed) |
| YouTube MCQ 100 | queued (after the Kaggle runs) |
| Self-recorded 100 | queued (after the Kaggle runs) |

## Frontier models, bare / v5 (LB = official leaderboard result is the bare baseline)

| Model | Video-Index 144 | YouTube numeric 100 | Self-recorded 100 | YouTube MCQ 100 |
|---|---|---|---|---|
| GPT-6.1 Sol | done / done | queued | queued | queued |
| Gemini 4 Argon | LB / done | queued | queued | queued |
| Gemini 3.8 Flash | LB / done (43 Whisper redos running) | queued | queued | queued |
| GPT-6.1 Terra | done / done (Whisper redo decision pending) | queued | queued | queued |
| Gemini 4 Hydrogen | done (48 redos running) / queued | queued | queued | queued |
| Gemini 3.6 Flash | LB / queued | queued | queued | queued |

Fixes in effect for every run from 2026-11-14 ~19:10 UTC: faster-whisper works in agent-env (PyAV 19 option
removed from faster_whisper/audio.py); Gemini CLI audio token estimate (both parts) patched in 0.57 and 0.64; agents
see no secrets in their environment. Hydrogen runs use Gemini CLI 0.64 and the nudge (no leaderboard run exists).

## Submission (double-blind)

Repo and Hugging Face runs stay private; the paper says code, prompts and run traces will be released upon
acceptance. Anonymized supplementary code zip only if time remains (no git history, usernames or HF repo names).
Reproducibility cleanup (ablation arms merged into main as switches, download_vstat.sh, repo-relative paths, direct
provider API keys for native.py) is camera-ready work, from a separate instance off what is pushed.
