# Rebuttal run archive (2026-12-07)

Everything used to run, score, audit and upload the CVPR 2027 rebuttal reruns, except data, run outputs and credentials.
Final results: `docs/REBUTTAL_RESULTS_20261207.md` (branch `clean`). Traces and predictions: HF `dl3533/vt-harness-runs`.

| Folder | Contents | Source on the VM |
|---|---|---|
| `runs_scripts/` | launchers (`_*.sh`), job lists (`*_jobs.json`), queue/relay/watchers/audit/HF-push scripts, own plans (`_argon_plans.json`, `_sol_plans.json`) | `/mnt/video/visual_reasoning/runs/` (git-ignored there) |
| `vtdev_scripts/` | tables (`tables/now_tables.py`, `results_md.py`, `strict_cover.py`, ...), leak and audit scripts | `/mnt/video/vtdev/scripts/`, `/mnt/video/vtdev/*.py` |
| `notes/` | `handoff.md`, `STATUS_2026-12-05.md` (step-by-step log, UTC + EST) | `/mnt/video/vtdev/notes/` |
| `scoring_inputs/` | `oversize_wrong.json` (ruled-wrong questions), `argon_per_question.json` (official leaderboard, VI Bare) | `/mnt/video/vtdev/` |

Not included: logs, `*.jsonl` predictions (on HF), relay request dumps, `vstat50_blind_01_final.json` (contains gold answers).
Per-question gold values quoted in the notes were replaced by "gold redacted" in this copy, because agents in earlier
runs could read `.git`; the originals stay in `/mnt/video/vtdev/notes/`. Credential scans: 0 real hits.
The scripts expect their original locations (e.g. tables scripts run from `/mnt/video/vtdev/scripts/tables/`).
