# visual_reasoning (vt harness) - notes for Claude Code

If you are the agent on the **second VM (DeepSeek ablations)**, read `docs/VM2_DEEPSEEK_ABLATIONS.md` first and do
only what it lists. CVPR deadline: Tuesday 2026-11-17, 7 AM EST; results freeze Monday 2026-11-16, 6 PM EST.

Standing rules (from the project owner):
- Video-Index and VSTAT are test sets: run exactly what was asked, first runs only, no tuning, no extra repeats.
- Run every job in tmux (session `runs`); stop processes by exact PID only (never `pkill -f` / `pgrep -f`).
- Never put a run's own worktree in `VT_SANDBOX_HIDE`.
- Keys live only in `~/.secrets/` and are never printed or committed; gold answers never go where agents can read them.
- Commit only when asked; the owner pushes. Interim updates: scores only; significance tests once, at the end.

Layout: harness in `harness/` (`run_eval.py`, `vtools/`, `score.py`); run scripts in `scripts/runs/` (copied to
`runs/` on each VM); third-party fixes in `scripts/patches/apply_patches.py`; frozen question lists in
`scripts/evaluation/frozen_samples/`. Ablation arms: worktrees `/mnt/video/vr_ablation` (overlays, branch
`ablation-observation`) and `/mnt/video/vr_ablation_tools` (flat model tools, branch `ablation-actions`).
