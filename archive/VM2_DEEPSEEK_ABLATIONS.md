# Second VM: DeepSeek sealed ablations (brief for the agent running there)

Written 2026-11-15 for the Claude Code agent on the second Hyperstack VM (2x L40). The first VM keeps all Kaggle
(native CLI) runs; this VM runs **only** the DeepSeek ablations below. **CVPR deadline: Tuesday 2026-11-17, 7 AM EST.
Results freeze: Monday 2026-11-16, 6 PM EST.**

## The project in one paragraph

`vt` is an agent-computer interface (ACI) for video question answering: intent-level commands (`vt find`, `vt objects`,
`vt camera`, ...) that return **numbers/JSON**, a prepared overview of the video, and a check turn. The paper's two
interface claims are tested by ablations with DeepSeek V4.1 Flash (via the `dsh` CLI):

- **Claim A (commands):** the same vision models exposed as a **flat menu of model-level tools** (`sam3`, `siglip`,
  `moge`, ...) help less than `vt`'s intent-level commands. Arm: `--tools models`, worktree `/mnt/video/vr_ablation_tools`,
  branch `ablation-actions`.
- **Claim B (observations):** measurements returned as **overlays drawn on images** help less than numbers. Arm:
  `--observation overlay`, worktree `/mnt/video/vr_ablation`, branch `ablation-observation`.

Both arms are **sealed**: agents reach the models only through their arm's commands (stdlib clients, server-side
execution), and `vtools` / the model environment are hidden in the sandbox.

## What is done, and what this VM must run

| Set | v5 | bare | flat tools (A) | overlays (B) |
|---|---|---|---|---|
| Video-Index 144 | 38 | 33 | 30 | 31 |
| VSTAT YouTube numeric 100 (MRA) | 51.7% | 43.7% | 49.0% | 44.6% |
| **VSTAT self-recorded 100** (71 MCQ + 29 numeric) | 55 / 48.6% | 53 / 46.6% | **run here (1st)** | **run here (1st)** |
| **VSTAT YouTube MCQ 100** | 73 | 69 | **run here (2nd, if time)** | **run here (2nd, if time)** |

Not ablated: MCQ-50 (its 14 YouTube MCQs are inside YouTube MCQ 100) and HSS-44 (development set we tuned on).

## Steps

1. Bootstrap (once): `SRC=ubuntu@<first-vm> HF_TOKEN=<token> bash scripts/bootstrap_deepseek_vm.sh`
   (needs: `ssh $SRC` works, GitHub access, `~/.secrets/deepseek.env` with `export DEEPSEEK_API_KEY='...'`, chmod 600).
2. Smoke test before the full runs (2 questions per arm), e.g. self-recorded indices from
   `scripts/evaluation/frozen_samples/vstat_selfrecorded100.json`; check both arms answer and nothing errors.
3. Full runs, in tmux (session `runs`):
   `bash /mnt/video/visual_reasoning/runs/_queue_deepseek_ablations.sh` (self-recorded pair, then YouTube MCQ pair;
   each pair = overlay + flat tools in parallel, 12 workers each, ~4 h per pair). Runs resume if restarted.
4. Score: `harness/.venv/bin/python harness/score.py runs/<name>` (VSTAT MRA for numeric, accuracy for MCQ).
5. Copy finished runs back to the first VM:
   `rsync -a /mnt/video/visual_reasoning/runs/vstat_{selfrec100,yt100}_v05{ovl,models}_01 "$SRC:/mnt/video/visual_reasoning/runs/"`

Run names: `vstat_selfrec100_v05ovl_01`, `vstat_selfrec100_v05models_01`, `vstat_yt100_v05ovl_01`, `vstat_yt100_v05models_01`.

## Rules (from the user; follow exactly)

- **Run exactly what is listed.** One pass (first runs only); no extra repeats, no wider sets, no tuning. Video-Index
  and VSTAT are test sets.
- **Everything runs in tmux** (session `runs`), never in the agent's own shell.
- **Stop processes by exact PID only**, never `pkill -f` / `pgrep -f` (the pattern matches the agent's own shell).
- **Never put a run's own worktree in `VT_SANDBOX_HIDE`** (dsh reads its config from it; every question then fails in
  about 1 s). The queue script hides only the other worktrees.
- **Keys only in `~/.secrets/`**; never print, commit or copy them. Never put gold answers anywhere agents can read.
- **Commit only when the user asks; the user pushes.** Code lives on branch `clean` (main repo) and the two ablation
  branches; everything must eventually be merged into `main`.
- **Progress updates give scores only** (same questions vs v5 and bare). Significance tests are run once, at the end,
  by the first VM's agent (one pooled test; numeric questions primary, MCQ secondary but reported in full).

## Known problems and fixes

- **`dsh` TRANSPORT failures on the first image** = stale cached DeepSeek file IDs: move `$DSH_HOME/files-v3.json`
  aside and resume.
- **faster-whisper + PyAV 19** (fixed by bootstrap via `scripts/patches/apply_patches.py`): `transcribe(<file>)` raised
  TypeError in the agent environment. The DeepSeek self-recorded v5 and bare baselines ran **before** the fix (the bug
  touched 7 of 100 questions in each, equally); these ablations run **with** the fix. Mention this when reporting.
- **CPU:** this VM runs only the two ablation arms (2 x 12 agents + their vt servers); that fit on the first VM before.
  If load stays far above the core count, lower `--workers` in the queue script rather than adding runs.
- The overview and question-plan caches (`runs/_cache`) and vt caches (`~/.cache/vtools`) are copied from the first
  VM so the ablations see the same overviews and plans as the v5 runs. Do not delete them.

## Reporting back

When each run finishes: its score next to v5 and bare on the same questions (self-recorded: MCQ accuracy and numeric
MRA separately), errors (should be 0), and the rsync done. Hand the significance testing and the paper tables to the
first VM.
