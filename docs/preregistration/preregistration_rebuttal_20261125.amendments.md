# Pre-registration: rebuttal runs (GPT-6.1 Sol held-out; overlay ablations on Argon held-out and on Sol)

Written 2026-11-25 ~03:10 UTC, before any of these runs started. Not to be edited after launch; amendments go below
with a timestamp. No other ablation arm is planned.

## Why
Reviewers may ask (1) whether the held-out gain replicates on a model from another family, and (2) whether text beats
overlays beyond DeepSeek. Argon's held-out confirmation (pre-registered 2026-11-16) covered one Gemini model; the
overlay ablation covered DeepSeek (paper Tab. 5) and Argon's four main sets (run 2026-11-19/20, not yet tested).

## Runs (same harness, settings and scoring as the paper's runs of each model; no time limit; first runs only)
Frozen held-out sample: `scripts/evaluation/frozen_samples/vstat_youtube_numeric_heldout393.json` (393 VSTAT YouTube
numeric questions, 144 videos; sha256 of the sorted index list 4d66863c5e8fc8841a119b66ad6fbe89b48e682ede14e3dc79dc356783b6cdfa).
1. GPT-6.1 Sol (Codex 0.154.0, reasoning effort max, worktree vr_native as in the paper):
   `vstat_ytnum_heldout393_native_gpt61sol_bare`, `vstat_ytnum_heldout393_native_gpt61sol_v5`.
2. Gemini 4 Argon, overlay arm (worktree vr_native_ovl, as the Argon overlay runs of 2026-11-19/20):
   `vstat_ytnum_heldout393_native_argon_ovl`.
3. GPT-6.1 Sol, overlay arm (worktree vr_native_ovl): `vi144_native_gpt61sol_ovl`, `vstat_ytnum100_native_gpt61sol_ovl`,
   `vstat_yt100_native_gpt61sol_ovl`, `vstat_selfrec100_native_gpt61sol_ovl`, `vstat_ytnum_heldout393_native_gpt61sol_ovl`,
   after a 2-question smoke test on the HSS development set (not evaluated).

## Hypotheses and tests (fixed now)
- **H1 (primary):** On the 393 held-out questions, Perception-as-Text improves GPT-6.1 Sol's exact numeric accuracy
  over its bare baseline. Test: exact two-sided McNemar on per-question exact correctness (score.py), alpha 0.05.
  Secondary: video-clustered sign-flip test (exact and MRA), 100,000 permutations, as for Argon.
  Note, fixed in advance: Sol's main-set YouTube numeric result was 73 -> 72 exact (no gain), so H1 is not expected
  to hold; the run is reported either way.
- **H2 (primary for the ablation):** On the 393 held-out questions, Argon's exact accuracy with measurements as text
  (existing run `vstat_ytnum_heldout393_native_argon_v5`) is higher than with overlays. Exact two-sided McNemar.
- **H3:** For GPT-6.1 Sol, pooled over its five overlay sets (four main sets + held-out 393; Video-Index and YouTube
  MC by accuracy, numeric and self-recorded numeric by exact match), text is higher than overlays. Exact two-sided
  McNemar on the pooled pairs (each question appears once per set). Per-set results descriptive.
- **Descriptive:** overlay vs bare on each set; Argon's four main overlay sets (already run) with the same test as H3.

## Scoring rules (same as the paper)
No time limit. First answered attempt per question; API failures retried (logged or silent); oversized requests over
the proxy limit count as no answer and are not rerun. VSTAT scored with harness/score.py. Questions whose sessions
read answer-bearing files (leak audit, scripts/analysis/leak_audit.py) count wrong.

## Commitments
- Every run listed is reported whatever it shows.
- No other runs of these models on these questions before the analysis above is done; no harness change during them.
- /mnt/video/cache/hf_keyscan (the 2026-11-20 leak source) was moved into the hidden /mnt/video/vtdev before launch.

## Amendment 1 (2026-11-25 03:16 UTC): budget
Token prices ($2 / $0.10 / $10 per million uncached input / cached input / output tokens) put the plan at about
$920; the user's budget is about $200. The user chose to keep only Argon's held-out overlay run (item 2, H2) now.
- Item 1 (Sol held-out bare/text, H1) was stopped at 03:13 UTC after 88 (bare) and 15 (text) of 393 questions. H1 is
  not tested; the partial runs are kept and will be reported as incomplete, with no accuracy comparison drawn from them.
- Item 3 (Sol overlays) is reduced to the four main sets (no held-out 393 run); it runs only after a separate budget
  decision. H3 is then tested on the four main sets pooled, as for Argon.

## Amendment 2 (2026-11-25 03:21 UTC): no consistency check turn in the remaining overlay runs (cost)
Over all 3,552 Perception-as-Text sessions in the paper the check turn changed 54 answers (1.5%; 17 wrong to right,
20 right to wrong, net -3) while costing about half of the arm's extra tokens. The remaining overlay runs therefore
skip it (native.py --no-check; everything else unchanged), and every overlay-vs-text comparison in H2 and H3 now uses
the text arm's pre-check answer (first_answer, recorded in every run) and the overlay arm's only answer. Neither arm
then has a check turn. Argon's held-out overlay run was stopped at 03:24 UTC before finishing any question and
restarts with --no-check. Argon's four main-set overlay runs (2026-11-19/20, with check) are compared on first
answers too, for the same reason.

## Amendment 3 (2026-11-25 03:34 UTC): overview screening model for Gemini runs
Before a Gemini CLI agent starts, each overview image is sent alone through the proxy and split if the provider
blocks it. The screening model gemini-3.8-flash stopped answering through the proxy (no response in 150 s, while
gemini-4-argon answered in 4 s), stalling the Argon run before its first question. Argon's held-out overlay run screens
with gemini-4-argon instead (VT_SCREEN_MODEL). Splits are rare (4 of 19,592 images in Argon's held-out text run, 10 of
11,186 in its overlay runs), and only image layout changes, not content. Sol (Codex) runs do not screen.

## Amendment 4 (2026-11-25 15:55 UTC): Sol's overlay runs through OpenRouter, on a 2-GPU machine
The Kaggle key expired at 06:28 UTC. GPT-6.1 Sol's overlay runs on the four main sets (item 3 as reduced by amendment
1, no check turn per amendment 2) run through OpenRouter instead of the Kaggle proxy: the same model (openai/gpt-6.1-sol),
the same Codex version, settings and reasoning effort (max; OpenRouter returns the effort it applied), the same prompt,
tools and sandbox. Codex's model entry for OpenRouter's id is the gpt-6.1-sol entry with only its name changed. The
route is recorded in each run's run.json (codex_route). The machine has 2 GPUs (RTX A6000) and 60 CPUs: 3 vt servers per
GPU and 36 agents; server count changes speed, not results. Budget: OpenRouter credit, runs stopped at $135 of spend.

## Amendment 5 (2026-11-25 17:00 UTC): no spending stop
The $135 stop in amendment 4 is removed (the user): Sol's four overlay sets run to completion. If the OpenRouter credit
runs out, the affected requests fail and are retried after a top-up, as for any API failure.
