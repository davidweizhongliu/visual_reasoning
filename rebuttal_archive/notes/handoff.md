# Handoff: Perception-as-Text rebuttal runs (updated 2026-12-07 17:50 UTC = 12:50 EST)

**FINAL (Dec 7):** every model × arm is complete and scored; final tables in
`/mnt/video/visual_reasoning/docs/REBUTTAL_RESULTS_20261207.md` (GitHub branch `clean`, commit `0a6d8fe`); all
scored runs' traces + predictions on HF `dl3533/vt-harness-runs` (pushes `runs/_hf_push_rebuttal_20261207.sh` 21/21 ok,
`..._20261207b.sh` q14 + q818 ok, ended 11:40 UTC; scans 0 hits; repo gated). Final leak audit: `runs/_leak_audit_final.log`.
Strict coverage check: `scripts/tables/strict_cover.py`. Markdown tables: `scripts/tables/results_md.py`.
This Claude session saved at `/mnt/video/claude_sessions/2026-12-07_rebuttal_final_ac625908/`.
Sections 3–4 below are the Dec 6 23:30 EST snapshot (history); section 7 is updated.

Final all pooled (MCQ exact, numeric MRA):
| Model | Bare | Text | Overlay | Flat | Video plan | Text (DS plans) | Overlay (DS plans) |
|---|---|---|---|---|---|---|---|
| DeepSeek | 47.8 | 51.9 | 48.4 | 49.7 | 49.0 | – | – |
| Sol | 71.8 | 74.3 | 73.4 | 72.2 | 73.1 | 73.5 | 72.7 |
| Argon | 61.8 | 64.4 | 68.6 | 68.6 | 67.2 | 69.5 | 64.5 |

Final reruns (Dec 7): DeepSeek vplan YT-num q673 (API "refusal", rerun net-isolated, right; old row
`predictions_refusal_20261207.jsonl`); Argon flat YT-num q818 (lost in hibernation, rerun, right); Argon Text VI q14
(API error, rerun via Vertex in `vi144_native_argon_v5ownplan_vertex`, wrong). Ruled wrong: DeepSeek q501, q1250
(3600 s); Argon Text q12, q818; Argon Overlay q267 (OOM); Argon flat 9 VI oversize + q253; Argon vplan 6 VI overflow.

Read this first, then the Log at the end of `/mnt/video/vtdev/notes/STATUS_2026-12-05.md` (every step is logged there
with UTC and EST times). This file and everything under `/mnt/video/vtdev/` are hidden from agents. Do not move them
anywhere agents can read. **Give the user times in EST.**

## 1. Project
- Paper: "Perception-as-Text", CVPR 2027.
  - Claim: a video agent does better when perception-model outputs (tracking, depth, pose, OCR, speech, ...) reach the
    model as text/numbers instead of images, and when those tools sit behind one command (`vt`) instead of a flat menu.
- Benchmarks (the "main 444"):
  - Video-Index (VI) v1.1, 144 questions. The perception subset has 33.
  - VSTAT YouTube numeric, 100. VSTAT YouTube MCQ, 100. VSTAT self-recorded, 100.
  - The held-out 393 set is ignored for this round. Carbon is deferred.
- Models:
  - DeepSeek: `dsh` agent via `run_eval.py`.
  - GPT-6.1 Sol: Codex CLI via `native.py`.
  - Gemini 4 Argon: Gemini CLI via `native.py`, Vertex through local relays (section 4).
- VM: 4x L40, 124 CPUs. Big disk /mnt/video.

## 2. Arms
| Arm | What it is |
|---|---|
| Bare | the model with the video only (VI bare = official leaderboard) |
| Text | Perception-as-Text v5: vt results as text, plan written by the model itself (text-only call) |
| Overlay | same tools, measured values drawn on frames; only images reach the agent |
| Flat tools | one shell command per perception model instead of `vt`; in each model's ablation mode |
| Video plan | the plan is written by an agent of the same model that may watch the video (`--plan-agent`) |

- Ablation mode: DeepSeek text, Sol text, Argon **overlay** (user's decision).
- Table format: one table per model; rows VI, VI perception, YT numeric, YT MCQ, self-recorded, VSTAT pooled, all
  pooled; columns Bare, Text, Overlay, Flat tools, Video plan. Simple tables, no paragraphs.

## 3. Status (04:24 UTC / 23:24 EST)
| Model | Bare | Text | Overlay | Flat tools | Video plan |
|---|---|---|---|---|---|
| DeepSeek | done | done | done | done | done (incl. 7 network-isolated reruns) |
| Sol | done | done | done | done | done |
| Argon | done | done | done | in progress 177/444 | in progress 435/444 |

All pooled (MCQ exact, numeric MRA):
- DeepSeek: Bare 47.8, Text 51.9, Overlay 48.4, Flat 49.7, Video plan 48.7.
- Sol: Bare 71.8, Text 74.3, Overlay 73.4, Flat 72.2, Video plan 73.1.
- Argon (complete): Bare 61.8, Text 64.4, Overlay 68.6.
- Argon so far, same questions: Flat (177 q) 66.7 vs Overlay 67.6, Text 63.8, Bare 58.5;
  Video plan (435 q) 67.5 vs Overlay 69.2, Text 64.4, Bare 61.7.
- Full per-row tables: run `now_tables.py` (below).

**Tables scripts:** durable copy in `/mnt/video/vtdev/scripts/tables/` (`now_tables.py`, `allres.py`, `acc.py`,
`vplan_sofar.py`, `vplan_vi.py`, ...). Run from that folder (they open `allres.py` relatively):
`cd /mnt/video/vtdev/scripts/tables && /mnt/video/visual_reasoning/harness/.venv/bin/python now_tables.py`.
Original copy in scratchpad `/tmp/claude-1000/s/668411226546/scratchpad/`.

**ETA (estimate):** video plan finishes within the hour; flat tools ~05:00–07:00 EST Dec 7; then manual API-failure
passes (~1 h).

## 4. Argon setup now (48 agents, all with `NATIVE_CLAIM=1`)
- **Claim files** `<run>/claims/qNNNN` (O_EXCL, claimer PID; dead PID's claim taken over; questions with a final row
  skipped). Many processes across projects share one job list: verified 0 questions answered twice.
- Env for every launcher = `_argon_planC.sh`: own plans, `NO_CHECK=1`, no time limit, overlay, `VT_SERVERS_PER_GPU=1`,
  hide list from planC.

| Project | Relay (tmux, port) | Key | Agents (run, launcher, tmux) |
|---|---|---|---|
| glass-flux-517023-m8 (2nd Google account, $300 free credit) | `vertexrelay4b` :47903, AIMD v2 start 16 max 40; reached via nat redirect from :47902 | `vertex-sa-4.json` | vplan `v4c` 10 (`_argon_newacct.sh`, `argonnewacct`), vplan `v4d` 10 + flat `c1g` 10 (`_argon_newacct2.sh`, `argonnewacct2`), flat-fill instances (below) |
| original gen-lang-client-0803964239 | `vertexrelay` :47900, AIMD v2 start 4 max 20 | `vertex-sa.json` | flat `old1` 5 (`_argon_flat_old.sh`, `argonflatold`), `old1b` 4 (`_argon_flat_oldb.sh`, `argonflatoldb`) |
| vt-argon3 crucial-haiku-516920-q3 | `vertexrelay3` :47901, AIMD v2 start 4 max 20 | `vertex-sa-3.json` | flat `old3` 5 (`argonflatold`), `old3b` 4 (`argonflatoldb`) |
| vt-argon-2 | none | | not usable (429s) |

- Run folders: `runs/*_native_argon_vplanown_ovl` (video plan) and the flat-tools overlay folders; run names
  `_argon_vplan_ovl_<tag>` / `_argon_flat_ovl_<tag>`.
- **Flat-fill watcher** `runs/_argon_flat_fill.py` (tmux `argonflatfill`, log `_argon_flat_fill.log`), CAP 48, STEP 5,
  MAXN 4: when no video-plan question is unclaimed and ≥5 slots free, starts `_argon_flat_fill_one.sh k` (5 flat agents,
  glass-flux :47902, GPU k). **First instance started 04:24 UTC (tmux `argonflatfill0`, GPU 0).**
- **Relay code** `runs/_vertex_relay.py` (backups scratchpad `131627041490/_vertex_relay.py.before_aimd`,
  `.before_aimd2`). AIMD only with `VERTEX_AIMD=1`: limit on in-flight requests, +1/w per success, cut × `factor`
  only after `min_err` errors in `err_win` s, at most once per `cool` s; agents over the limit wait in the relay.
  403 "billing account" retried when AIMD on. Log: `runs/_vertex_relay.log` (JSON lines with `p`, `status`, `w`,
  `inflight`, `wait`). Tunables live in `runs/_vertex_relay_aimd_<port>.json`, re-read every 30 s, no restart.
  - glass-flux file now `{"min_err": 4, "factor": 0.8}` (user OK 22:10 EST). Last 15 min: 0 × 429 on all three projects.
- `vertexrelay4` :47902 (AIMD v1, old) serves only leftover keep-alive connections.
- Vertex 429s are Dynamic Shared Quota ("Resource exhausted"), Google-side, not our quota. Pattern: each project
  10–30 clean minutes after a start, then throttled. A2A agent quotas don't apply.
- Long sessions: Argon sometimes writes its own tracking code (e.g. YT-num q830 ~2 h on a 12 s clip), plus relay waits.
- Plan C (`_argon_planC.sh`) was stopped by PID: its flat c2 and API-failure passes will NOT run → do them by hand.
- Context overflow on Argon = wrong (user ruling); listed in `/mnt/video/vtdev/notes/oversize_wrong.json`
  (vplan VI q23, q30, q90, q100, q134, q142), applied by `allres.py`.

## 5. DeepSeek: done
- Video plan: 900 s planner cap (unintended) hit 49 planners → rerun without cap (old rows
  `predictions_plancap900_20261206.jsonl`).
- Network leak: DeepSeek planners used the internet on 19 questions. 7 credited ones rerun with no internet
  (`runs/_ds_netleak7.sh`, `VT_NET_ISOLATE=1`, systemd slice `vtagentds.slice` + xt_cgroup iptables loopback-only,
  CONNECT proxy :47950 allowing only api.deepseek.com, tmux `agentproxy`, `dsnetholder`). Old rows
  `predictions_netleak_20261206.jsonl`, traces `traces_netleak_20261206/`. Changes: VI q25 C→B; YT-num q43
  3→0, q1042 2→3, q1110 6→5; others unchanged.
- HF (`dl3533/vt-harness-runs`): the 4 DeepSeek `*_v05planagent_01` runs replaced with final versions
  (`runs/_hf_push_ds_vplan_final_20261207.sh`): 0 scan hits, sizes/trace lists match. Not uploaded: plancap900 and
  netleak files. Dec-5 `*_contaminated` files left. Old versions remain in HF git history.
- **Open user decisions:** squash HF history? strip the 12 non-credited leaked planner traces from HF?

## 6. Analysis discussed with the user (for the paper / rebuttal)
- User's point: with the video plan, Argon regresses toward bare. Look for the "sweet spot" between a model's visual
  ability and how much of its own vision it should use.
  - Do NOT lead with context overflow (user corrected this). VI's selection filter affects bare and agent alike, so it
    does not explain arm differences (user corrected this too). Focus on within-question differences between arms.
  - Argon video plan by set (370 q at 20:31 EST): VI 41.7 vs Overlay 52.8; VSTAT pooled 80.3 vs 77.4. On VI, 25
    questions right only with Overlay, 11 only with video plan.
- Video-Index v1.1 construction (researched online): 144 of 840 v1.0 questions; v1.0 was shortcut-attacked (options,
  text, pool, single frame, shuffled frames); v1.1 dropped questions all four frontier agents (incl. Argon) got right,
  then those top-3 (Opus 5.5, Argon, Astra) got right on the original videos. Videos: median 199 s, mean ~23 min,
  max 2.6 h. Best agent 47.9%, Argon 41.0%. VSTAT clips short (YT median 12 s, self-rec 43 s). These are simply very
  hard questions.
- Planned analyses after Argon ends: (1) video-plan gain over Overlay vs video length; (2) measurement calls vs
  image views per session; (3) plan anchoring on the 25 VI questions only Overlay gets right; (4) model-level Bare
  score vs tool gains.

## 7. To do at the end
1–4. DONE Dec 7: Argon finished; API-failure/orphan passes; final leak audit (65 runs, no new leak; disclose DeepSeek
   vplan q43 `git show` byte count); HF push of all remaining runs + GitHub results doc (see top).
5. Pre-registered significance tests, once (NOT yet run).
6. Sweet-spot analyses (section 6).
7. Cleanup: `sudo iptables -t nat -D OUTPUT -o lo -p tcp -d 127.0.0.1 --dport 47902 -j REDIRECT --to-ports 47903 -m comment --comment vtrelay4swap`;
   stop relays and idle `argonqueue2` by PID; maybe remove `/mnt/video/netiso_test`.
8. Remind the user to rotate keys: vt-argon-2, vt-argon3, original, glass-flux (the last two were pasted in chat).
9. Paper disclosures: vitpose 5/17 joints; relay image check off from 05:07 UTC Dec 6; DeepSeek 3600 s limit (erratum);
   q141 plan-file read; mode picked from main runs; DeepSeek network leak + 7 reruns; VI v1.1 filtered against
   Argon's native agent.
   Also: q673 refusal rerun; q14 via Vertex; q43 `git show` attempt.
10. DONE: DeepSeek q673 was an API "refusal" stop; rerun (right).
11. Uncommitted in the repo: 1-line `VT_SANDBOX_HIDE_EXTRA` hook in `scripts/runs/_native.sh` and `_native_ovl.sh`, and
    untracked `scripts/runs/_native_flatovl.sh`, `_native_tools.sh` (used by the rebuttal runs). Commit only if the user asks.

## 8. Rules (from the user; all in force)
**Protocol:** own plans only (no other model's plans); no check turn (`NO_CHECK=1`); no time limit (native.py
`--timeout 0`; run_eval.py `--timeout 999999`); state every added setting.
**Scoring:** first valid row per question, answer before any check turn (older DeepSeek arms: `first_answer`). API /
relay / connection failures are rerun. Oversize, context overflow, Node OOM = wrong, not rerun. Argon text q12, q818
wrong. VI bare = official leaderboard. First runs only, no averaging, no tuning on test sets. Interim updates give
accuracy only; significance tests once at the end.
**Operations:** everything in tmux; never stop running jobs unless asked; stop only by exact PID; **no more stops or
restarts unless the user asks** (user: earlier stops/restarts wasted money); queue, don't pause; max 12–13 vt
servers and 48 agents; back up before editing; log every step in STATUS; state cost and get OK before paid launches;
no OpenRouter for Argon; verify a safeguard on the live system before claiming it exists.
**Security:** keys only in `~/.secrets` and `/mnt/video/vtdev/secrets` (600), never print/commit/push; hide gold,
reviews, plan caches from agents; HF repo public with auto-approved gating, uploads must pass both scans; commit only
when asked, never push; subagents use absolute paths, no `cd`.

## 9. Where things are
- Main repo `/mnt/video/visual_reasoning` (`runs/`, `scripts/runs/`, `scripts/analysis/`).
- Worktrees: `vr_native` (text), `vr_native_ovl` (overlay, Argon video plan), `vr_native_tools` (flat, text),
  `vr_native_flatovl` (flat, overlay), `vr_ablation` (DeepSeek sealed), `vr_ablation_tools` (DeepSeek flat), all under
  `/mnt/video/`.
- tmux active: `vertexrelay`, `vertexrelay3`, `vertexrelay4` (leftover), `vertexrelay4b`, `argonnewacct`,
  `argonnewacct2`, `argonflatold`, `argonflatoldb`, `argonflatfill`, `argonflatfill0`, `agentproxy`, `dsnetholder`.
  Idle/finished: `argonqueue2` (stop at end), `argonplanB`, `argonplanC`, `argonplus30`, `argonfinish*`,
  `argonvplanrerun`, `dsnocap`, `dsnetleak7`, `dsnetsmoke`, `hfpush*`, `solvplan*`, `solorguard`, `argonqueue`,
  `argonprobe`, `bootstrap`.
- Memory notes for Claude: `~/.claude/projects/-home-ubuntu/memory/` (index MEMORY.md).
