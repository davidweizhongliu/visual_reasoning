# Rebuttal results: own-plan arms for all three models (2026-12-07)

Every model was run on every arm, with plans written by the model itself, on the main 444 questions
(Video-Index v1.1, 144 questions; VSTAT YouTube numeric, YouTube multiple choice and self-recorded, 100 each).
Traces and predictions are in the Hugging Face dataset `dl3533/vt-harness-runs` (run names below).

**Status: final numbers.** Every arm of every model is complete; the last three reruns (DeepSeek Video plan
YT numeric q673, Argon Flat tools YT numeric q818, Argon Text VI q14) are included. Significance tests (run once, 2026-12-07): `docs/REBUTTAL_SIGNIFICANCE_20261207.md`. In short,
only Argon's gains over Bare (Overlay, Flat tools) survive correction, and Argon's Overlay beats its Text arm on the
pre-registered McNemar test (p = 0.020); the other arm differences are within noise.

## Arms

| Arm | What the agent gets |
|---|---|
| Bare | the video only, the model's own CLI |
| Text | Perception-as-Text v5: `vt` results as text/numbers; plan written by the same model from the question alone |
| Overlay | the same tools, but measurements are drawn on frames and only images reach the agent |
| Flat tools | one shell command per perception model instead of the single `vt` command (in each model's ablation mode) |
| Video plan | the plan is written by an agent of the same model that may watch the video first |
| Text / Overlay (DeepSeek plans) | earlier runs (2026-11-13 to 11-25) in which Sol and Argon used DeepSeek's cached plans; shown for reference, not part of the own-plan design |

- Ablation mode (the observation used by Flat tools and Video plan): DeepSeek and Sol text, Argon overlay (Argon's
  overlay arm led its text arm on every row).
- Every own-plan arm: no check turn, no time limit (DeepSeek's older Text, Overlay and Flat arms ran with a 3600 s
  limit and a check turn; they are scored on the answer before the check turn, see below).

## Scoring

- Multiple choice: exact match. Numeric (YT numeric, self-recorded): MRA, with exact match shown as a second row.
  Pooled rows use MRA for numeric questions.
- The first valid answer per question; for runs with a check turn, the answer before it.
- VI Bare: Argon's is the official Video-Index leaderboard result. DeepSeek and Sol are not on the leaderboard; their
  VI Bare are our own runs (see the corrections below).
- Unanswered questions count as wrong. Failures on our side (API, relay, connection, a stopped process) were rerun.
  Oversized requests, Gemini context overflow and Node out-of-memory crashes count as wrong and were not rerun.
- "Answered" counts questions with a valid answer; the rest are in the scoring notes per model.

## Results

### DeepSeek V4.1 Flash (dsh)

| Row | Bare | Text | Overlay | Flat tools | Video plan |
|---|---|---|---|---|---|
| VI (144) | 22.9 | **25.7** | 23.6 | 22.2 | 20.1 |
| VI perception (33) | 21.2 | **36.4** | 27.3 | 18.2 | 24.2 |
| YT numeric, MRA (100) | 43.7 | **50.3** | 44.8 | 48.0 | 49.3 |
| YT numeric, exact (100) | 30.0 | **40.0** | 33.0 | 32.0 | 36.0 |
| YT MCQ (100) | 69.0 | 72.0 | 72.0 | 70.0 | **75.0** |
| Self-recorded, MRA (100) | 66.5 | **71.2** | 64.1 | 70.6 | 64.1 |
| Self-recorded, exact (100) | 63.0 | **67.0** | 62.0 | **67.0** | 60.0 |
| VSTAT pooled (300) | 59.7 | **64.5** | 60.3 | 62.9 | 62.8 |
| All pooled (444) | 47.8 | **51.9** | 48.4 | 49.7 | 49.0 |
| Answered | 443 | 443 | 444 | 444 | 444 |

Scoring notes: Bare YT MCQ q1250 and Text YT MCQ q501 were stopped by the old 3600 s limit (wrong). Video plan:
19 planners used the internet (found by the leak audit); the 7 of them that earned credit were rerun without internet
access, and the other 12 had no credit to remove. YT numeric q673 (the DeepSeek API returned stop reason "refusal")
was rerun, also without internet: right.

### GPT-6.1 Sol (Codex CLI)

| Row | Bare | Text | Overlay | Flat tools | Video plan | Text (DeepSeek plans) | Overlay (DeepSeek plans) |
|---|---|---|---|---|---|---|---|
| VI (144) | 41.0 | 37.5 | 39.6 | 38.2 | 39.6 | **42.4** | 37.5 |
| VI perception (33) | 36.4 | 33.3 | 39.4 | 39.4 | 39.4 | **54.5** | 36.4 |
| YT numeric, MRA (100) | 84.7 | **87.0** | 86.5 | 83.6 | 85.8 | 80.4 | 86.5 |
| YT numeric, exact (100) | 73.0 | **78.0** | 77.0 | 73.0 | 76.0 | 70.0 | 77.0 |
| YT MCQ (100) | 84.0 | **91.0** | 85.0 | 87.0 | 87.0 | 87.0 | 86.0 |
| Self-recorded, MRA (100) | 91.0 | **97.8** | 97.5 | 94.8 | 94.8 | **97.8** | 96.3 |
| Self-recorded, exact (100) | 89.0 | **97.0** | 96.0 | 94.0 | 94.0 | **97.0** | 94.0 |
| VSTAT pooled (300) | 86.6 | **91.9** | 89.7 | 88.5 | 89.2 | 88.4 | 89.6 |
| All pooled (444) | 71.8 | **74.3** | 73.4 | 72.2 | 73.1 | 73.5 | 72.7 |
| Answered | 444 | 444 | 444 | 444 | 444 | 444 | 444 |

### Gemini 4 Argon (Gemini CLI)

| Row | Bare | Text | Overlay | Flat tools | Video plan | Text (DeepSeek plans) | Overlay (DeepSeek plans) |
|---|---|---|---|---|---|---|---|
| VI (144) | 41.0 | 46.5 | **51.4** | 45.8 | 43.1 | 48.6 | 42.4 |
| VI perception (33) | 39.4 | 39.4 | 42.4 | 42.4 | **54.5** | 39.4 | 39.4 |
| YT numeric, MRA (100) | 62.3 | 68.2 | 71.5 | 69.3 | 70.0 | **73.3** | 70.1 |
| YT numeric, exact (100) | 49.0 | 48.0 | 55.0 | 51.0 | 54.0 | **62.0** | 59.0 |
| YT MCQ (100) | 73.0 | 72.0 | 78.0 | **81.0** | 80.0 | 79.0 | 73.0 |
| Self-recorded, MRA (100) | 80.2 | 78.7 | 80.9 | **88.4** | 86.4 | 86.2 | 82.2 |
| Self-recorded, exact (100) | 78.0 | 76.0 | 80.0 | **87.0** | 85.0 | 85.0 | 81.0 |
| VSTAT pooled (300) | 71.8 | 73.0 | 76.8 | **79.6** | 78.8 | 79.5 | 75.1 |
| All pooled (444) | 61.8 | 64.4 | 68.6 | 68.6 | 67.2 | **69.5** | 64.5 |
| Answered | 441 | 442 | 443 | 434 | 438 | 439 | 442 |

Scoring notes:
- Text: VI q12 and YT numeric q818 counted wrong (no answer, decided 2026-12-05). VI q14 (its 2026-12-05 session ended
  on an API error) was rerun through Vertex AI in a separate run folder (`vi144_native_argon_v5ownplan_vertex`): wrong.
- Overlay: YT numeric q267 counted wrong (Gemini CLI crash, out of memory).
- Flat tools: 9 VI questions over the context limit and YT numeric q253 (Node out of memory) count as wrong.
  YT numeric q818 was lost mid-session when the machine stopped and was rerun: right.
- Video plan: 6 VI questions hit Gemini's context limit (q23, q30, q90, q100, q134, q142) and count as wrong.
- The DeepSeek-plan columns have 2 to 5 unanswered questions each, counted as wrong.

## What the tables show (see the significance doc for tests)

- No single arm is best for every model. Each model's own main arm (Text for DeepSeek and Sol, Overlay for Argon)
  is best or tied on VI. On VSTAT, Text is best for DeepSeek and Sol, while for Argon the freer arms (Flat tools,
  Video plan) beat Overlay.
- Numbers beat overlays for DeepSeek and Sol (Text above Overlay on all pooled); for Argon the reverse holds.
- Letting the planner watch the video does not help overall: all pooled, Video plan is below the model's main arm
  for all three models (DeepSeek 49.0 vs 51.9, Sol 73.1 vs 74.3, Argon 67.2 vs 68.6). For Argon it loses on VI
  (43.1 vs 51.4) and gains on VI perception and VSTAT.
- Exploratory, not pre-registered: whether these differences track question difficulty or video length inside each
  benchmark (to be tested with within-benchmark splits).

## Run details and deviations to disclose

- Routes: Argon's Bare and Text runs went through the Kaggle model proxy; Overlay through the Kaggle proxy, then
  OpenRouter, then Vertex AI for its last part; Video plan, Flat tools and the Text VI q14 rerun through Vertex AI.
  Always `gemini-4-argon`, Gemini CLI 0.57.0, same settings. Sol ran through the Kaggle proxy and OpenRouter (`*_or` runs). Vertex traffic went
  through a local relay with adaptive concurrency; the relay's "describe this image" pre-check was off from
  2026-12-06 05:07 UTC.
- DeepSeek's older Text, Overlay and Flat arms ran with a 3600 s limit (an erratum to "no time limit").
- DeepSeek's Video plan arm first ran with an unintended 900 s planner cap; the 49 capped planners were rerun
  without it.
- The flat-tools `vitpose` command returns 5 joints (nose, eyes, wrists), while its help text says 17.
- DeepSeek Flat VI q141 read its own cached plans file (no answers in it; answered wrong).
- Video-Index v1.1 was filtered against frontier agents including Argon's native agent; this affects every arm
  equally.

## Leak audit

All traces were checked, including planners and replaced sessions: 65 runs, 6,862 sessions, 418,632 tool calls.
The audit looked for internet access, reads of hidden files (datasets, other runs, plan caches, credentials),
`.git` reads, and any tool output that looked like answers.

- The sandbox hides answer files; no agent read a gold answer from disk.
- Internet: only DeepSeek's video-plan planners used it (19 questions); handled as above. The DeepSeek reruns from
  2026-12-06 on (the 7 questions and q673) had no network access except the DeepSeek API. All other runs could reach
  the network from the shell; Sol and Argon agents did not use it (Gemini web search and web fetch were disabled;
  Codex web search off).
- `.git`: one DeepSeek video-plan planner (VI q43) tried to read the committed plan cache through `git show` and got
  only its byte count; the plans hold no answers.
- Every flagged "answer-like" output was a false alarm (for example "gold" as a colour or object, transcripts).
- The three final reruns (DeepSeek q673, Argon q818 and q14) were checked the same way afterwards: no internet,
  no `.git`, no answer data.

## Corrections and disclosures (2026-12-07, after review; numbers above unchanged)

- **Figure draft provenance (2026-12-08).** The local `../pat_overview_workflow.svg` shows the VSTAT potato-and-spoon question (q338), answer 2, and text feedback "4.03–4.23 s: outlines meet". The downloaded DeepSeek Text trace `vstat/vstat_ytnum100_vtools_v05_01/traces/q0338/session.jsonl` confirms the question and first answer 2, but its recorded `vt contact 0002_pt2.mp4 "spoon" "potato" --start 0 --end 5` output says "outlines meet in 0 of 30 sampled frames", with multiple detection failures. The draft's contact interval is not verified by this trace and must not be attributed to that call. This is a figure provenance discrepancy, not a change to any score. The local source video is `datasets/vstat/videos/youtube/cooking/0002_pt2.mp4`. Resolved 2026-12-10: the paper's
  figure (`pat_aci_v7_q338`) now shows the trace's own `vt objects 0002_pt2.mp4 "spoon" "potato" --at 4.1` output
  (potato #4 at 0.0 m closest gap, #2 at 0.1 m, #3 at 0.2 m), checked against the same trace; the figure omits the video
  argument and its caption says so.
- **DeepSeek saw the repository's CLAUDE.md (found 2026-12-10).** dsh loads `AGENTS.md`/`CLAUDE.md` from the project
  root, found through the `.git` above the run folder; the sandbox hid `.git`'s contents but not the folder, so the
  repository was still the root. The repository's CLAUDE.md (two versions; it says "Video-Index and VSTAT are test
  sets", gives the deadline and the ablation layout, and holds no answers) was injected as workspace instructions into
  1,576 of 2,512 scored DeepSeek sessions: Overlay and Flat tools on Video-Index, YT MCQ and self-recorded (not YT
  numeric), and every video-plan session and planner; never Bare or Text. Agents quoted it, and about 25 sessions,
  mostly planners, then searched `README.md` and `docs/` for the benchmark names (some read `docs/DESIGN.md`). The
  leak audit above did not cover this. Talk about "the benchmark" is as frequent without it (97% of all 2,068
  answering sessions, 94% in Bare), and no session states a remembered answer to its own question. DeepSeek's
  ablation arms therefore differ from its Text arm in this context as well. Scores unchanged.
- **Argon's context overflows were caused by audio (found 2026-12-10).** 14 of Argon's 15 overflows (Flat tools VI
  q18, q19, q24, q28, q29, q30, q104, q134, q139; video plan VI q23, q90, q100, q134, q142) came right after the
  agent opened an extracted .wav/.mp3 with Gemini CLI's `read_file`; the API counted it at about one token per byte
  (e.g. q100: 3.7 MB of 16 kHz WAV, 3.56M tokens). All 14 ran after the 2026-12-06 ~19:20 UTC switch to other Vertex
  projects; 0 of about 109 audio reads before it overflowed (Bare, Text, Overlay, the first video-plan sessions), 14 of
  32 after. Why the same kind of file was counted normally in other sessions is not known. The 15th (video plan VI
  q30) read no audio: its session ended normally and the harness's answer-now resume overflowed (2.49M tokens). All
  15 count as wrong (rule above); 9 fall on Argon's Flat tools VI and 6 on its video-plan VI.


Found while merging the code and checking every run's `run.json` and the planner traces. None changes a score.

- **Sol's VI Bare is not a leaderboard result.** Sol is not on the Video-Index leaderboard; its VI Bare is our own
  run with the leaderboard's protocol (`vi144_native_gpt61sol_bare`, same CLI, flags and prompts). "VI Bare for every
  model is the official Video-Index leaderboard result" (the earlier wording above) holds for Argon only.
- **DeepSeek's VI Bare is not a leaderboard result either (corrected 2026-12-10).** DeepSeek is not among the
  leaderboard's 21 agents. Its VI Bare is our own bare run, `bare/vidx_bare_deepseek_per_question.csv`, column
  `bare1_correct`, run on a 150-question pre-release and filtered to these 144. Scores unchanged.
- **Sol's routes.** Sol's Bare runs went through the Kaggle proxy. Every own-plan arm was split per run folder: folders
  without `_or` went to OpenAI's API directly (`--openai-direct`), `_or` folders through OpenRouter; same model, CLI and
  settings. "Sol ran through the Kaggle proxy and OpenRouter" above is wrong for the own-plan arms.
- **Video plan: the planners were not set up identically across models.** Same planning prompt, own workspace with
  only the video, ffmpeg and the same Python (OpenCV, Pillow, NumPy, faster-whisper installed), no `vt`, no overview,
  no answer, one resume. Differences:

  | | DeepSeek | Sol | Argon |
  |---|---|---|---|
  | Environment line names faster-whisper / the Whisper models | yes | no | no |
  | What the answering agent is told about the plan (`event.txt`) | "described from the question and a look at the video" | "described from the question alone" (inaccurate for this arm) | "described from the question alone" (inaccurate for this arm) |
  | Planner time limit | 900 s at first; the 49 capped planners rerun without one | none | none |
  | Internet from the planner's shell | used on 19 questions; the 7 credited ones rerun without | reachable, not used | reachable, not used |
  | Planner ends on an API error | question-independent overview | question-independent overview | question marked as an error and rerun |
  | Private `/tmp` | yes | no (machine's `/tmp`; no file-name collisions between planners) | no (as Sol) |

- **Did the planners look at the video?** From the planner traces of all 444 questions per model:
  - DeepSeek: commands on the video and opened images on 444/444 (about 15 commands and 27 images per question).
  - Argon: commands on the video on 441/444, opened images on 438/444 (about 1-3 commands and 1.5-4 images).
    VI q18, q25 and q135 extracted frames without opening them. YT MCQ q1253's planner wrote its plan in another format
    (no "things"), so that question used the question-independent overview.
  - Sol: successful commands on the video (ffprobe/ffmpeg/OpenCV) on 444/444, and frame images written on 443/444.
    Whether it opened them is not recorded: Codex logs image views only in its session rollout, and the planner's
    rollout was deleted with its workspace (the answering session's rollout is kept). Sol's video-plan results should
    be described as "the planner processed the video into frame images; image views not logged".
- **Pre-registrations.** The planning ablation was pre-registered in `docs/preregistration/preregistration_planagent_20261204.md`
  (15-minute planner limit there; removed during the runs, as stated above). A second planning pre-registration on
  branch `repo-cleanup` (8 frames, `--plan video`) never ran; it is kept in `archive/preregistration_not_run/`.
- **Reproduction.** `bash harness/download.sh tables && bash scripts/reproduce_tables.sh` reproduces every number in
  the tables above and in `docs/REBUTTAL_SIGNIFICANCE_20261207.md` from Hugging Face (checked on a clean copy).
  `./vt-eval run --model {deepseek,sol,argon} --arm {base,text,overlay,flat,videoplan}` builds each arm's command as
  its runs recorded it, with the models' own plans in `harness/plans/`.

## Still to do

- Within-benchmark splits by difficulty and video length (exploratory).
