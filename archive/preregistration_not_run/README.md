# Pre-registrations of runs that never took place

`preregistration_planning_20261204.locked.md` (written on branch `repo-cleanup`, 2026-12-04) planned a DeepSeek
planning ablation in which the plan is made from the question and 8 evenly spaced frames (`run_eval.py --plan video`).
None of its questions ran: its runs were stopped before the first question (empty logs `*_videoplan.oldcode*.log`), and
the planning ablation that was run and reported is the one in
`docs/preregistration/preregistration_planagent_20261204.md`: the plan is written by an agent of the same model that
may watch the video (`--plan agent`). The 8-frame planner was removed from the harness on 2026-12-07.
