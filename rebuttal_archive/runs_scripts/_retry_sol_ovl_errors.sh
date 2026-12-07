#!/usr/bin/env bash
# 2026-11-25 19:0x: retry the two failed Sol overlay questions (q854 ytnum, q28 VI; exit 1, no answer). Relaunching resumes:
# answered questions are kept, error rows rerun. Same settings as runs/_queue_sol_ovl_openrouter.sh.
S=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh
export NATIVE_CODEX_ROUTE=openrouter VT_SERVERS_PER_GPU=1 NO_CHECK=1
run() { echo "== $1 start $(date -u)"; AGENT=codex MODEL=gpt-6.1-sol NAME=$1 WORKERS=2 bash $S "${@:2}"; echo "== $1 end $(date -u)"; }
run vstat_ytnum100_native_gpt61sol_ovl --bench vstat --sample vstat_youtube_numeric100
run vi144_native_gpt61sol_ovl --all
echo "SOL OVERLAY RETRY DONE $(date -u)"
