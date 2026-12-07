#!/usr/bin/env bash
# 2026-11-25 (the user): GPT-6.1 Sol overlay arm on the four main sets through OpenRouter, no check turn, 3 vt servers
# per GPU (2 A6000s = 6 servers) and 36 agents, one set at a time. Starts only after the OpenRouter smoke test finished
# with 0 errors. Spend guard: runs/_openrouter_guard.py (stops Codex runs at $135). Every run resumes when relaunched.
R=/mnt/video/visual_reasoning/runs; S=/mnt/video/visual_reasoning/scripts/runs/_native_ovl.sh; SMOKE=$R/dev_native_gpt61sol_ovl_or_smoke.log
until grep -qE '^dev_native_gpt61sol_ovl_or_smoke: [0-9]+/[0-9]+ correct; [0-9]+ errors' "$SMOKE" 2>/dev/null; do sleep 20; done
line=$(grep -E 'correct; [0-9]+ errors' "$SMOKE" | tail -1); echo "smoke: $line"; [[ "$line" == *"; 0 errors"* ]] || { echo "smoke had errors: not starting"; exit 1; }
export NATIVE_CODEX_ROUTE=openrouter VT_SERVERS_PER_GPU=3 NO_CHECK=1
run() { echo "== $1 start $(date -u)"; AGENT=codex MODEL=gpt-6.1-sol NAME=$1 WORKERS=36 bash $S "${@:2}"; echo "== $1 end $(date -u)"; }
run vstat_ytnum100_native_gpt61sol_ovl --bench vstat --sample vstat_youtube_numeric100
run vi144_native_gpt61sol_ovl --all
run vstat_yt100_native_gpt61sol_ovl --bench vstat --sample vstat_youtube100
run vstat_selfrec100_native_gpt61sol_ovl --bench vstat --sample vstat_selfrecorded100
echo "SOL OVERLAY (OPENROUTER) DONE $(date -u)"
