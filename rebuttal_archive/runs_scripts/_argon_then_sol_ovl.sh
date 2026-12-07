#!/usr/bin/env bash
# 2026-12-05 14:10 UTC. Argon's Vertex smoke failed at 13:29 (Vertex rejects the Gemini CLI's image tool-result message
# format: fixed in _vertex_relay.py by splitting that message, tested). Meanwhile _sol_chain3.sh started Sol's text arm
# (48 agents). Order (the user: Argon first): Sol text finishes undisturbed; its overlay step finds its smoke job file
# parked (_sol_ovl_or_smoke_jobs.json.hold) and exits; then Argon overlay finish (48 agents, _argon_ovl_vertex.sh), then
# Sol overlay (_sol_ovl_part.sh, 40 OpenRouter + 8 direct). No other change.
R=/mnt/video/visual_reasoning/runs; cd $R
while ps -eo args | grep -qE "^bash $R/_sol_chain3\.sh"; do sleep 60; done
while ps -eo args | grep -qE "/mnt/video/vr_(native|native_ovl|ablation)/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
echo "Sol text done, GPUs free $(date -u)"
bash $R/_argon_ovl_vertex.sh || { echo "Argon step failed: stop $(date -u)"; exit 1; }
mv $R/_sol_ovl_or_smoke_jobs.json.hold $R/_sol_ovl_or_smoke_jobs.json
while ps -eo args | grep -qE "/mnt/video/vr_(native|native_ovl|ablation)/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
bash $R/_sol_ovl_part.sh
echo "ARGON + SOL OVERLAY DONE $(date -u)"
