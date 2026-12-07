#!/usr/bin/env bash
# 2026-12-05: resume the DeepSeek plan-agent ablation (196 questions: 131 never answered + 65 contaminated reruns) after
# the Argon runs. Waits for the Argon launchers to exit (not for a log line, so a failed overlay smoke cannot block it)
# and for every Argon vt server to be gone, then runs the shared-queue resume.
R=/mnt/video/visual_reasoning/runs
while ps -eo args | grep -qE "^bash $R/_argon_(T|ovl)\.sh"; do sleep 30; done
while ps -eo args | grep -qE "/mnt/video/vr_native(_ovl)?/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
P=$(pgrep -f "vt_shared_servers.py $R/_vt_servers_argon.json"); [ -n "$P" ] && kill $P && sleep 20
echo "Argon finished; starting DeepSeek plan-agent resume $(date -u)"
bash $R/_plan_agent_shared.sh
