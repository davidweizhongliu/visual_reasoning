#!/usr/bin/env bash
# 2026-12-05 ~11:05 UTC: finish the DeepSeek plan-agent (video-watching plan) ablation (the user: "we need the
# video-watching plan done as well"). It was stopped at 310/444 at 07:40 (pre-registration amendment). Same sealed
# harness, flags, run folders, hidden paths, 48 workers / 12 servers as _plan_agent_shared.sh; the harness redoes the
# unanswered questions (134 + q52, a dsh crash). Two changes, both from tonight's rules:
#   - no time limit (--timeout 999999; user rule: no limit). Its first 310 rows ran with the 3600 s default but none hit
#     it (0 killed rows), so no row differs because of this.
#   - DeepSeek's stale file-ID cache is moved aside first (memory dsh-file-id-cache; transport crashes otherwise).
# Order (the user): end of queue, after the Sol chain.
R=/mnt/video/visual_reasoning/runs; D=/mnt/video/dsh_home/llm-deepseek
while ps -eo args | grep -qE "^bash $R/_(argon_ovl_finish|sol_chain)\.sh"; do sleep 60; done
while pgrep -f "run_eval.py --jobs" >/dev/null || ps -eo args | grep -qE "/mnt/video/vr_(native|native_ovl|ablation)/harness/\.venv/bin/python -m vtools\.server"; do sleep 10; done
echo "GPUs free, no agents running $(date -u)"
ts=$(date -u +%Y%m%d%H%M)
[ -f $D/files-v3.json ] && mv $D/files-v3.json $D/files-v3.json.stale-$ts && echo "file-ID cache moved to files-v3.json.stale-$ts"
rm -f $D/files-v3.json.lock
sed -e 's#--plan-agent 2>&1#--plan-agent --timeout 999999 2>\&1#' $R/_plan_agent_shared.sh > $R/_plan_agent_shared_nolimit.sh
grep -q -- '--plan-agent --timeout 999999' $R/_plan_agent_shared_nolimit.sh || { echo "could not add --timeout: stop"; exit 1; }
bash $R/_plan_agent_shared_nolimit.sh
echo "PLAN AGENT FINISH DONE $(date -u)"
