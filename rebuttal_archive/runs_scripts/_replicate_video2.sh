#!/usr/bin/env bash
# 2026-11-16: replicate what a second instance needs to run (Carbon) onto /mnt/video2, in /mnt/video's layout, so the
# other instance points /mnt/video at this volume and every script works unchanged. Run outputs are not copied.
set -euo pipefail
S=/mnt/video; D=/mnt/video2
cd $S
RS="rsync -aH --info=progress2 --no-inc-recursive"
# volume-root scripts, git repo + worktrees (paths are absolute /mnt/video/..., same after the switch)
cp -p $S/bootstrap.sh $S/install.sh $D/
$RS --exclude '/runs/*' --exclude '__pycache__' $S/visual_reasoning/ $D/visual_reasoning/
mkdir -p $D/visual_reasoning/runs
find $S/visual_reasoning/runs -maxdepth 1 -type f -exec cp -p {} $D/visual_reasoning/runs/ \;
$RS $S/visual_reasoning/runs/_cache/ $D/visual_reasoning/runs/_cache/
for w in vr_native vr_ablation vr_ablation_tools native_cli; do $RS $S/$w/ $D/$w/; done
# models and small caches
mkdir -p $D/cache; $RS $S/cache/huggingface/ $D/cache/huggingface/; $RS $S/cache/vtools/ $D/cache/vtools/
# DeepSeek CLI home without its caches (question plans are cached in runs/_cache)
mkdir -p $D/dsh_home; for x in llm-deepseek profiles storages; do $RS $S/dsh_home/$x $D/dsh_home/; done
# credentials (owner-only), leaderboard prompts, Claude memory and this conversation
mkdir -p $D/vtdev; chmod 700 $D/vtdev
$RS $S/vtdev/secrets $S/vtdev/lbprompts $S/vtdev/claude_memory $D/vtdev/
mkdir -p $D/vtdev/claude_sessions; $RS $HOME/.claude/projects/-home-ubuntu $D/vtdev/claude_sessions/
chmod 700 $D/vtdev/secrets
echo "REPLICATION DONE $(date -u)"; df -h $D | tail -1
