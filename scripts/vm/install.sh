#!/usr/bin/env bash
# Step 3 of 5: clone (or update) the repository and its three worktrees on the persistent volume.
#   bash /mnt/video/install.sh
# Needs bootstrap.sh first (GitHub token in git's credential store). Never overwrites local changes: an existing clone
# is only fetched, and a branch is fast-forwarded only when it has no uncommitted changes.
set -euo pipefail
V=/mnt/video
if [[ -f "$HOME/.ssh/id_ed25519" ]]; then DEFAULT_URL=git@github.com:davidweizhongliu/visual_reasoning.git
else DEFAULT_URL=https://github.com/davidweizhongliu/visual_reasoning.git; fi   # https uses the token from bootstrap.sh
REPO_URL="${REPO_URL:-$DEFAULT_URL}"
MAIN_BRANCH="${MAIN_BRANCH:-clean}"
WORKTREES=("vr_native native-cli" "vr_ablation ablation-observation" "vr_ablation_tools ablation-actions")

if [[ ! -d $V/visual_reasoning/.git ]]; then
  git clone -b "$MAIN_BRANCH" "$REPO_URL" $V/visual_reasoning
fi
cd $V/visual_reasoning
git fetch -q --all --prune
update() {  # fast-forward the checkout in $1 to origin/$2 if it is clean
  if [[ -z "$(git -C "$1" status --porcelain --untracked-files=no)" ]]; then
    git -C "$1" merge -q --ff-only "origin/$2" 2>/dev/null && echo "$1: up to date with origin/$2" \
      || echo "$1: not fast-forwardable to origin/$2 (left as is)"
  else
    echo "$1: has uncommitted changes (left as is)"
  fi
}
update $V/visual_reasoning "$MAIN_BRANCH"
for wt in "${WORKTREES[@]}"; do
  set -- $wt
  if [[ ! -d $V/$1 ]]; then
    git show-ref -q --verify "refs/heads/$2" || git branch -q "$2" "origin/$2"
    git worktree add -q $V/$1 "$2" && echo "$V/$1: worktree on $2"
  else
    update $V/$1 "$2"
  fi
done
echo "INSTALL DONE. Next: bash $V/visual_reasoning/scripts/vm/setup_env.sh"
