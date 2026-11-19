#!/usr/bin/env bash
# Step 2 of 5 on a fresh VM (Ubuntu 24.04, NVIDIA driver installed by the provider), after attaching the persistent
# volume. Sets up everything outside the repo: the /mnt/video mount, system packages, uv, Node, the sandbox kernel
# setting, caches on the volume, git, and the credentials (kept in /mnt/video/vtdev/secrets, installed into ~/.secrets).
#
#   (attach the volume and point /mnt/video at it, e.g. a symlink), then:
#   bash /mnt/video/bootstrap.sh
# If /mnt/video is missing or empty, the script mounts the volume itself by UUID.
#
# Credentials come from /mnt/video/vtdev/secrets (never in git). Missing ones are asked for (input hidden) unless set
# in the environment, and saved there:  DEEPSEEK_API_KEY, KAGGLE_KEY (Kaggle model proxy key), GITHUB_TOKEN (repo read/write),
# HF_TOKEN (needs access to facebook/sam3 and the Video-Index dataset), GIT_NAME, GIT_EMAIL.
# Idempotent: rerun any time (e.g. to replace an expired Kaggle key).
set -euo pipefail
VOL_UUID="${VOL_UUID:-82d87880-64e0-4095-8c5a-add1b604da36}"
V=/mnt/video
UV_VERSION=0.13.7
NODE_VERSION=26.13.0
NVM_VERSION=v0.40.3

say() { printf '\n== %s\n' "$*"; }

say "1. persistent volume at $V"
# Usually you have already made $V point at the volume (a symlink or your own mount). Only if $V is missing or empty
# is the volume mounted here (by UUID, and added to /etc/fstab).
if [[ -d $V/ && -n "$(ls -A $V/ 2>/dev/null)" ]]; then
  echo "$V -> $(readlink -f $V) (already set up)"
  # mounted by hand: still make it mount itself after a reboot (only when $V is this volume)
  if [[ "$(findmnt -no UUID $V 2>/dev/null)" == "$VOL_UUID" ]] && ! grep -q "$VOL_UUID" /etc/fstab; then
    echo "UUID=$VOL_UUID $V ext4 defaults,nofail 0 2" | sudo tee -a /etc/fstab >/dev/null && echo "added $V to /etc/fstab"
  fi
else
  sudo mkdir -p $V
  sudo mount "/dev/disk/by-uuid/$VOL_UUID" $V
  grep -q "$VOL_UUID" /etc/fstab || echo "UUID=$VOL_UUID $V ext4 defaults,nofail 0 2" | sudo tee -a /etc/fstab >/dev/null
fi
V_REAL="$(readlink -f $V)"   # bind mounts below use the real path

say "2. system packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg bubblewrap tmux git rsync curl jq python3.12-venv build-essential >/dev/null
echo "ffmpeg $(ffmpeg -version | head -1 | cut -d' ' -f3), bwrap $(bwrap --version | cut -d' ' -f2), python $(python3.12 --version | cut -d' ' -f2)"

say "3. sandbox: unprivileged user namespaces (bubblewrap), persistent"
echo 'kernel.apparmor_restrict_unprivileged_userns = 0' | sudo tee /etc/sysctl.d/60-vt-userns.conf >/dev/null
sudo sysctl -q --system
bwrap --dev-bind / / --unshare-pid --proc /proc true && echo "bwrap ok"

say "4. uv $UV_VERSION and Node $NODE_VERSION (nvm)"
if ! command -v uv >/dev/null || [[ "$(uv --version | cut -d' ' -f2)" != "$UV_VERSION" ]]; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | sh
fi
export PATH="$HOME/.local/bin:$PATH"
# uv's installer adds an unguarded `. "$HOME/.local/bin/env"` to ~/.profile; agent shells without HOME then print an
# error at the top of every command output, so guard it
sed -i 's|^\. "\$HOME/.local/bin/env"$|[ -f "$HOME/.local/bin/env" ] \&\& . "$HOME/.local/bin/env"|' "$HOME/.profile" 2>/dev/null || true
export NVM_DIR="$HOME/.nvm"
[[ -s "$NVM_DIR/nvm.sh" ]] || curl -fsSL "https://raw.githubusercontent.com/nvm-sh/nvm/$NVM_VERSION/install.sh" | bash
# shellcheck disable=SC1091
. "$NVM_DIR/nvm.sh"
nvm install -s "$NODE_VERSION" >/dev/null 2>&1 || nvm install "$NODE_VERSION"
nvm alias default "$NODE_VERSION" >/dev/null
echo "uv $(uv --version | cut -d' ' -f2), node $(node --version)"

say "5. caches and homes on the volume"
mkdir -p $V/cache/huggingface $V/cache/vtools $V/dsh_home $V/vtdev $V/vr_native "$HOME/.cache"
if ! mountpoint -q "$HOME/.cache/huggingface"; then         # models (28 GB) live on the volume
  mkdir -p "$HOME/.cache/huggingface"
  sudo mount --bind "$V_REAL/cache/huggingface" "$HOME/.cache/huggingface"
fi
grep -q "cache/huggingface $HOME/.cache/huggingface" /etc/fstab || \
  echo "$V_REAL/cache/huggingface $HOME/.cache/huggingface none bind,nofail 0 0" | sudo tee -a /etc/fstab >/dev/null
[[ -e "$HOME/.cache/vtools" ]] || ln -s $V/cache/vtools "$HOME/.cache/vtools"     # vt index and embedding caches
[[ -e "$HOME/.dsh_home" ]] || ln -s $V/dsh_home "$HOME/.dsh_home"                  # the DeepSeek CLI's home

# Credentials live on the volume in $V/vtdev/secrets (owner-only, hidden from every agent sandbox, never in git) and
# are installed into ~/.secrets. Missing ones are asked for and saved to both places.
say "6. credentials ($V/vtdev/secrets -> ~/.secrets)"
S=$V/vtdev/secrets
umask 077
mkdir -p "$S" "$HOME/.secrets"
chmod 700 "$S" "$HOME/.secrets"
ask() {  # ask VAR "prompt": take $VAR from the environment, else read it (hidden); empty = keep/skip
  local var=$1 prompt=$2 val="${!1:-}"
  if [[ -z "$val" && -t 0 ]]; then read -r -s -p "$prompt (Enter = keep existing/skip): " val; echo; fi
  printf -v "$var" '%s' "$val"
}
save() { printf '%s' "$2" > "$S/$1"; }                          # save NAME CONTENT on the volume
[[ -f $S/deepseek.env ]] && [[ -z "${DEEPSEEK_API_KEY:-}" ]] || {
  ask DEEPSEEK_API_KEY "DeepSeek API key"
  [[ -n "$DEEPSEEK_API_KEY" ]] && save deepseek.env "export DEEPSEEK_API_KEY='$DEEPSEEK_API_KEY'
"; }
[[ -f $S/kaggle.env ]] && [[ -z "${KAGGLE_KEY:-}" ]] || {
  ask KAGGLE_KEY "Kaggle model proxy key (kaggleweb:...)"
  if [[ -n "$KAGGLE_KEY" ]]; then
    [[ -f $S/kaggle.env ]] && cp "$S/kaggle.env" "$S/kaggle.env.replaced-$(date -u +%Y%m%d%H%M)"
    save kaggle.env "export MODEL_PROXY_URL='https://mp-staging.kaggle.net/models'
export MODEL_PROXY_API_KEY='$KAGGLE_KEY'
export MODEL_PROXY_EXPIRY_TIME='unknown'
"
  fi; }
[[ -f $S/hf.env ]] && [[ -z "${HF_TOKEN:-}" ]] || {
  ask HF_TOKEN "Hugging Face token"
  [[ -n "$HF_TOKEN" ]] && save hf.env "export HF_TOKEN='$HF_TOKEN'
"; }
[[ -f $S/github.env ]] && [[ -z "${GITHUB_TOKEN:-}" ]] || {
  ask GITHUB_TOKEN "GitHub token (repo access)"
  [[ -n "$GITHUB_TOKEN" ]] && save github.env "export GITHUB_TOKEN='$GITHUB_TOKEN'
"; }
chmod 600 "$S"/*.env 2>/dev/null || true
if [[ -f "$S/ssh/id_ed25519" && ! -f "$HOME/.ssh/id_ed25519" ]]; then    # GitHub over SSH (the key pushes have used)
  mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
  cp -p "$S/ssh/id_ed25519" "$S/ssh/id_ed25519.pub" "$HOME/.ssh/"
  [[ -f "$HOME/.ssh/known_hosts" ]] || cp -p "$S/ssh/known_hosts" "$HOME/.ssh/"
  chmod 600 "$HOME/.ssh/id_ed25519"; echo "GitHub SSH key restored"
fi
if [[ -f "$HOME/.ssh/id_ed25519" && ! -f "$S/ssh/id_ed25519" ]]; then mkdir -p "$S/ssh"; cp -p "$HOME/.ssh/id_ed25519" "$HOME/.ssh/id_ed25519.pub" "$S/ssh/"; fi
if [[ -n "${HF_TOKEN:-}" || -f "$S/hf.env" ]]; then :; elif [[ -f "$HOME/.cache/huggingface/token" ]]; then   # move a login token out of the cache
  printf "export HF_TOKEN='%s'\n" "$(cat "$HOME/.cache/huggingface/token")" > "$S/hf.env"; rm -f "$HOME/.cache/huggingface/token" "$HOME/.cache/huggingface/stored_tokens"
fi
for f in "$S"/*.env; do [[ -e "$f" ]] && cp -p "$f" "$HOME/.secrets/"; done      # install into ~/.secrets
if [[ -f "$HOME/.secrets/github.env" ]]; then                                    # git over https with the token
  ( . "$HOME/.secrets/github.env"; printf 'https://x-access-token:%s@github.com\n' "$GITHUB_TOKEN" > "$HOME/.git-credentials" )
  git config --global credential.helper store
fi
umask 022
GIT_NAME="${GIT_NAME:-$(git config --global user.name || true)}"; GIT_EMAIL="${GIT_EMAIL:-$(git config --global user.email || true)}"
[[ -f $S/git.env ]] && . "$S/git.env"
[[ -z "$GIT_NAME" && -t 0 ]] && read -r -p "git user.name: " GIT_NAME
[[ -z "$GIT_EMAIL" && -t 0 ]] && read -r -p "git user.email: " GIT_EMAIL
[[ -n "$GIT_NAME" ]] && git config --global user.name "$GIT_NAME"
[[ -n "$GIT_EMAIL" ]] && git config --global user.email "$GIT_EMAIL"
[[ -n "$GIT_NAME$GIT_EMAIL" ]] && printf "GIT_NAME='%s'\nGIT_EMAIL='%s'\n" "$GIT_NAME" "$GIT_EMAIL" > "$S/git.env" && chmod 600 "$S/git.env"
grep -q 'secrets/hf.env' "$HOME/.bashrc" 2>/dev/null || \
  echo '[ -f ~/.secrets/hf.env ] && . ~/.secrets/hf.env   # HF_TOKEN for model/dataset downloads' >> "$HOME/.bashrc"
echo "credentials installed: $(ls "$HOME/.secrets" | tr '\n' ' ')"

say "6b. Claude Code memory (kept on the volume in $V/vtdev/claude_memory; synced every 30 min)"
MEM="$HOME/.claude/projects/-home-ubuntu/memory"
if [[ -d $V/vtdev/claude_memory && -z "$(ls -A "$MEM" 2>/dev/null)" ]]; then
  mkdir -p "$MEM" && rsync -a $V/vtdev/claude_memory/ "$MEM/" && echo "memory restored ($(ls "$MEM" | wc -l) files)"
fi
# Claude Code conversations (to resume a session with `claude --resume <id>` from $HOME): restored without overwriting
SES="$HOME/.claude/projects/-home-ubuntu"
if [[ -d $V/vtdev/claude_sessions/-home-ubuntu ]]; then
  mkdir -p "$SES" && rsync -a --ignore-existing $V/vtdev/claude_sessions/-home-ubuntu/ "$SES/" && echo "Claude sessions restored"
fi
( crontab -l 2>/dev/null | grep -v 'claude_memory\|claude_sessions'
  echo "*/30 * * * * mkdir -p $V/vtdev/claude_memory && rsync -a $MEM/ $V/vtdev/claude_memory/"
  echo "*/30 * * * * mkdir -p $V/vtdev/claude_sessions/-home-ubuntu && rsync -a $SES/ $V/vtdev/claude_sessions/-home-ubuntu/" ) | crontab -

say "7. checks"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "!! no NVIDIA GPU visible"
df -h $V | tail -1
echo "BOOTSTRAP DONE. Next: bash /mnt/video/install.sh, then scripts/vm/setup_env.sh, then runs/resume_runs.sh"
