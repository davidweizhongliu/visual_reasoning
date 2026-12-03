#!/usr/bin/env bash
# Set up a second VM (Hyperstack, 2x L40, Ubuntu 24.04) to run the DeepSeek sealed ablations (2026-11-15).
# Same paths as the first VM (/mnt/video/...), so every run script works unchanged.
#
#   SRC=ubuntu@<first-vm-ip> HF_TOKEN=<token> bash scripts/bootstrap_deepseek_vm.sh
#
# Before running: (1) this VM can `ssh $SRC` (for the dataset/cache copy), (2) git can clone the repo (GitHub key),
# (3) put the DeepSeek key in ~/.secrets/deepseek.env (export DEEPSEEK_API_KEY='...'; chmod 600). HF_TOKEN must have
# access to the gated facebook/sam3 model. Idempotent: rerun after fixing whatever stopped it.
set -euo pipefail
SRC="${SRC:?set SRC=user@first-vm (source of datasets and caches)}"
REPO_URL="${REPO_URL:-git@github.com:davidweizhongliu/visual_reasoning.git}"
V=/mnt/video

echo "== 1. system packages"
sudo apt-get update -qq
sudo apt-get install -y -qq ffmpeg bubblewrap nodejs npm git tmux rsync python3.12-venv >/dev/null
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
sudo sysctl -q kernel.apparmor_restrict_unprivileged_userns=0 || true   # bwrap sandbox needs user namespaces

echo "== 2. storage: /mnt/video on the large local disk"
if ! mountpoint -q $V; then
  sudo mkdir -p /ephemeral/video $V
  sudo mount --bind /ephemeral/video $V
  sudo chown "$USER" /ephemeral/video
fi
mkdir -p $V/dsh_home $V/vtdev $V/vr_native $V/cache        # vtdev/vr_native: hidden from agents (must exist)

echo "== 3. code: main repo + the two ablation worktrees"
[[ -d $V/visual_reasoning/.git ]] || git clone "$REPO_URL" $V/visual_reasoning
cd $V/visual_reasoning
git fetch -q origin
git checkout -q clean
git pull -q --ff-only origin clean || true
for wt in "vr_ablation ablation-observation" "vr_ablation_tools ablation-actions"; do
  set -- $wt
  [[ -d $V/$1 ]] || git worktree add -q $V/$1 "$2" 2>/dev/null || git worktree add -q $V/$1 "origin/$2"
done

echo "== 4. environments (pinned) and the DeepSeek CLI"
VT_DSH_HOME=$V/dsh_home bash harness/install.sh
for wt in vr_ablation vr_ablation_tools; do                # worktrees share the main harness environments
  ln -sfn $V/visual_reasoning/harness/.venv $V/$wt/harness/.venv
  ln -sfn $V/visual_reasoning/harness/agent-env $V/$wt/harness/agent-env
done
python3 scripts/patches/apply_patches.py --agent-env harness/agent-env   # faster-whisper / PyAV 19 fix

echo "== 5. models (pinned revisions; the Video-Index/HSS datasets are not needed here)"
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN (access to facebook/sam3)}"
(cd harness && .venv/bin/python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
for name, rev in {k: v for k, v in json.load(open('models.json')).items() if not k.startswith('_')}.items():
    path = Path(snapshot_download(name, revision=rev))
    ref = path.parent.parent / 'refs' / 'main'; ref.parent.mkdir(parents=True, exist_ok=True); ref.write_text(rev)
    print('model', name, rev[:8])
PY
.venv/bin/python -c "from vtools import read; read._detector(); print('PP-OCRv5 ok')")

echo "== 6. data and caches from $SRC (VSTAT videos, question plans + overview passes, vt index/embeddings)"
mkdir -p datasets runs ~/.cache/vtools
rsync -a --info=progress2 "$SRC:$V/visual_reasoning/datasets/vstat/" datasets/vstat/
rsync -a --info=progress2 "$SRC:$V/visual_reasoning/runs/_cache/" runs/_cache/
rsync -a --info=progress2 "$SRC:.cache/vtools/" ~/.cache/vtools/

echo "== 7. checks"
[[ -f ~/.secrets/deepseek.env ]] || echo "!! put the DeepSeek key in ~/.secrets/deepseek.env (chmod 600) before running"
harness/agent-env/bin/python -c "import faster_whisper.audio as a, inspect; assert 'metadata_errors' not in inspect.getsource(a.decode_audio); print('faster-whisper fix ok')"
harness/.venv/bin/python -c "import torch; print('GPUs:', torch.cuda.device_count())"
cp -n scripts/runs/_queue_deepseek_ablations.sh runs/ 2>/dev/null || true
cat <<'EOF'
BOOTSTRAP DONE. Run the ablations (self-recorded first, then YouTube MCQ) in tmux:
  tmux new -d -s runs -n abl "bash /mnt/video/visual_reasoning/runs/_queue_deepseek_ablations.sh 2>&1 | tee -a /mnt/video/visual_reasoning/runs/_queue_deepseek_ablations.log"
Copy results back to the first VM when done (from this VM):
  rsync -a /mnt/video/visual_reasoning/runs/vstat_{selfrec100,yt100}_v05{ovl,models}_01 "$SRC:/mnt/video/visual_reasoning/runs/"
EOF
