#!/usr/bin/env bash
# Step 4 of 5: everything the evaluations need, from the repo, onto the persistent volume. Each part is skipped when
# it is already in place (so on a VM with the existing volume this mostly just checks), FORCE=1 redoes it.
#   bash /mnt/video/visual_reasoning/scripts/vm/setup_env.sh
# Parts: harness environments (tools env, agent env, DeepSeek CLI) -> worktree links -> native CLIs (Claude Code,
# Codex, Gemini CLI 0.57/0.64, exact lockfiles) + Codex catalog -> third-party patches -> models and datasets ->
# leaderboard prompts -> run scripts -> checks.
set -euo pipefail
V=/mnt/video
REPO=$V/visual_reasoning
H=$REPO/harness
VM=$REPO/scripts/vm
export PATH="$HOME/.local/bin:$PATH" NVM_DIR="$HOME/.nvm"
# shellcheck disable=SC1091
[[ -s "$NVM_DIR/nvm.sh" ]] && . "$NVM_DIR/nvm.sh"
[[ -f ~/.secrets/hf.env ]] && . ~/.secrets/hf.env
FORCE="${FORCE:-0}"
say() { printf '\n== %s\n' "$*"; }
need() { [[ "$FORCE" == 1 ]] || ! eval "$1" >/dev/null 2>&1; }      # true when part must be (re)done

say "1. harness environments (pinned) and the DeepSeek CLI"
if need "$H/.venv/bin/python -c 'import torch, transformers, moge, rapidocr, faster_whisper, vtools' && $H/agent-env/bin/python -c 'import cv2, numpy, faster_whisper'"; then
  VT_DSH_HOME=$V/dsh_home bash $H/install.sh
else echo "environments ok"; fi

say "2. worktrees share the main harness environments"
for wt in vr_native vr_ablation vr_ablation_tools; do
  [[ -d $V/$wt/harness ]] || { echo "!! $V/$wt missing: run /mnt/video/install.sh"; continue; }
  ln -sfn $H/.venv $V/$wt/harness/.venv
  ln -sfn $H/agent-env $V/$wt/harness/agent-env
done
echo "linked"

say "3. native CLIs (exact versions from the committed lockfiles) and the Codex model catalog"
mkdir -p $V/native_cli
for d in claude codex gemini057 gemini064; do
  if need "test -d $V/native_cli/$d/node_modules && cmp -s $VM/native_cli/$d/package-lock.json $V/native_cli/$d/package-lock.json"; then
    mkdir -p $V/native_cli/$d
    cp $VM/native_cli/$d/package.json $VM/native_cli/$d/package-lock.json $V/native_cli/$d/
    (cd $V/native_cli/$d && npm ci --silent --no-audit --no-fund) && echo "$d installed"
  else echo "$d ok"; fi
done
[[ -f $V/native_cli/codex_catalog.json && "$FORCE" != 1 ]] || cp $VM/native_cli/codex_catalog.json $V/native_cli/

say "4. third-party fixes (faster-whisper/PyAV 19; Gemini CLI token estimates, taint check, debug logging)"
python3 $REPO/scripts/patches/apply_patches.py --agent-env $H/agent-env --gemini-cli $V/native_cli

say "5. models and datasets (pinned revisions)"
if need "test -d $REPO/datasets/video_index_v1_1/traces && $H/.venv/bin/python -c \"
import json; from huggingface_hub import snapshot_download as s
[s(n, revision=r, local_files_only=True) for n, r in json.load(open('$H/models.json')).items() if not n.startswith('_')]\""; then
  [[ -n "${HF_TOKEN:-}" ]] || echo "!! HF_TOKEN not set (bootstrap.sh): gated downloads will fail"
  SKIP_HSS="${SKIP_HSS:-1}" bash $H/download.sh
else echo "models and Video-Index ok"; fi
if need "test -f $REPO/datasets/vstat/vstat_qa_clean.json && test -d $REPO/datasets/vstat/videos/youtube"; then
  echo "!! VSTAT missing: download nyu-visionx/vstat at revision 21b3198 into $REPO/datasets/vstat and fetch the"
  echo "   YouTube clips with its scripts/download_youtube.py (the frozen samples list clips that were unavailable)"
else echo "VSTAT ok ($(du -sh $REPO/datasets/vstat | cut -f1))"; fi

say "6. leaderboard prompts (hidden from agents) for the native-CLI runs"
if need "test \$(find $V/vtdev/lbprompts -name prompt.txt 2>/dev/null | wc -l) -ge 576"; then
  python3 $VM/extract_lbprompts.py --traces $REPO/datasets/video_index_v1_1/traces --out $V/vtdev/lbprompts
else echo "leaderboard prompts ok"; fi

say "7. run scripts into runs/ (existing files are kept) and the cached DeepSeek question plans"
mkdir -p $REPO/runs/_cache
[[ -f $REPO/runs/_cache/question_plan.json ]] || cp $REPO/scripts/cache/question_plan.json $REPO/runs/_cache/   # v5 overviews, exactly as run
for f in $REPO/scripts/runs/*; do [[ -e $REPO/runs/$(basename "$f") ]] || cp "$f" $REPO/runs/; done
echo "ok"

say "8. checks"
ok=1
chk() { if eval "$2" >/dev/null 2>&1; then echo "ok   $1"; else echo "FAIL $1"; ok=0; fi; }
chk "tools env (torch + CUDA)" "$H/.venv/bin/python -c 'import torch; assert torch.cuda.is_available()'"
chk "agent env + faster-whisper fix" "$H/agent-env/bin/python -c \"import faster_whisper.audio as a, inspect; assert 'metadata_errors=' not in inspect.getsource(a.decode_audio)\""
chk "bubblewrap sandbox" "bwrap --dev-bind / / --unshare-pid --proc /proc true"
chk "Claude Code 2.1.300" "$V/native_cli/claude/node_modules/.bin/claude --version | grep -q 2.1.300"
chk "Codex 0.154.0" "$V/native_cli/codex/node_modules/.bin/codex --version | grep -q 0.154.0"
chk "Gemini CLI 0.57.0" "$V/native_cli/gemini057/node_modules/.bin/gemini --version | grep -q 0.57.0"
chk "Gemini CLI 0.64.0" "$V/native_cli/gemini064/node_modules/.bin/gemini --version | grep -q 0.64.0"
chk "Gemini CLI patches (taint check off)" "grep -q VT_KEEP_TAINT_CHECK $V/native_cli/gemini064/node_modules/@google/gemini-cli/bundle/chunk-*.js"
chk "leaderboard prompts" "test -d $V/vtdev/lbprompts/gemini-4-argon"
chk "DeepSeek key" "test -s ~/.secrets/deepseek.env"
chk "Kaggle key" "test -s ~/.secrets/kaggle.env"
[[ $ok == 1 ]] && echo "SETUP DONE. Run evaluations with the scripts in $REPO/runs (see $REPO/scripts/runs/PLAN.md)." \
  || echo "SETUP INCOMPLETE: fix the FAIL lines above and rerun."
