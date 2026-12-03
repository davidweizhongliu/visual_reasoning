#!/usr/bin/env bash
# Optional step 1b: the agent CLIs the Gemini and GPT runs used (harness/native.py), at the pinned versions, with the
# same fixes, plus the Video-Index leaderboard prompts native.py builds its prompts from.
#   bash harness/install_native.sh            (after harness/install.sh; the prompts need datasets/ from download.sh)
# Installs into native_cli/ in this repository (Gemini CLI 0.57.0 and 0.64.0, Codex 0.154.0, Claude Code 2.1.300) from
# the lockfiles in harness/native_cli_pins/, applies scripts/patches/apply_patches.py to the Gemini CLI bundles (audio
# token estimate; 0.64's flag check, which blocked vt calls), and extracts the leaderboard prompts to
# datasets/lbprompts/ (hidden from agents). Needs node/npm on PATH. Idempotent.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dst="${VT_NATIVE_CLI:-$repo/native_cli}"
command -v npm >/dev/null || { echo "missing: node/npm (e.g. nvm install 26)"; exit 2; }
mkdir -p "$dst"
for d in gemini057 gemini064 codex claude; do
  src="$repo/harness/native_cli_pins/$d"
  [[ -f "$src/package-lock.json" ]] || continue
  if [[ -d "$dst/$d/node_modules" ]] && cmp -s "$src/package-lock.json" "$dst/$d/package-lock.json"; then
    echo "$d: already installed"; continue
  fi
  mkdir -p "$dst/$d" && cp "$src/package.json" "$src/package-lock.json" "$dst/$d/"
  (cd "$dst/$d" && npm ci --silent --no-audit --no-fund) && echo "$d: installed"
done
cp "$repo/harness/native_cli_pins/codex_catalog.json" "$dst/"   # Codex: direct tool calls for these models
python3 "$repo/scripts/patches/apply_patches.py" --agent-env "$repo/harness/agent-env" --gemini-cli "$dst"
if [[ -d "$repo/datasets/video_index_v1_1/traces" ]]; then
  python3 "$repo/scripts/evaluation/extract_lbprompts.py"
else
  echo "leaderboard prompts: extracted later by the download step (./vt-eval download)"
fi
for c in gemini057/node_modules/.bin/gemini gemini064/node_modules/.bin/gemini codex/node_modules/.bin/codex; do
  echo "$c: $("$dst/$c" --version 2>/dev/null | head -1)"
done
echo "NATIVE CLIs DONE. Gemini/GPT runs need keys.model_proxy (or keys.openrouter) in config.yaml."
