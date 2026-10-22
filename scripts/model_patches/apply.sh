#!/usr/bin/env bash
set -euo pipefail
patch_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$patch_dir/../.." && pwd)"
for model in WASB-SBDT SpaTrackerV2 MaP; do
    checkout="$repo_root/models/$model"
    patch="$patch_dir/$model.patch"
    if [[ ! -e "$checkout/.git" ]]; then
        echo "Initialize models/$model with git submodule update --init first." >&2
        exit 1
    fi
    if git -C "$checkout" apply --reverse --check "$patch" 2>/dev/null; then
        echo "$model: already applied"
        continue
    fi
    git -C "$checkout" apply --check "$patch"
    git -C "$checkout" apply "$patch"
    echo "$model: applied"
done
