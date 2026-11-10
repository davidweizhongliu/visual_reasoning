#!/usr/bin/env bash
# Kept for old instructions: the one-time setup is now harness/install.sh followed by harness/download.sh.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "$here/install.sh"
SKIP_HSS="${SKIP_DATA:+1}" bash "$here/download.sh"
