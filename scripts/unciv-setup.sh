#!/usr/bin/env bash
# Clone Unciv at the pinned commit and apply rlGame's patches (patches/*.patch).
# Usage: scripts/unciv-setup.sh
# Env:   UNCIV_DIR (default ~/src/Unciv)
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
unciv_dir="${UNCIV_DIR:-$HOME/src/Unciv}"
pin="$(cat "$repo/patches/UNCIV_COMMIT")"

if [ ! -d "$unciv_dir/.git" ]; then
  git clone https://github.com/yairm210/Unciv "$unciv_dir"
fi
cd "$unciv_dir"
git fetch --quiet origin "$pin" 2>/dev/null || git fetch --quiet origin
git checkout --quiet "$pin"

for p in "$repo"/patches/*.patch; do
  if git apply --reverse --check "$p" 2>/dev/null; then
    echo "already applied: $(basename "$p")"
  else
    git apply "$p" && echo "applied: $(basename "$p")"
  fi
done
