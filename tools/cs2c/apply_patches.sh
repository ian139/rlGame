#!/usr/bin/env bash
# Apply rlGame's patches to a cs2.c checkout (idempotent): apply_patches.sh <cs2.c dir>
# Patches live in patches/cs2c/ (against upstream f871e70) and are applied before `make`.
set -euo pipefail
CS2C="$1"
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$CS2C"
for p in "$HERE"/patches/cs2c/*.patch; do
  if git apply --reverse --check "$p" 2>/dev/null; then
    echo "already applied: $(basename "$p")"
  else
    git apply "$p"
    echo "applied: $(basename "$p")"
  fi
done
