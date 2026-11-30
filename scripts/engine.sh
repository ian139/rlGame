#!/usr/bin/env bash
# Run an rlGame engine entry point against an unmodified Unciv checkout.
# Usage: scripts/engine.sh <Determinism|Replay|Throughput> [--flag value ...]
# Env:   UNCIV_DIR (default ~/src/Unciv), JAVA_HOME (default Homebrew openjdk@21), RLGAME_HEAP (default 48g),
#        RLGAME_JVM_ARGS (extra JVM flags)
set -euo pipefail

main="${1:?usage: scripts/engine.sh <Determinism|Throughput> [args]}"
shift
repo="$(cd "$(dirname "$0")/.." && pwd)"
unciv_dir="${UNCIV_DIR:-$HOME/src/Unciv}"
export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@21}"
export PATH="$JAVA_HOME/bin:$PATH"

cd "$unciv_dir"
./gradlew -q -I "$repo/engine/rlgame.init.gradle" :tests:rlgame \
  -Prlgame.main="$main" -Prlgame.args="$*" -Prlgame.heap="${RLGAME_HEAP:-48g}" \
  -Prlgame.jvmArgs="${RLGAME_JVM_ARGS:-}"
