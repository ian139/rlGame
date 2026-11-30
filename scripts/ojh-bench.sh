#!/usr/bin/env bash
# Headless all-AI turn-speed benchmark of Unciv via its built-in OJH task.
# Usage: scripts/ojh-bench.sh [players] [turns] [seed]
# Env:   UNCIV_DIR (default ~/src/Unciv), JAVA_HOME (default Homebrew openjdk@21)
set -euo pipefail

players="${1:-2}"
turns="${2:-250}"
seed="${3:-1}"
unciv_dir="${UNCIV_DIR:-$HOME/src/Unciv}"
export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@21}"
export PATH="$JAVA_HOME/bin:$PATH"

out="$(mktemp)"
trap 'rm -f "$out"' EXIT

(cd "$unciv_dir" && ./gradlew -q :tests:ojh -Pojh.args="turns --turns $turns --players $players --seed $seed") 2>/dev/null \
  | grep '^OJH' > "$out"

python3 - "$out" "$players" "$seed" <<'EOF'
import sys
path, players, seed = sys.argv[1:]
lines = open(path).read().splitlines()
meta = [l[4:] for l in lines if not l.startswith("OJH turn") and l != "OJH ready"]
t = [float(l.split()[3]) for l in lines if l.startswith("OJH turn")]
if not t:
    sys.exit(f"no turns recorded: {meta}")
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
print(f"players={players} seed={seed} | {'; '.join(meta)}")
print(f"turns={len(t)} total={sum(t):.1f}s mean={mean(t)*1e3:.0f}ms "
      f"first50={mean(t[:50])*1e3:.0f}ms last50={mean(t[-50:])*1e3:.0f}ms "
      f"turns/min={len(t)/sum(t)*60:.0f}")
EOF
