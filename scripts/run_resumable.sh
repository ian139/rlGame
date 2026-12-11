#!/usr/bin/env bash
# Run train_sim_options.py in 112-minute jobs until it prints FINISHED (resume support makes
# each job continue the last). Usage: scripts/run_resumable.sh <log> <train_sim_options.py args...>
set -u
log="$1"; shift
for job in $(seq 1 20); do
  .venv/bin/python scripts/train_sim_options.py --resume --minutes 112 "$@" >> "$log" 2>&1 || { echo "job $job failed" >> "$log"; exit 1; }
  tail -1 "$log" | grep -q FINISHED && exit 0
done
