#!/bin/bash
#SBATCH -J cs2c_fidelity
#SBATCH -p gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o /scratch4/workspace/irapko_umass_edu-cs2rl/cs2c_fidelity/logs/%x_%j.out
# cs2.c fidelity check (movement replay + recoil spray) on the pinned sm_89 libcs2.so; L40S only.
set -euo pipefail
WS=/scratch4/workspace/irapko_umass_edu-cs2rl
F=$WS/cs2c_fidelity
LIB=$WS/cs2c_assets/bin/sm89/libcs2.so
MAP=$WS/cs2c_assets/cache/de_dust2.cs2map
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name --format=csv,noheader
cd $F
PY=$WS/.venv/bin/python
WHAT=${1:-all}
if [[ $WHAT == all || $WHAT == movement ]]; then
  $PY scripts/movement_replay.py --lib $LIB --map $MAP --offsets data/state_offsets.json --data data --out out/movement.json
fi
if [[ $WHAT == all || $WHAT == recoil ]]; then
  $PY scripts/recoil_spray.py --lib $LIB --map $MAP --offsets data/state_offsets.json --recoil data/recoil2.json \
      --patterns data/recoil_patterns.json --out out/recoil.json
fi
