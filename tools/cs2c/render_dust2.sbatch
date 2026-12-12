#!/bin/bash -l
#SBATCH -J cs2c_render_dust2
#SBATCH -p gpu-preempt-highvram,gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -t 00:45:00
#SBATCH --output=/scratch4/workspace/irapko_umass_edu-cs2rl/cs2c_assets/logs/%x_%j.out
set -uo pipefail
module load cuda/12.8
B=/scratch4/workspace/irapko_umass_edu-cs2rl/cs2c_assets/bin/sm89; M=/scratch4/workspace/irapko_umass_edu-cs2rl/cs2c_assets/cache/de_dust2.cs2map
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=== test_assets"; timeout 900 $B/test_assets $M 2>&1 | tail -60
echo "=== render sample"
cd /scratch4/workspace/irapko_umass_edu-cs2rl/cs2c_assets/repo
PYTHONPATH=src PYTHONUNBUFFERED=1 /scratch4/workspace/irapko_umass_edu-cs2rl/.venv/bin/python scripts/cs2c_render_sample.py --lib $B/libcs2.so --map $M --out /scratch4/workspace/irapko_umass_edu-cs2rl/cs2c_assets/render
echo "=== cs2_bench"; cd /scratch4/workspace/irapko_umass_edu-cs2rl/cs2.c; timeout 600 $B/cs2_bench $M 2>&1 | tail -30
