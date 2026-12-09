#!/usr/bin/env bash
# Unity launcher for scripts/train_policy.py.
# Logs what it landed on, refuses the wrong card class (CARDS), checkpoints on the
# pre-emption / time-limit signal and requeues itself until the trainer finishes.
# More than one GPU on the node -> torchrun DDP (keep BS*GA*NGPU equal to the 1-GPU arm).
#
# Required env: RUN_DIR SHARDS MAX_STEPS CARDS (colon-separated GPU name substrings, e.g. a100:l40s:h100:a40;
#               sbatch --export splits on commas)
# Optional env: VAL_SHARDS SEED BS GA WORKERS LR WARMUP EXTRA REPO CONFIG
#               REPLACES (comma list of job ids writing the same RUN_DIR; cancelled once this job starts)
#
#SBATCH --requeue
#SBATCH --signal=B:USR1@240
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu058
#SBATCH --output=/scratch4/workspace/irapko_umass_edu-cs2rl/data10k/logs/%x_%j.out

set -uo pipefail
WS=/scratch4/workspace/irapko_umass_edu-cs2rl
REPO=${REPO:-$WS/data10k_repo_next}
cd "$REPO" || exit 2
export PYTHONPATH="$REPO/src" HF_HOME="$WS/cache/hf_home" TORCH_HOME="$WS/cache/torch_home"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2

NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)
PREC=$("$WS/.venv/bin/python" -c "import torch; print('bf16' if torch.cuda.get_device_capability()[0] >= 8 else 'fp16')")
echo "[launch] job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) gpus=${NGPU}x ${GPU}" \
     "cpus=${SLURM_CPUS_PER_TASK:-?} mem=${SLURM_MEM_PER_NODE:-?}MB workers=${WORKERS:-12} precision=${PREC}" \
     "bs=${BS:-16} ga=${GA:-2} eff_batch=$(( ${BS:-16} * ${GA:-2} * NGPU )) repo=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || cat "$REPO/REVISION" 2>/dev/null) start=$(date -u +%FT%TZ)"

CARDS_RE=$(echo "$CARDS" | tr 'A-Z' 'a-z' | sed 's/:/|/g')
if ! echo "$GPU" | tr 'A-Z' 'a-z' | grep -qE "$CARDS_RE"; then
  echo "[launch] wrong card class: ${GPU} not in ${CARDS}; failing before touching REPLACES"
  exit 3
fi

# Take over a run from older jobs only once this job holds its GPU (they checkpoint on SIGTERM).
if [ -n "${REPLACES:-}" ] && squeue -h -j "$REPLACES" 2>/dev/null | grep -q .; then
  echo "[launch] stopping replaced job(s) ${REPLACES}"
  # shellcheck disable=SC2086
  scancel ${REPLACES//,/ }
  while squeue -h -j "$REPLACES" 2>/dev/null | grep -q .; do sleep 10; done
  echo "[launch] replaced job(s) gone at $(date -u +%FT%TZ)"
fi

if [ "$NGPU" -gt 1 ]; then
  LAUNCH=("$WS/.venv/bin/torchrun" --standalone --nproc_per_node="$NGPU")
else
  LAUNCH=("$WS/.venv/bin/python")
fi
VAL_ARGS=()
[ -n "${VAL_SHARDS:-}" ] && VAL_ARGS=(--val-shards-dir "$VAL_SHARDS")

# shellcheck disable=SC2086
"${LAUNCH[@]}" scripts/train_policy.py \
  --config "${CONFIG:-configs/action_bc_v2.yaml}" \
  --variant b2 \
  --shards-dir "$SHARDS" \
  "${VAL_ARGS[@]}" \
  --run-dir "$RUN_DIR" \
  --init-checkpoint none \
  --resume auto \
  --device cuda \
  --pretrained \
  --no-freeze-backbone \
  --seed "${SEED:-42}" \
  --epochs 100000 \
  --max-steps "$MAX_STEPS" \
  --batch-size "${BS:-16}" \
  --grad-accum-steps "${GA:-2}" \
  --num-workers "${WORKERS:-12}" \
  --lr "${LR:-5e-5}" \
  --backbone-lr-scale 0.2 \
  --warmup-steps "${WARMUP:-500}" \
  --lr-schedule cosine \
  --precision "$PREC" \
  --eval-every-steps 1000 \
  --save-every-seconds 600 \
  --require-gpu-substr "${CARDS//:/,}" \
  ${EXTRA:-} &
PID=$!
STOP=0
trap 'STOP=1; echo "[launch] signal at $(date -u +%FT%TZ): checkpointing"; kill -TERM "$PID" 2>/dev/null' USR1 TERM
wait "$PID"; RC=$?
while kill -0 "$PID" 2>/dev/null; do wait "$PID"; RC=$?; done
echo "[launch] trainer exited rc=${RC} stop=${STOP} at $(date -u +%FT%TZ)"
if [ "$STOP" = 1 ]; then
  scontrol requeue "$SLURM_JOB_ID"
fi
exit "$RC"
