#!/usr/bin/env bash
# Mac side of the cs2.c live check: the paid session in as few commands as possible. Rents nothing:
# rent the box and start the deadline guard first (docs/cs2c_pixel_rl.md "Live check session").
#
#   scripts/live_session_cs2c_eval.sh provision HOST PORT   # provision_vast_fleet.sh (Steam sign-in may need the user)
#   scripts/live_session_cs2c_eval.sh run HOST PORT         # upload, start the box runner, wait, fetch
#   scripts/live_session_cs2c_eval.sh status HOST PORT      # tail the box log
#   scripts/live_session_cs2c_eval.sh fetch HOST PORT       # copy results + game logs to the Mac
#
# Env: SSH_KEY (default ~/.ssh/id_ed25519_vast), NUM_WORKERS (10), CS2C_CKPT / V2_CKPT (local paths),
# DEST (local results dir, default runs/cs2c_live_<UTC date>); SETS, V21_REPEATS, HELDOUT_REPEATS, BLOCK_REPEATS,
# CLIP are passed to the box runner (cheapest test: NUM_WORKERS=4 SETS=heldout HELDOUT_REPEATS=26 BLOCK_REPEATS=2 CLIP=0).
set -euo pipefail
CMD=${1:?provision|run|status|fetch}
HOST=${2:?HOST}
PORT=${3:?PORT}
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SSH_KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519_vast}
NUM_WORKERS=${NUM_WORKERS:-10}
CS2C_CKPT=${CS2C_CKPT:-$REPO/runs/cs2c_longrun_best/s2_u780_stage2.pt}
V2_CKPT=${V2_CKPT:-$REPO/runs/live_dagger_v2/best.pt}
DEST=${DEST:-$REPO/runs/cs2c_live_$(date -u +%Y%m%d)}
SSH=(ssh -i "$SSH_KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "root@$HOST")
RSYNC_E="ssh -i $SSH_KEY -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
BOX_OUT=/root/rlGame/runs/cs2c_live

case "$CMD" in
  provision)
    "$REPO/scripts/provision_vast_fleet.sh" "$HOST" "$PORT" "$NUM_WORKERS" "$SSH_KEY"
    ;;
  run)
    for f in "$CS2C_CKPT" "$V2_CKPT"; do [[ -f "$f" ]] || { echo "missing $f" >&2; exit 1; }; done
    "${SSH[@]}" "mkdir -p $BOX_OUT"
    rsync -a -e "$RSYNC_E" "$CS2C_CKPT" "root@$HOST:$BOX_OUT/s2_u780_stage2.pt"
    rsync -a -e "$RSYNC_E" "$V2_CKPT" "root@$HOST:$BOX_OUT/v2_best.pt"
    rsync -a -e "$RSYNC_E" "$REPO/scripts/live_cs2c_eval_box.sh" "root@$HOST:/root/rlGame/scripts/"
    # Detached in its own session so a dropped SSH connection does not stop it.
    "${SSH[@]}" "cd /root/rlGame && NUM_WORKERS=$NUM_WORKERS SETS='${SETS:-v21 heldout}' V21_REPEATS=${V21_REPEATS:-32} HELDOUT_REPEATS=${HELDOUT_REPEATS:-52} BLOCK_REPEATS=${BLOCK_REPEATS:-4} CLIP=${CLIP:-1} setsid nohup bash scripts/live_cs2c_eval_box.sh > $BOX_OUT/session.log 2>&1 < /dev/null & echo started"
    until "${SSH[@]}" "test -e $BOX_OUT/DONE -o -e $BOX_OUT/FAILED"; do
      sleep 60
      "${SSH[@]}" "grep '^===' $BOX_OUT/session.log | tail -1; grep -h 'completed .* eps/arm' $BOX_OUT/session.log | tail -1" || true
    done
    "${SSH[@]}" "tail -5 $BOX_OUT/session.log; test -e $BOX_OUT/DONE" || echo "box runner FAILED: see session.log (fetching what exists)" >&2
    "$0" fetch "$HOST" "$PORT"
    ;;
  status)
    "${SSH[@]}" "tail -20 $BOX_OUT/session.log; ls $BOX_OUT"
    ;;
  fetch)
    mkdir -p "$DEST"
    rsync -a -e "$RSYNC_E" --exclude '*.pt' "root@$HOST:$BOX_OUT/" "$DEST/"
    echo "results in $DEST"; du -sh "$DEST"
    ;;
  *) echo "unknown command $CMD" >&2; exit 2 ;;
esac
