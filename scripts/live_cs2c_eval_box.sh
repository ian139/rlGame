#!/usr/bin/env bash
# Box side of the cs2.c live check (docs/cs2c_pixel_rl.md "Live check session"). Runs on a provisioned
# fleet box in /root/rlGame, sequentially, logging to $OUT/session.log; touches $OUT/DONE at the end
# (or $OUT/FAILED). Started detached by scripts/live_session_cs2c_eval.sh start.
#
#   1. preflight: every worker has its client (human_players == 1)
#   2. timing check (16 episodes of v2)
#   3. eval_ab on eval set v2.1 (the spawns cs2.c trained on): cs2.c policy vs v2, d0, 256 episodes per arm
#   4. eval_ab on the live held-out set (never trained on): 5 scenarios x 52 = 260 episodes per arm
#   5. replay clip: both models on worker 0, same scenarios and seed, stacked
# Steps 3-4 write whole-episode game logs with video (--game-log-dir) for the stage-4 closed loop, live
# perception adaptation and the teammate false-alarm check.
set -uo pipefail
cd /root/rlGame
OUT=${OUT:-runs/cs2c_live}
CS2C=${CS2C:-runs/cs2c_live/s2_u780_stage2.pt}
V2=${V2:-runs/cs2c_live/v2_best.pt}
NW=${NUM_WORKERS:-10}
PY=${PY:-.venv/bin/python}
# Held-out set for live: never trained on in cs2.c. The other three held-out scenarios
# (a_long_duel_ct, b_tunnels_duel_ct, b_retake_3v3_ct) are decided regardless of policy live (A/A run).
HELDOUT=(dust2_mid_doors_duel_ct dust2_close_a_long_duel_t dust2_close_a_short_duel_t dust2_close_b_site_duel_t dust2_close_mid_xbox_duel_ct)
CLIP_SCEN=(dust2_a_short_duel_ct dust2_mid_xbox_duel_ct_v2 dust2_mid_doors_duel_ct dust2_close_b_site_duel_t)
mkdir -p "$OUT/replay"
rm -f "$OUT/DONE" "$OUT/FAILED"
step() { echo "=== $(date -u +%FT%TZ) $*"; }
fail() { step "FAILED: $*"; touch "$OUT/FAILED"; exit 1; }
for f in "$CS2C" "$V2"; do [[ -f "$f" ]] || fail "missing checkpoint $f"; done
TASKSET=(taskset -c 0-20)

step "1/5 preflight"
"$PY" scripts/preflight_fleet.py --num-workers "$NW" --skip-input-test || fail "preflight (a client missing? scripts/launch_live_fleet.sh rejoin)"

step "2/5 timing"
"${TASKSET[@]}" "$PY" scripts/measure_fleet_timing.py --ckpt "$V2" --repeats 2 --output-json "$OUT/timing.json" || fail "timing"

COMMON=(--difficulties 0 --block-repeats 4 --ckpt-a "$CS2C" --label-a cs2c_s2_u780 --ckpt-b "$V2" --label-b v2 --num-workers "$NW")
step "3/5 eval_ab v2.1"
"${TASKSET[@]}" "$PY" scripts/eval_ab.py --eval-set v2.1 --repeats 32 "${COMMON[@]}" \
  --game-log-dir "$OUT/gamelog_v21" --output-json "$OUT/ab_v21.json" || fail "eval_ab v2.1"

step "4/5 eval_ab held-out"
"${TASKSET[@]}" "$PY" scripts/eval_ab.py --scenarios "${HELDOUT[@]}" --repeats 52 "${COMMON[@]}" \
  --game-log-dir "$OUT/gamelog_heldout" --output-json "$OUT/ab_heldout.json" || fail "eval_ab held-out"

step "5/5 replay clip (worker 0)"
for m in cs2c v2; do
  ck=$([[ $m == cs2c ]] && echo "$CS2C" || echo "$V2")
  "$PY" scripts/record_eval_reel.py --checkpoint "$ck" --server-url http://127.0.0.1:27099 --display :10 \
    --scenarios "${CLIP_SCEN[@]}" --repeats 1 --seed 12345 --bot-difficulty 0 --output "$OUT/replay/$m.mp4" || step "clip $m failed (continuing)"
done
if [[ -f "$OUT/replay/cs2c.mp4" && -f "$OUT/replay/v2.mp4" ]]; then
  "$PY" scripts/stack_reels.py --top "$OUT/replay/cs2c.mp4" --top-label "cs2.c PPO (s2 u780)" \
    --bottom "$OUT/replay/v2.mp4" --bottom-label "v2" --max-seconds 120 --output "$OUT/replay/cs2c_vs_v2.mp4" || step "stack failed"
fi
step "done"
touch "$OUT/DONE"
