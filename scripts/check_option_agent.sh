#!/usr/bin/env bash
# Full check of an option-policy run: head-to-head in both seats against scripted v4 and the
# holding script (greedy and sampled choices), acceptance, movement check and the held-out
# search set. Results land next to the checkpoint. Usage: scripts/check_option_agent.sh runs/<run>
set -euo pipefail
R="$1"; C="$R/latest.pt"; PY=.venv/bin/python
H="--nav-hint 2 --aim-hint 2 --teammates scripted_v4 --envs 384 --steps 2000"
for mode in "" "--option-sampled"; do
  tag=${mode:+_sampled}
  $PY scripts/eval_sim_agent.py $H $mode --ego "$C" --opponent scripted_v4 --opponent scripted_v4_hold --json "$R/h2h_ego_final$tag.json" > "$R/h2h_ego_final$tag.log" 2>&1
  $PY scripts/eval_sim_agent.py $H $mode --ego scripted_v4 --ego scripted_v4_hold --opponent "$C" --json "$R/h2h_opp_final$tag.json" > "$R/h2h_opp_final$tag.log" 2>&1
done
$PY scripts/check_teacher_acceptance.py --ckpt "$C" --teacher-version 4 --nav-hint 2 --aim-hint 2 --json "$R/acceptance_final.json" > "$R/acceptance_final.log" 2>&1 || true
$PY scripts/eval_human_prior_movement.py --device cpu --set check --skip-references --agent "agent=$C" --out "$R" --name search_check --num-envs 384 > "$R/search_check.log" 2>&1
$PY scripts/eval_human_prior_movement.py --device cpu --set heldout --skip-references --agent "agent=$C" --out "$R" --name search_heldout --num-envs 384 > "$R/search_heldout.log" 2>&1
echo "CHECK DONE $R"
