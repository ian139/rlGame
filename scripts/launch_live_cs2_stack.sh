#!/usr/bin/env bash
# Launch a strictly `-insecure +sv_lan 1` CS2 dedicated server (with Metamod + CounterStrikeSharp + CS2RLBridge)
# and headless low-res Vulkan CS2 client for 16 Hz online RL.
set -euo pipefail

CS2_DIR="${CS2_DIR:-/opt/cs2}"
CS2_BIN="${CS2_DIR}/game/bin/linuxsteamrt64/cs2"
CSGO_DIR="${CS2_DIR}/game/csgo"
SERVER_PORT="${CS2_SERVER_PORT:-27015}"
BRIDGE_PORT="${CS2RL_BRIDGE_PORT:-27099}"
MAP_NAME="${CS2_MAP:-de_dust2}"
CLIENT_W="${CS2_CLIENT_W:-640}"
CLIENT_H="${CS2_CLIENT_H:-360}"
DISPLAY_ID="${DISPLAY:-:0}"
LOG_DIR="${CS2_LOG_DIR:-/tmp/cs2rl_logs}"

mkdir -p "${LOG_DIR}"

write_configs() {
  cat > "${CSGO_DIR}/cfg/cs2rl_server.cfg" <<'EOF'
sv_lan 1
sv_hibernate_when_empty 0
mp_warmuptime 0
mp_freezetime 1
mp_round_restart_delay 1
mp_autoteambalance 0
mp_limitteams 0
mp_autokick 0
mp_maxrounds 9999
mp_timelimit 0
mp_halftime 0
mp_match_end_restart 1
mp_startmoney 16000
mp_afterroundmoney 16000
mp_free_armor 2
mp_defuser_allocation 2
mp_ct_default_primary weapon_m4a1
mp_t_default_primary weapon_ak47
bot_quota 10
bot_quota_mode fill
bot_difficulty 1
bot_chatter off
bot_join_after_player 0
EOF

  cp -f "${CSGO_DIR}/cfg/cs2rl_server.cfg" "${CSGO_DIR}/cfg/gamemode_competitive_server.cfg"

  cat > "${CSGO_DIR}/cfg/cs2rl_client.cfg" <<'EOF'
sensitivity 1.0
m_yaw 0.022
m_pitch 0.022
fps_max 64
cl_showfps 0
cl_autohelp 0
gameinstructor_enable 0
bind "1" "slot1"
bind "2" "slot2"
bind "3" "slot3"
bind "4" "slot4"
bind "5" "slot5"
bind "6" "use weapon_flashbang"
bind "7" "use weapon_hegrenade"
bind "8" "use weapon_smokegrenade"
bind "9" "use weapon_molotov; use weapon_incgrenade"
bind "0" "use weapon_decoy"
EOF
}

start_server() {
  write_configs
  echo "[cs2rl] Starting -insecure +sv_lan 1 CS2 dedicated server on port ${SERVER_PORT} (bridge :${BRIDGE_PORT})..."
  export CS2RL_BRIDGE_PORT="${BRIDGE_PORT}"
  export LD_LIBRARY_PATH="${CS2_DIR}/game/bin/linuxsteamrt64:${LD_LIBRARY_PATH:-}"
  nohup "${CS2_BIN}" \
    -dedicated \
    -insecure \
    +sv_lan 1 \
    -port "${SERVER_PORT}" \
    -console \
    -usercon \
    +game_type 0 \
    +game_mode 1 \
    +map "${MAP_NAME}" \
    +maxplayers 10 \
    +exec cs2rl_server.cfg \
    > "${LOG_DIR}/server.log" 2>&1 &
  echo $! > "${LOG_DIR}/server.pid"
  echo "[cs2rl] Server PID $(cat "${LOG_DIR}/server.pid"), logs: ${LOG_DIR}/server.log"
}

start_client() {
  write_configs
  local xauth="${XAUTHORITY:-}"
  if [[ -z "${xauth}" ]]; then
    xauth="$(ls /var/run/sddm/* 2>/dev/null | head -n 1 || true)"
  fi
  echo "[cs2rl] Starting -insecure +sv_lan 1 Vulkan CS2 client (${CLIENT_W}x${CLIENT_H}) on DISPLAY=${DISPLAY_ID}..."
  export DISPLAY="${DISPLAY_ID}"
  if [[ -n "${xauth}" ]]; then
    export XAUTHORITY="${xauth}"
  fi
  export SDL_AUDIODRIVER=dummy
  export CS2RL_BRIDGE_DISABLE=1
  export LD_LIBRARY_PATH="${CS2_DIR}/game/bin/linuxsteamrt64:${LD_LIBRARY_PATH:-}"
  nohup "${CS2_BIN}" \
    -insecure \
    +sv_lan 1 \
    -vulkan \
    -windowed \
    -noborder \
    -w "${CLIENT_W}" \
    -h "${CLIENT_H}" \
    -nosound \
    -novid \
    -nojoy \
    -noreflex \
    +exec cs2rl_client.cfg \
    +connect "127.0.0.1:${SERVER_PORT}" \
    > "${LOG_DIR}/client.log" 2>&1 &
  echo $! > "${LOG_DIR}/client.pid"
  echo "[cs2rl] Client PID $(cat "${LOG_DIR}/client.pid"), logs: ${LOG_DIR}/client.log"
}

stop_all() {
  for name in client server; do
    if [[ -f "${LOG_DIR}/${name}.pid" ]]; then
      pid="$(cat "${LOG_DIR}/${name}.pid")"
      kill "${pid}" 2>/dev/null || true
      rm -f "${LOG_DIR}/${name}.pid"
    fi
  done
  pkill -f "${CS2_BIN}" 2>/dev/null || true
}

case "${1:-all}" in
  server) start_server ;;
  client) start_client ;;
  all)
    start_server
    sleep 5
    start_client
    ;;
  stop) stop_all ;;
  *)
    echo "Usage: $0 {server|client|all|stop}"
    exit 1
    ;;
esac
