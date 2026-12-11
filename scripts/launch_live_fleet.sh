#!/usr/bin/env bash
# Launch N parallel headless `-insecure +sv_lan 1` (Xvfb + CS2 server + CS2 Vulkan client) workers.
set -euo pipefail

NUM_WORKERS="${NUM_WORKERS:-4}"
CS2_DIR="${CS2_DIR:-/opt/cs2}"
CS2_BIN="${CS2_DIR}/game/bin/linuxsteamrt64/cs2"
CSGO_DIR="${CS2_DIR}/game/csgo"
BASE_SERVER_PORT="${BASE_SERVER_PORT:-27015}"
BASE_BRIDGE_PORT="${BASE_BRIDGE_PORT:-27099}"
BASE_DISPLAY="${BASE_DISPLAY:-10}"
BASE_VCON_PORT="${BASE_VCON_PORT:-29000}"
BASE_CLIENT_PORT="${BASE_CLIENT_PORT:-27200}"
MAP_NAME="${CS2_MAP:-de_dust2}"
CLIENT_W="${CS2_CLIENT_W:-448}"
CLIENT_H="${CS2_CLIENT_H:-252}"
STEAM_USER_LINUX="${STEAM_USER_LINUX:-user}"
FLEET_DIR="${CS2_FLEET_DIR:-/tmp/cs2rl_fleet}"
HUD_OFF="${CS2_HUD_OFF:-1}"
# Graphics preset written to cs2_video.txt: "low" (fleet default) or "mid" (render-setting checks).
VIDEO_PRESET="${CS2_VIDEO_PRESET:-low}"

mkdir -p "${FLEET_DIR}" && chmod 777 "${FLEET_DIR}"

# CPU layout, zero overlap: the first TRAINER_CORES cores are left free for the Python trainer
# (run it under `taskset -c 0-$((TRAINER_CORES - 1))`), then SERVER_CORES_PER_WORKER cores per
# dedicated server, then CLIENT_CORES_PER_WORKER disjoint cores per client. Unpinned, each
# client's ~195 threads starve the single-threaded server loop and the trainer; a stalled server
# overflows the client's netchan queue and drops it.
#   large box  (NUM_CPUS >= 13 + 6 * NUM_WORKERS, e.g. 61 cores / 8 workers): 13 trainer, 2 + 4
#   small box  (NUM_CPUS >=  3 + 4 * NUM_WORKERS, e.g. 23 cores / 5 workers):  3 trainer, 1 + 3
#   dense box  (NUM_CPUS >=  3 + 2 * NUM_WORKERS, e.g. 23 cores / 10 workers): 3 trainer, 4 server pool + rest client pool
NUM_CPUS="$(nproc)"
DENSE_POOL=0
if (( NUM_CPUS >= 13 + 6 * NUM_WORKERS )); then
  PIN_CORES=1; TRAINER_CORES="${TRAINER_CORES:-13}"
  SERVER_CORES_PER_WORKER=2; SERVER_THREADS=3
  CLIENT_CORES_PER_WORKER=4; CLIENT_THREADS=4
elif (( NUM_CPUS >= 3 + 4 * NUM_WORKERS )); then
  PIN_CORES=1; TRAINER_CORES="${TRAINER_CORES:-$((NUM_CPUS - 4 * NUM_WORKERS))}"
  SERVER_CORES_PER_WORKER=1; SERVER_THREADS=2
  CLIENT_CORES_PER_WORKER=3; CLIENT_THREADS=3
elif (( NUM_CPUS >= 3 + 2 * NUM_WORKERS )); then
  PIN_CORES=1; DENSE_POOL=1; TRAINER_CORES="${TRAINER_CORES:-3}"
  SERVER_POOL_CORES=$(( (NUM_WORKERS + 1) / 2 ))
  (( SERVER_POOL_CORES > 8 )) && SERVER_POOL_CORES=8
  SERVER_THREADS=2
  CLIENT_THREADS=2
else
  # Too few cores for a clean partition: leave scheduling to the kernel.
  PIN_CORES=0; TRAINER_CORES="${TRAINER_CORES:-0}"
  SERVER_CORES_PER_WORKER=1; SERVER_THREADS=2
  CLIENT_CORES_PER_WORKER=3; CLIENT_THREADS=3
fi
SERVER_CORE_BASE="${TRAINER_CORES}"
if (( DENSE_POOL )); then
  SERVER_POOL_HI=$((SERVER_CORE_BASE + SERVER_POOL_CORES - 1))
  CLIENT_CORE_BASE=$((SERVER_POOL_HI + 1))
  CLIENT_POOL_HI=$((NUM_CPUS - 1))
else
  CLIENT_CORE_BASE=$((SERVER_CORE_BASE + SERVER_CORES_PER_WORKER * NUM_WORKERS))
fi
core_range() {  # core_range <base> <cores_per_worker> <worker_idx> -> "lo-hi"
  local lo=$(($1 + $2 * $3))
  echo "${lo}-$((lo + $2 - 1))"
}
server_taskset() {
  if (( DENSE_POOL )); then
    echo "taskset -c ${SERVER_CORE_BASE}-${SERVER_POOL_HI}"
  elif (( PIN_CORES )); then
    echo "taskset -c $(core_range "${SERVER_CORE_BASE}" "${SERVER_CORES_PER_WORKER}" "$1")"
  fi
}
client_taskset() {
  if (( DENSE_POOL )); then
    echo "taskset -c ${CLIENT_CORE_BASE}-${CLIENT_POOL_HI}"
  elif (( PIN_CORES )); then
    echo "taskset -c $(core_range "${CLIENT_CORE_BASE}" "${CLIENT_CORES_PER_WORKER}" "$1")"
  fi
}
# The trainer's GPU (GPU 0) hosts only this many clients; the rest go to the other GPUs.
GPU0_CLIENTS="${GPU0_CLIENTS:-2}"

write_configs() {
  cat > "${CSGO_DIR}/cfg/cs2rl_server.cfg" <<'EOF'
sv_lan 1
sv_cheats 1
sv_hibernate_when_empty 0
mp_warmuptime 0
mp_freezetime 0
mp_round_restart_delay 0.35
mp_roundtime 0.45
mp_roundtime_defuse 0.45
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
bot_quota 9
bot_quota_mode normal
bot_difficulty 1
bot_chatter off
bot_join_after_player 0
EOF
  cp -f "${CSGO_DIR}/cfg/cs2rl_server.cfg" "${CSGO_DIR}/cfg/gamemode_competitive_server.cfg"

  cat > "${CSGO_DIR}/cfg/cs2rl_client.cfg" <<EOF
sensitivity 1.0
m_yaw 0.022
m_pitch 0.022
fps_max 28
fps_max_ui 16
engine_low_latency_sleep_after_client_tick 1
cl_showfps 0
cl_autohelp 0
gameinstructor_enable 0
r_drawtracers_firstperson 1
r_drawviewmodel 1
fov_cs_debug 0
$(if [[ "${HUD_OFF}" == "1" ]]; then
cat <<'HUDCFG'
cl_drawhud 0
crosshair 0
r_fullscreen_gamma 2.0
HUDCFG
else
cat <<'HUDCFG'
cl_drawhud 1
crosshair 1
HUDCFG
fi)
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
  chown "${STEAM_USER_LINUX}:users" "${CSGO_DIR}/cfg/cs2rl_server.cfg" "${CSGO_DIR}/cfg/gamemode_competitive_server.cfg" "${CSGO_DIR}/cfg/cs2rl_client.cfg" 2>/dev/null || true

  write_video_cfg
}

write_video_cfg() {
  # Lowest CS2 graphics preset across Steam userdata profiles minimizes per-client RAM/VRAM/CPU.
  # When HUD_OFF=1, enable CMAA and HDR detail=1 to better match CounterStrike-10K dataset renders.
  # Clients read this file at launch only, so rewriting it never changes a running client.
  local CMAA_VAL="0"
  local HDR_VAL="3"
  if [[ "${HUD_OFF}" == "1" ]]; then
    CMAA_VAL="1"
    HDR_VAL="1"
  fi
  # mid: CS2's medium tier (2x MSAA instead of CMAA, medium shadows/textures/particles/filtering).
  local LVL=0 MSAA=0 TEX_FILTER=0 SHADOW=0 DYN_SHADOW=0 TEX=0 PARTICLE=0 PARALLAX=0
  if [[ "${VIDEO_PRESET}" == "mid" ]]; then
    LVL=1; MSAA=2; CMAA_VAL=0; TEX_FILTER=1; SHADOW=1; DYN_SHADOW=1; TEX=1; PARTICLE=1; PARALLAX=1
  fi
  for udir in "/home/${STEAM_USER_LINUX}/.steam/debian-installation/userdata"/* "/home/${STEAM_USER_LINUX}/.local/share/Steam/userdata"/*; do
    [[ -d "${udir}" ]] || continue
    mkdir -p "${udir}/730/local/cfg"
    vcfg="${udir}/730/local/cfg/cs2_video.txt"
    cat > "${vcfg}" <<EOF
"video.cfg"
{
	"Version"		"17"
	"VendorID"		"4318"
	"DeviceID"		"11141"
	"setting.cpu_level"		"${LVL}"
	"setting.gpu_mem_level"		"${LVL}"
	"setting.gpu_level"		"${LVL}"
	"setting.knowndevice"		"1"
	"setting.defaultres"		"${CLIENT_W}"
	"setting.defaultresheight"		"${CLIENT_H}"
	"setting.refreshrate_numerator"		"0"
	"setting.refreshrate_denominator"		"0"
	"setting.fullscreen"		"0"
	"setting.coop_fullscreen"		"0"
	"setting.nowindowborder"		"1"
	"setting.mat_vsync"		"0"
	"setting.fullscreen_min_on_focus_loss"		"0"
	"setting.high_dpi"		"0"
	"Autoconfig"		"2"
	"setting.shaderquality"		"0"
	"setting.r_texturefilteringquality"		"${TEX_FILTER}"
	"setting.msaa_samples"		"${MSAA}"
	"setting.r_csgo_cmaa_enable"		"${CMAA_VAL}"
	"setting.videocfg_shadow_quality"		"${SHADOW}"
	"setting.videocfg_dynamic_shadows"		"${DYN_SHADOW}"
	"setting.videocfg_texture_detail"		"${TEX}"
	"setting.videocfg_particle_detail"		"${PARTICLE}"
	"setting.videocfg_ao_detail"		"0"
	"setting.videocfg_parallax_detail"		"${PARALLAX}"
	"setting.videocfg_hdr_detail"		"${HDR_VAL}"
	"setting.videocfg_fsr_detail"		"0"
}
EOF
    chown "${STEAM_USER_LINUX}:users" "${vcfg}" 2>/dev/null || true
  done
}

stop_fleet() {
  echo "[fleet] Stopping all CS2 servers, CS2 clients, and fleet Xvfb instances..."
  for pidfile in "${FLEET_DIR}"/w*/client.pid "${FLEET_DIR}"/w*/server.pid "${FLEET_DIR}"/w*/xvfb.pid; do
    if [[ -f "${pidfile}" ]]; then
      kill -9 "$(cat "${pidfile}")" 2>/dev/null || true
      rm -f "${pidfile}"
    fi
  done
  # client.pid is the `unshare` wrapper; sweep all possible worker indices so lowering NUM_WORKERS never orphans clients.
  local max_sweep=$(( NUM_WORKERS > 32 ? NUM_WORKERS : 32 ))
  for ((i = 0; i < max_sweep; i++)); do
    for pid in $(pgrep -u "${STEAM_USER_LINUX}" -f -- "-vconport $((BASE_VCON_PORT + i)) " || true); do
      kill -9 "${pid}" 2>/dev/null || true
    done
  done
  rm -rf "${FLEET_DIR}"/w*/priv_tmp 2>/dev/null || true
  sleep 1
}

start_worker() {
  local idx="$1"
  local wdir="${FLEET_DIR}/w${idx}"
  local srv_port=$((BASE_SERVER_PORT + idx))
  local br_port=$((BASE_BRIDGE_PORT + idx))
  local disp=":$((BASE_DISPLAY + idx))"
  local vcon_port=$((BASE_VCON_PORT + idx))
  local cli_port=$((BASE_CLIENT_PORT + idx))

  mkdir -p "${wdir}" "${wdir}/priv_tmp/.X11-unix"
  chmod 777 "${wdir}"
  chmod 1777 "${wdir}/priv_tmp"

  # 1. Start dedicated Xvfb display with MIT-SHM + XTEST
  Xvfb "${disp}" -screen 0 "${CLIENT_W}x${CLIENT_H}x24" -ac +extension MIT-SHM +extension XTEST \
    > "${wdir}/xvfb.log" 2>&1 < /dev/null &
  echo $! > "${wdir}/xvfb.pid"

  # 2. Start -insecure +sv_lan 1 CS2 dedicated server with CS2RLBridge on br_port
  (
    export CS2RL_BRIDGE_PORT="${br_port}"
    export LD_LIBRARY_PATH="${CS2_DIR}/game/bin/linuxsteamrt64:${LD_LIBRARY_PATH:-}"
    # shellcheck disable=SC2046
    exec $(server_taskset "${idx}") "${CS2_BIN}" \
      -dedicated \
      -insecure \
      +sv_lan 1 \
      -port "${srv_port}" \
      -console \
      -usercon \
      +game_type 0 \
      +game_mode 1 \
      +map "${MAP_NAME}" \
      +maxplayers 12 \
      -threads "${SERVER_THREADS}" \
      +exec cs2rl_server.cfg
  ) > "${wdir}/server.log" 2>&1 < /dev/null &
  echo $! > "${wdir}/server.pid"

  echo "[fleet] Worker ${idx}: Xvfb=${disp}, server=127.0.0.1:${srv_port}, bridge=127.0.0.1:${br_port}"
}

start_client_for_worker() {
  local idx="$1"
  local wdir="${FLEET_DIR}/w${idx}"
  local srv_port=$((BASE_SERVER_PORT + idx))
  local disp=":$((BASE_DISPLAY + idx))"
  local vcon_port=$((BASE_VCON_PORT + idx))
  local cli_port=$((BASE_CLIENT_PORT + idx))

  # Clear any stale source_engine lockfile inside priv_tmp before mounting /tmp.
  rm -rf "${wdir}/priv_tmp"
  mkdir -p "${wdir}" "${wdir}/priv_tmp/.X11-unix"
  chmod 777 "${wdir}"
  chmod 1777 "${wdir}/priv_tmp"

  # Detect NVIDIA GPUs and shard CS2 Vulkan clients evenly across them inside unshare -m.
  local gpu_devs=()
  for d in /dev/nvidia[0-9]*; do
    [[ -c "${d}" ]] && gpu_devs+=("${d}")
  done
  local num_gpus="${#gpu_devs[@]}"
  local assigned_gpu="0"
  local gpu_hide_cmds=""
  if (( num_gpus > 1 )); then
    if (( idx < GPU0_CLIENTS )); then
      assigned_gpu=0
    else
      assigned_gpu=$((1 + (idx - GPU0_CLIENTS) % (num_gpus - 1)))
    fi
    # On NVIDIA 575+ drivers, bind-mounting /dev/null over higher-indexed GPUs breaks
    # Vulkan WSI present support on GPU 0. Hide only GPUs before assigned_gpu so
    # assigned_gpu is enumerated first (and is the sole device with present support).
    for g_i in "${!gpu_devs[@]}"; do
      if (( g_i < assigned_gpu )); then
        gpu_hide_cmds+="mount --bind /dev/null '${gpu_devs[$g_i]}'; "
      fi
    done
  fi
  local vk_icd="/etc/vulkan/icd.d/nvidia_icd.json"
  [[ -f "${vk_icd}" ]] || vk_icd="/usr/share/vulkan/icd.d/nvidia_icd.json"

  unshare -m bash -c "
    mount --make-rprivate /
    ${gpu_hide_cmds}
    mount --bind /tmp/.X11-unix '${wdir}/priv_tmp/.X11-unix'
    mount --bind '${wdir}/priv_tmp' /tmp
    su - '${STEAM_USER_LINUX}' -c \"
      export DISPLAY='${disp}'
      unset XAUTHORITY
      export SDL_AUDIODRIVER=dummy
      export CS2RL_BRIDGE_DISABLE=1
      export SteamAppId=730
      export SteamGameId=730
      export VK_ICD_FILENAMES='${vk_icd}'
      export LD_LIBRARY_PATH='${CS2_DIR}/game/bin/linuxsteamrt64':\\\${LD_LIBRARY_PATH:-}
      cd '${CS2_DIR}/game'
      exec $(client_taskset ${idx}) '${CS2_BIN}' \
        -insecure +sv_lan 1 -vulkan -windowed -noborder \
        -w '${CLIENT_W}' -h '${CLIENT_H}' \
        -nosound -novid -nojoy -noreflex -threads '${CLIENT_THREADS}' \
        -vconport '${vcon_port}' +clientport '${cli_port}' \
        +exec cs2rl_client.cfg +connect 127.0.0.1:'${srv_port}'
    \"
  " > "${wdir}/client.log" 2>&1 < /dev/null &
  echo $! > "${wdir}/client.pid"
  echo "[fleet] Worker ${idx}: launched CS2 Vulkan client (${CLIENT_W}x${CLIENT_H}, GPU ${assigned_gpu}/${num_gpus}) -> 127.0.0.1:${srv_port}"
}

vcon_send() {
  local vcon_port="$1"
  local cmd="$2"
  python3 - "$vcon_port" "$cmd" <<'PY' >/dev/null 2>&1 || true
import socket, struct, sys, time
port = int(sys.argv[1])
cmd = sys.argv[2]
s = socket.create_connection(("127.0.0.1", port), timeout=1.5)
payload = cmd.encode("utf-8") + b"\x00"
pkt = struct.pack(">4sIHH", b"CMND", 0x00D40000, 12 + len(payload), 0) + payload
s.sendall(pkt)
# Keep reading the client's console stream: closing with unread data resets the socket and drops the command.
s.settimeout(0.2)
end = time.time() + 1.0
while time.time() < end:
    try:
        if not s.recv(65536):
            break
    except OSError:
        pass
s.close()
PY
}

focus_xvfb_window() {
  local disp="$1"
  DISPLAY="${disp}" xdotool search --onlyvisible --class ".*" windowactivate --sync >/dev/null 2>&1 || true
}

start_fleet() {
  stop_fleet
  write_configs
  # Ensure 64-bit steamclient.so is discoverable by dedicated servers (avoids SteamGameServer_Init segfault).
  if [[ ! -e /root/.steam/sdk64/steamclient.so ]]; then
    for cand in \
      /root/.local/share/Steam/steamcmd/linux64/steamclient.so \
      /opt/cs2/game/bin/linuxsteamrt64/steamclient.so \
      "/home/${STEAM_USER_LINUX}/.local/share/Steam/linux64/steamclient.so"; do
      if [[ -f "${cand}" ]]; then
        mkdir -p /root/.steam/sdk64 /root/.steam/sdk32
        ln -sf "${cand}" /root/.steam/sdk64/steamclient.so
        echo "[fleet] Linked /root/.steam/sdk64/steamclient.so -> ${cand}"
        break
      fi
    done
  fi
  echo "730" > "${CS2_DIR}/game/bin/linuxsteamrt64/steam_appid.txt"
  chown "${STEAM_USER_LINUX}:users" "${CS2_DIR}/game/bin/linuxsteamrt64/steam_appid.txt" 2>/dev/null || true

  for ((i = 0; i < NUM_WORKERS; i++)); do
    start_worker "${i}"
  done

  echo "[fleet] Waiting for ${NUM_WORKERS} dedicated servers to report /health..."
  for ((i = 0; i < NUM_WORKERS; i++)); do
    local br_port=$((BASE_BRIDGE_PORT + i))
    for _t in $(seq 1 40); do
      if curl -sf "http://127.0.0.1:${br_port}/health" | grep -q '"map_name":"de_dust2"'; then
        break
      fi
      sleep 1
    done
    # Ensure bot_quota leaves room for human + 9 bots = 10 players.
    curl -sf -X POST "http://127.0.0.1:${br_port}/cmd" \
      -H "Content-Type: application/json" \
      -d '{"command":"bot_quota_mode normal; bot_quota 9; mp_freezetime 0"}' >/dev/null || true
  done

  # Stagger client launches slightly to avoid simultaneous disk/shader contention.
  local stagger_sec=4
  (( NUM_WORKERS >= 10 )) && stagger_sec=2
  for ((i = 0; i < NUM_WORKERS; i++)); do
    start_client_for_worker "${i}"
    sleep "${stagger_sec}"
  done

  echo "[fleet] Waiting for all ${NUM_WORKERS} clients to join their dedicated servers..."
  for _t in $(seq 1 120); do
    local joined=0
    for ((i = 0; i < NUM_WORKERS; i++)); do
      local br_port=$((BASE_BRIDGE_PORT + i))
      local srv_port=$((BASE_SERVER_PORT + i))
      local vcon_port=$((BASE_VCON_PORT + i))
      local disp=":$((BASE_DISPLAY + i))"
      local h
      h="$(curl -sf --max-time 1 "http://127.0.0.1:${br_port}/health" || true)"
      if echo "${h}" | grep -q '"human_players":1'; then
        joined=$((joined + 1))
      else
        (
          focus_xvfb_window "${disp}"
          # Give +connect on the client CLI ~40s to finish initial map load before retrying connect.
          if (( _t >= 20 && _t % 15 == 5 )); then
            vcon_send "${vcon_port}" "connect 127.0.0.1:${srv_port}"
          fi
          vcon_send "${vcon_port}" "jointeam 3"
        ) &
      fi
    done
    wait
    if [[ "${joined}" -ge "${NUM_WORKERS}" ]]; then
      echo "[fleet] All ${NUM_WORKERS}/${NUM_WORKERS} workers connected and live!"
      break
    fi
    sleep 2
  done

  # Ensure every Xvfb client window holds X11 input focus for XTest.
  for ((i = 0; i < NUM_WORKERS; i++)); do
    focus_xvfb_window ":$((BASE_DISPLAY + i))"
  done

  status_fleet
}

rejoin_fleet() {
  # Bring back workers whose client dropped, without touching healthy workers or other cs2 processes.
  for ((i = 0; i < NUM_WORKERS; i++)); do
    local br_port=$((BASE_BRIDGE_PORT + i))
    local wdir="${FLEET_DIR}/w${i}"
    if curl -sf "http://127.0.0.1:${br_port}/health" | grep -q '"human_players":1'; then
      continue
    fi
    if ! pgrep -u "${STEAM_USER_LINUX}" -f -- "-vconport $((BASE_VCON_PORT + i)) " >/dev/null; then
      echo "[fleet] w${i}: client process is gone, clearing stale priv_tmp and relaunching"
      rm -rf "${wdir}/priv_tmp"
      mkdir -p "${wdir}/priv_tmp/.X11-unix"
      chmod 1777 "${wdir}/priv_tmp"
      start_client_for_worker "${i}"
      sleep 4
    fi
  done
  for _t in $(seq 1 90); do
    local joined=0
    for ((i = 0; i < NUM_WORKERS; i++)); do
      local br_port=$((BASE_BRIDGE_PORT + i))
      if curl -sf --max-time 1 "http://127.0.0.1:${br_port}/health" | grep -q '"human_players":1'; then
        joined=$((joined + 1))
      else
        (
          focus_xvfb_window ":$((BASE_DISPLAY + i))"
          if (( _t >= 16 && _t % 15 == 1 )); then
            vcon_send "$((BASE_VCON_PORT + i))" "connect 127.0.0.1:$((BASE_SERVER_PORT + i))"
          fi
          vcon_send "$((BASE_VCON_PORT + i))" "jointeam 3"
        ) &
      fi
    done
    wait
    [[ "${joined}" -ge "${NUM_WORKERS}" ]] && break
    sleep 2
  done
  if [[ "${HUD_OFF}" == "1" ]]; then
    echo "[fleet] Applying post-join HUD-off cvars via VConsole2 (cl_drawhud 0 requires sv_cheats 1 on server)..."
    for ((i = 0; i < NUM_WORKERS; i++)); do
      vcon_send "$((BASE_VCON_PORT + i))" "cl_drawhud 0; crosshair 0; r_drawviewmodel 1; r_fullscreen_gamma 2.0"
    done
  fi
  status_fleet
}

status_fleet() {
  echo "=== FLEET STATUS (${NUM_WORKERS} workers) ==="
  for ((i = 0; i < NUM_WORKERS; i++)); do
    local br_port=$((BASE_BRIDGE_PORT + i))
    local h
    h="$(curl -sf "http://127.0.0.1:${br_port}/health" || echo '{"ok":false}')"
    echo "  w${i} (:${BASE_DISPLAY}+${i}, bridge:${br_port}): ${h}"
  done
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
  free -h
}

restart_clients() {
  # Relaunch only the given workers' clients (and their Xvfb screens) at CS2_CLIENT_W x CS2_CLIENT_H
  # with CS2_VIDEO_PRESET; servers and every other worker keep running. The default low preset at
  # 448x252 is written back afterwards, so later relaunches get the fleet default.
  local idx
  for idx in "$@"; do
    local wdir="${FLEET_DIR}/w${idx}"
    if [[ -f "${wdir}/client.pid" ]]; then kill -9 "$(cat "${wdir}/client.pid")" 2>/dev/null || true; fi
    for pid in $(pgrep -u "${STEAM_USER_LINUX}" -f -- "-vconport $((BASE_VCON_PORT + idx)) " || true); do
      kill -9 "${pid}" 2>/dev/null || true
    done
    if [[ -f "${wdir}/xvfb.pid" ]]; then kill "$(cat "${wdir}/xvfb.pid")" 2>/dev/null || true; fi
  done
  sleep 2
  write_video_cfg
  for idx in "$@"; do
    local disp=":$((BASE_DISPLAY + idx))"
    Xvfb "${disp}" -screen 0 "${CLIENT_W}x${CLIENT_H}x24" -ac +extension MIT-SHM +extension XTEST \
      > "${FLEET_DIR}/w${idx}/xvfb.log" 2>&1 < /dev/null &
    echo $! > "${FLEET_DIR}/w${idx}/xvfb.pid"
    sleep 1
    start_client_for_worker "${idx}"
    sleep 2
  done
  local joined=0
  for _t in $(seq 1 120); do
    joined=0
    for idx in "$@"; do
      if curl -sf --max-time 1 "http://127.0.0.1:$((BASE_BRIDGE_PORT + idx))/health" | grep -q '"human_players":1'; then
        joined=$((joined + 1))
      else
        (
          focus_xvfb_window ":$((BASE_DISPLAY + idx))"
          if (( _t >= 20 && _t % 15 == 5 )); then
            vcon_send "$((BASE_VCON_PORT + idx))" "connect 127.0.0.1:$((BASE_SERVER_PORT + idx))"
          fi
          vcon_send "$((BASE_VCON_PORT + idx))" "jointeam 3"
        ) &
      fi
    done
    wait
    [[ "${joined}" -ge "$#" ]] && break
    sleep 2
  done
  for idx in "$@"; do
    if [[ "${HUD_OFF}" == "1" ]]; then
      vcon_send "$((BASE_VCON_PORT + idx))" "cl_drawhud 0; crosshair 0; r_drawviewmodel 1; r_fullscreen_gamma 2.0"
    fi
    focus_xvfb_window ":$((BASE_DISPLAY + idx))"
  done
  (VIDEO_PRESET=low CLIENT_W=448 CLIENT_H=252 write_video_cfg)
  echo "[fleet] restart-client: ${joined}/$# joined at ${CLIENT_W}x${CLIENT_H}, preset ${VIDEO_PRESET}"
}

case "${1:-start}" in
  start) start_fleet ;;
  stop) stop_fleet ;;
  status) status_fleet ;;
  rejoin) rejoin_fleet ;;
  restart-client) shift; restart_clients "$@" ;;
  *)
    echo "Usage: NUM_WORKERS=4 $0 {start|stop|status|rejoin|restart-client IDX...}"
    exit 1
    ;;
esac
