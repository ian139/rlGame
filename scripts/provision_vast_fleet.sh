#!/usr/bin/env bash
# One-command provisioning for a fresh Vast.ai KVM Linux box running the CS2 live RL fleet.
#
# Rent a KVM VM (requires vms_enabled=True, e.g. Ubuntu Desktop VM template):
#   vastai search offers 'num_gpus=2 gpu_name=RTX_4090 vms_enabled=True disk_space>=220 inet_down>=500 reliability>=0.98 rented=False' -o 'dph+'
#   vastai create instance <OFFER_ID> --template_hash f9bb9652ab48da78a288dc982035ccb4 --disk 220
#
# Usage (from Mac):
#   ./scripts/provision_vast_fleet.sh <HOST> <PORT> [NUM_WORKERS] [SSH_KEY]
#
# What it does (and times):
#   1. Base OS packages, 32G swapfile, `user` in video/render groups
#   2. Clone/update rlGame repo, Python 3.12 venv + deps via uv
#   3. Install rustup + maturin, build rust/cs2sim_core, copy Dust2 collision mesh, run test_sim_nav.py
#   4. Stream Steam auth backup from ~/.config/cs2rl/cs2rl_steam_auth_state.tar.gz over SSH stdin
#      (never leaves the tarball on disk on the remote box)
#   5. Install CS2 (via steamcmd if /opt/cs2 missing), start Xvfb :99 + Steam, launch HUD-free fleet
#   6. Verify all workers report human_players == 1
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: $0 <HOST> <PORT> [NUM_WORKERS=10] [SSH_KEY=~/.ssh/id_ed25519_vast]" >&2
  exit 2
fi

HOST="$1"
PORT="$2"
NUM_WORKERS="${3:-10}"
SSH_KEY="${4:-${HOME}/.ssh/id_ed25519_vast}"
# Clients on GPU 0 (shared with PyTorch); the rest go to GPU 1. ~2.5-3 GB VRAM per client on a 24 GB card.
GPU0_CLIENTS="${GPU0_CLIENTS:-$(( NUM_WORKERS * 2 / 5 ))}"
STEAM_AUTH_LOCAL="${HOME}/.config/cs2rl/cs2rl_steam_auth_state.tar.gz"
LOCAL_REPO="$(cd "$(dirname "$0")/.." && pwd)"
SSH_OPTS=(-i "${SSH_KEY}" -p "${PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)
SCP_OPTS=(-i "${SSH_KEY}" -P "${PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)

if [[ ! -f "${STEAM_AUTH_LOCAL}" ]]; then
  echo "ERROR: Steam auth backup not found at ${STEAM_AUTH_LOCAL}" >&2
  exit 1
fi
if [[ ! -f "${LOCAL_REPO}/data/cs2_extract/de_dust2_collision_v2.npz" ]]; then
  echo "ERROR: Dust2 collision mesh missing at ${LOCAL_REPO}/data/cs2_extract/de_dust2_collision_v2.npz" >&2
  exit 1
fi

# Point the local live dashboard (scripts/live_dashboard.py, :8910) at this box. It re-reads the
# file before every poll, so no restart is needed when boxes change.
BOX_FILE="${HOME}/.config/cs2rl/current_box.json"
mkdir -p "$(dirname "${BOX_FILE}")"
printf '{"ssh_host": "root@%s", "ssh_port": %s, "updated": "%s"}\n' "${HOST}" "${PORT}" "$(date -u +%FT%TZ)" > "${BOX_FILE}"

T0=$(date +%s)
echo "=== [1/6] Base packages, swap, and user groups on ${HOST}:${PORT} ==="
ssh "${SSH_OPTS[@]}" "root@${HOST}" 'set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
# Fresh KVM images run unattended-upgrades on boot and hold the dpkg lock for 10+ min (2026-12-13).
systemctl mask --now apt-daily.timer apt-daily-upgrade.timer apt-daily.service apt-daily-upgrade.service unattended-upgrades.service >/dev/null 2>&1 || true
for _ in $(seq 1 60); do fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1 || break; sleep 5; done
apt-get update -qq
apt-get install -y -qq xvfb xdotool x11-utils x11-apps dbus-x11 libva2 libva-x11-2 libva-drm2 libcurl4 libvulkan1 mesa-vulkan-drivers git curl rsync unzip ca-certificates build-essential pkg-config libssl-dev lib32gcc-s1 lib32stdc++6 libsdl2-2.0-0
id -u user >/dev/null 2>&1 || useradd -m -s /bin/bash -G users,video user
getent group render >/dev/null && usermod -aG render user || true
if ! swapon --show 2>/dev/null | grep -q /swapfile; then
  if [[ ! -f /swapfile ]]; then
    (fallocate -l 32G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile) || rm -f /swapfile
  else
    swapon /swapfile || true
  fi
fi
'

echo "=== [2/6] Stream clean committed HEAD via git bundle (no remote token), set up Python venv ==="
git -C "${LOCAL_REPO}" bundle create - HEAD | ssh "${SSH_OPTS[@]}" "root@${HOST}" 'set -euo pipefail
if ! command -v uv >/dev/null 2>&1 && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
cat > /tmp/rlGame_head.bundle
rm -rf /root/rlGame_repo_tmp
git clone /tmp/rlGame_head.bundle /root/rlGame_repo_tmp
rm -f /tmp/rlGame_head.bundle
if [[ ! -d /root/rlGame ]]; then
  mv /root/rlGame_repo_tmp /root/rlGame
else
  rsync -a --delete --exclude .venv --exclude runs --exclude data/cs2_extract /root/rlGame_repo_tmp/ /root/rlGame/
  rm -rf /root/rlGame_repo_tmp
fi
cd /root/rlGame
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python -e . maturin pytest
mkdir -p /root/rlGame/data/cs2_extract
'

echo "=== [3/6] Copy Dust2 collision mesh, build rust/cs2sim_core, run test_sim_nav.py ==="
scp "${SCP_OPTS[@]}" \
  "${LOCAL_REPO}/data/cs2_extract/de_dust2_collision_v2.npz" \
  "${LOCAL_REPO}/data/cs2_extract/"*.json \
  "root@${HOST}:/root/rlGame/data/cs2_extract/"

ssh "${SSH_OPTS[@]}" "root@${HOST}" "SKIP_TESTS=${SKIP_TESTS:-0}; "'set -euo pipefail
if ! command -v cargo >/dev/null 2>&1 && [[ ! -x "$HOME/.cargo/bin/cargo" ]]; then
  curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd /root/rlGame/rust/cs2sim_core
VIRTUAL_ENV=/root/rlGame/.venv /root/rlGame/.venv/bin/maturin develop --release
cd /root/rlGame
if [[ "${SKIP_TESTS:-0}" != 1 ]]; then PYTHONPATH=src .venv/bin/pytest tests/test_live_cs2.py tests/test_eval_ab.py tests/test_sim_bridge.py tests/test_sim_fingerprint.py tests/test_sim_nav.py -q; else echo 'SKIP_TESTS=1: test gate skipped'; fi
PYTHONPATH=src .venv/bin/python -m cs2rl.sim.fingerprint --show --max-players 6
'

echo "=== [4/6] Stream Steam auth backup over SSH stdin (no tarball saved on remote) ==="
# SKIP_STEAM_AUTH_RESTORE=1 when Steam is already signed in on the box (e.g. signed in by hand
# because the saved session was refused): restoring would overwrite the live session's files.
if [[ "${SKIP_STEAM_AUTH_RESTORE:-0}" == "1" ]]; then
  echo "Skipping the Steam auth restore (SKIP_STEAM_AUTH_RESTORE=1)"
else
  ssh "${SSH_OPTS[@]}" "root@${HOST}" 'mkdir -p /home/user && tar -xzf - -C /home/user && chown -R user:users /home/user/.steam /home/user/.local 2>/dev/null || true' < "${STEAM_AUTH_LOCAL}"
fi

echo "=== [5/6] Install CS2 + Metamod + CounterStrikeSharp + CS2RLBridge (if missing), start Steam + HUD-free fleet ==="
ssh "${SSH_OPTS[@]}" "root@${HOST}" "set -euo pipefail
if [[ ! -x /opt/cs2/game/bin/linuxsteamrt64/cs2 ]]; then
  echo 'Installing CS2 (appid 730) via steamcmd...'
  mkdir -p /opt/steamcmd /opt/cs2
  if [[ ! -x /opt/steamcmd/steamcmd.sh ]]; then
    curl -sqL 'https://steamcdn-a.akamaihd.net/client/installer/steamcmd_linux.tar.gz' | tar -xzf - -C /opt/steamcmd
  fi
  /opt/steamcmd/steamcmd.sh +force_install_dir /opt/cs2 +login anonymous +app_update 730 validate +quit
fi
mkdir -p /root/.steam/sdk64 /home/user/.steam/sdk64
if [[ -f /opt/steamcmd/linux64/steamclient.so ]]; then
  ln -sf /opt/steamcmd/linux64/steamclient.so /root/.steam/sdk64/steamclient.so
  ln -sf /opt/steamcmd/linux64/steamclient.so /home/user/.steam/sdk64/steamclient.so
fi
if [[ ! -x /home/user/.local/share/Steam/steam.sh ]]; then
  dpkg --add-architecture i386
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libgl1:i386 libc6:i386 libstdc++6:i386 libx11-6:i386 libxtst6:i386 xz-utils
  curl -sSL https://cdn.akamai.steamstatic.com/client/installer/steam.deb -o /tmp/steam.deb
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq /tmp/steam.deb || apt-get -f install -y -qq
  rm -f /tmp/steam.deb
  mkdir -p /home/user/.local/share/Steam
  tar -xJf /usr/lib/steam/bootstraplinux_ubuntu12_32.tar.xz -C /home/user/.local/share/Steam
fi
chown -R user:users /home/user/.local /home/user/.steam 2>/dev/null || true
if [[ ! -f /opt/cs2/game/csgo/addons/counterstrikesharp/plugins/CS2RLBridge/CS2RLBridge.dll ]]; then
  echo 'Installing Metamod:Source 2.0, CounterStrikeSharp v1.0.381, and building CS2RLBridge...'
  mkdir -p /tmp/cs2_addons
  if [[ ! -x /root/.dotnet/dotnet ]]; then
    curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 10.0 --install-dir /root/.dotnet
  fi
  export PATH=\"/root/.dotnet:\$PATH\"
  cd /root/rlGame/cs2_plugin/CS2RLBridge
  dotnet build -c Release -o /tmp/cs2_addons/CS2RLBridge_out
  MM_FILE=\$(curl -sL https://mms.alliedmods.net/mmsdrop/2.0/mmsource-latest-linux)
  curl -sSL \"https://mms.alliedmods.net/mmsdrop/2.0/\${MM_FILE}\" -o /tmp/cs2_addons/mmsource.tar.gz
  tar -xzf /tmp/cs2_addons/mmsource.tar.gz -C /opt/cs2/game/csgo/
  curl -sSL 'https://github.com/roflmuffin/CounterStrikeSharp/releases/download/v1.0.381/counterstrikesharp-with-runtime-linux-1.0.381.zip' -o /tmp/cs2_addons/css.zip
  unzip -qo /tmp/cs2_addons/css.zip -d /opt/cs2/game/csgo/
  mkdir -p /opt/cs2/game/csgo/addons/counterstrikesharp/plugins/CS2RLBridge
  cp -a /tmp/cs2_addons/CS2RLBridge_out/* /opt/cs2/game/csgo/addons/counterstrikesharp/plugins/CS2RLBridge/
  if ! grep -q 'csgo/addons/metamod' /opt/cs2/game/csgo/gameinfo.gi; then
    python3 -c 'p=\"/opt/cs2/game/csgo/gameinfo.gi\"; s=open(p).read(); s=s.replace(\"Game_LowViolence\tcsgo_lv\", \"Game\tcsgo/addons/metamod\n\t\t\tGame_LowViolence\tcsgo_lv\", 1); open(p,\"w\").write(s)'
  fi
  rm -rf /tmp/cs2_addons
  chown -R user:users /opt/cs2/game/csgo/cfg 2>/dev/null || true
fi
# Match the Xvfb process itself: \`pgrep -f 'Xvfb :99'\` also matches this shell's own command line,
# which contains that text, so it never started Xvfb and Steam exited with no display (2026-12-09/10).
pgrep -x Xvfb -a | grep -q ' :99 ' || (setsid nohup Xvfb :99 -screen 0 1280x800x24 -ac >/tmp/xvfb99.log 2>&1 < /dev/null &)
sleep 2
if ! pgrep -u user -f 'steamwebhelper|ubuntu12_32/steam' >/dev/null; then
  su - user -c 'DISPLAY=:99 nohup dbus-run-session -- /home/user/.local/share/Steam/steam.sh -no-cef-sandbox >/tmp/steam99.log 2>&1 < /dev/null &'
fi
# A fresh Steam client self-updates for a few minutes before its UI (steamwebhelper) starts and it
# signs in with the restored session. Clients launched before that never join their servers.
echo 'Waiting up to 6 min for the Steam client UI...'
for i in \$(seq 1 72); do
  pgrep -u user -f steamwebhelper >/dev/null && break
  sleep 5
done
pgrep -u user -f steamwebhelper >/dev/null && echo \"Steam UI up after ~\$((i * 5))s\" || echo 'WARNING: Steam UI not up after 6 min'
sleep 30
CONN_LOG=/home/user/.local/share/Steam/logs/connection_log.txt
[[ -f \$CONN_LOG ]] && { echo '--- Steam connection_log (tail) ---'; tail -n 5 \$CONN_LOG; } || true
cd /root/rlGame
NUM_WORKERS=${NUM_WORKERS} GPU0_CLIENTS=${GPU0_CLIENTS} CS2_HUD_OFF=1 bash scripts/launch_live_fleet.sh
"

echo "=== [6/6] Preflight health check (human_players == 1 on all ${NUM_WORKERS} workers) ==="
ssh "${SSH_OPTS[@]}" "root@${HOST}" "set -euo pipefail
for i in \$(seq 0 $((NUM_WORKERS - 1))); do
  port=\$((27099 + i))
  hp=\$(curl -s http://127.0.0.1:\${port}/health | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get(\"human_players\",0))')
  echo \"w\${i} (:\${port}): human_players=\${hp}\"
  if [[ \"\${hp}\" != \"1\" ]]; then
    echo \"ERROR: w\${i} has human_players=\${hp} != 1; diagnostics follow\" >&2
    echo '--- /tmp/steam99.log (tail) ---'; tail -n 25 /tmp/steam99.log 2>/dev/null || true
    echo '--- Steam connection_log (tail) ---'; tail -n 15 /home/user/.local/share/Steam/logs/connection_log.txt 2>/dev/null || true
    echo '--- windows on :99 and :10 ---'
    DISPLAY=:99 xwininfo -root -tree 2>/dev/null | grep -v 'has no name' | head -15 || true
    DISPLAY=:10 xwininfo -root -tree 2>/dev/null | grep -v 'has no name' | head -15 || true
    echo '--- w0 client.log (tail) ---'; tail -n 25 /tmp/cs2rl_fleet/w0/client.log 2>/dev/null || true
    for d in 99 10; do
      DISPLAY=:\${d} xwd -root -silent 2>/dev/null > /tmp/screen_\${d}.xwd || true
    done
    echo 'Screenshots: /tmp/screen_99.xwd /tmp/screen_10.xwd (convert with ImageMagick or Pillow)'
    exit 1
  fi
done
"

T1=$(date +%s)
ELAPSED=$((T1 - T0))
echo "=== PROVISIONING COMPLETE in ${ELAPSED}s ($((ELAPSED / 60))m $((ELAPSED % 60))s) ==="
