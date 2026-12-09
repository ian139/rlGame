#!/usr/bin/env bash
# One-command provisioning for a fresh Vast.ai KVM Linux box running the CS2 live RL fleet.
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

T0=$(date +%s)
echo "=== [1/6] Base packages, swap, and user groups on ${HOST}:${PORT} ==="
ssh "${SSH_OPTS[@]}" "root@${HOST}" 'set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq xvfb xdotool libva2 libva-x11-2 libva-drm2 libcurl4 libvulkan1 mesa-vulkan-drivers git curl rsync unzip ca-certificates build-essential pkg-config libssl-dev
id -u user >/dev/null 2>&1 || useradd -m -s /bin/bash -G users,video,render user
usermod -aG video,render user || true
if ! swapon --show | grep -q /swapfile; then
  if [[ ! -f /swapfile ]]; then
    fallocate -l 32G /swapfile && chmod 600 /swapfile && mkswap /swapfile
  fi
  swapon /swapfile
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

ssh "${SSH_OPTS[@]}" "root@${HOST}" 'set -euo pipefail
if ! command -v cargo >/dev/null 2>&1 && [[ ! -x "$HOME/.cargo/bin/cargo" ]]; then
  curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd /root/rlGame/rust/cs2sim_core
VIRTUAL_ENV=/root/rlGame/.venv /root/rlGame/.venv/bin/maturin develop --release
cd /root/rlGame
PYTHONPATH=src .venv/bin/pytest --collect-only -q tests/test_live_cs2.py tests/test_eval_ab.py tests/test_sim_bridge.py tests/test_sim_fingerprint.py tests/test_sim_nav.py
PYTHONPATH=src .venv/bin/pytest tests/test_sim_bridge.py tests/test_sim_fingerprint.py tests/test_sim_nav.py -v
PYTHONPATH=src .venv/bin/python -m cs2rl.sim.fingerprint --show --max-players 6
'

echo "=== [4/6] Stream Steam auth backup over SSH stdin (no tarball saved on remote) ==="
ssh "${SSH_OPTS[@]}" "root@${HOST}" 'mkdir -p /home/user && tar -xzf - -C /home/user && chown -R user:users /home/user/.steam /home/user/.local 2>/dev/null || true' < "${STEAM_AUTH_LOCAL}"

echo "=== [5/6] Start Xvfb :99 + Steam and launch ${NUM_WORKERS}-worker HUD-free fleet ==="
ssh "${SSH_OPTS[@]}" "root@${HOST}" "set -euo pipefail
if [[ ! -x /opt/cs2/game/bin/linuxsteamrt64/cs2 ]]; then
  echo 'WARNING: /opt/cs2 not installed yet. Install CS2 + CounterStrikeSharp/CS2RLBridge to /opt/cs2 before launching fleet.'
  exit 3
fi
pgrep -f 'Xvfb :99' >/dev/null || (nohup Xvfb :99 -screen 0 1280x800x24 >/tmp/xvfb99.log 2>&1 < /dev/null &)
sleep 2
if ! pgrep -u user -f 'steamwebhelper|ubuntu12_32/steam' >/dev/null; then
  su - user -c 'DISPLAY=:99 nohup steam -silent -no-browser >/tmp/steam99.log 2>&1 < /dev/null &'
  sleep 15
fi
cd /root/rlGame
NUM_WORKERS=${NUM_WORKERS} CS2_HUD_OFF=1 bash scripts/launch_live_fleet.sh
"

echo "=== [6/6] Preflight health check (human_players == 1 on all ${NUM_WORKERS} workers) ==="
ssh "${SSH_OPTS[@]}" "root@${HOST}" "set -euo pipefail
for i in \$(seq 0 $((NUM_WORKERS - 1))); do
  port=\$((27099 + i))
  hp=\$(curl -s http://127.0.0.1:\${port}/health | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get(\"human_players\",0))')
  echo \"w\${i} (:\${port}): human_players=\${hp}\"
  if [[ \"\${hp}\" != \"1\" ]]; then
    echo \"ERROR: w\${i} has human_players=\${hp} != 1\" >&2
    exit 1
  fi
done
"

T1=$(date +%s)
ELAPSED=$((T1 - T0))
echo "=== PROVISIONING COMPLETE in ${ELAPSED}s ($((ELAPSED / 60))m $((ELAPSED % 60))s) ==="
